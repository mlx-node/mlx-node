R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// Qwen4 Peak-Speed Parametric NVFP4 MoE CUDA Kernels
// Supports arbitrary E <= 512, top_k <= 16, H % 128 == 0, I % 64 == 0, M >= 1.
// Separate per-expert (or scalar/null) weight_scale_2 for gate, up, down.
//
// 3 Regimes:
//   1. M == 1 (AR Decode):
//      - q4nv_m1_gate_up_swiglu: 2-row/warp ld.cs.u4 + HW PTX FP4/FP8 cvt
//      - q4nv_m1_down_combine:   fused down + top_w*d_outer + optional shared_out
//                                (ld.cs.u2 = 16 FP4/lane -> 100% lane util on I=512!)
//   2. M in 2..=32 (or 33..=64 when P <= 2*E):
//      - q4nv_plan_few:          1-CTA expert grouping (reads each expert ONCE!)
//      - q4nv_few_gate_up_mma:   streaming FMA (cnt<=4) + BF16-TC MMA (cnt>4)
//      - q4nv_few_down_mma:      streaming FMA (cnt<=4) + BF16-TC MMA (cnt>4)
//      - q4nv_combine:           zero-atomic FP32 weighted sum + optional shared_out
//   3. M > 32 (Prefill):
//      - q4nv_route_sort_prefill: LPT descending-cnt 2-bucket sort (BM=128 hot, BM=32 cold)
//      - On Blackwell (sm_120a/sm_121a):
//        - q4nv_quant_bf16_to_nvfp4_1pass / q4nv_quant_bf16_to_nvfp4: dynamic per-row BF16->NVFP4
//        - q4nv_fp4_gate_up_swiglu:  persistent Tile-major m16n8k64 FP4xFP4
//                                    + fast SFU SwiGLU + NVFP4 mid quant (4-stage cp.async)
//        - q4nv_zero_accum_f32:      reverse-slab vectorized zeroing of accum_f32[H/128, M, 128]
//        - q4nv_fp4_down:            persistent N-block-major BN=128 m16n8k64 FP4xFP4
//                                    + fused weighted v2.f32 atomic scatter + next-unit prefetch
//        - q4nv_finalize_shared:     reverse-slab FP32->BF16 finalize + optional shared_out
//      - On pre-Blackwell (SM80/SM89/SM90):
//        - Exact grouped BF16-TC m16n8k16 fallback + q4nv_combine (reuses tile schedule)
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define Q4NV_HAS_HW_FP4_CVT 1
#else
#define Q4NV_HAS_HW_FP4_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define Q4NV_HAS_HW_FP8_F16_CVT 1
#else
#define Q4NV_HAS_HW_FP8_F16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define Q4NV_HAS_HW_FP4_ENCODE 1
#else
#define Q4NV_HAS_HW_FP4_ENCODE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define Q4NV_HAS_SM120_FP4_MMA 1
#else
#define Q4NV_HAS_SM120_FP4_MMA 0
#endif

__device__ __forceinline__ unsigned short q4nv_ld_cs_u16(const unsigned short* ptr) {
  unsigned short v;
  asm("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(ptr));
  return v;
}

__device__ __forceinline__ uint2 q4nv_ld_cs_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void q4nv_cp_async16_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 16 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ void q4nv_cp_async4_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 4 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ float q4nv_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float q4nv_silu_f32(float g) {
  return g / (1.0f + expf(-g));
}

__device__ __forceinline__ float q4nv_silu_fast_f32(float g) {
  return (g < -80.0f) ? 0.0f : __fdividef(g, 1.0f + __expf(-g));
}

__device__ __forceinline__ void q4nv_red_add_v2_f32(
    float* ptr, float v0, float v1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  asm volatile(
      "red.relaxed.gpu.global.add.v2.f32 [%0], {%1, %2};\n"
      :: "l"(ptr), "f"(v0), "f"(v1) : "memory");
#else
  atomicAdd(ptr, v0);
  atomicAdd(ptr + 1, v1);
#endif
}

__device__ __forceinline__ float q4nv_load_outer(
    const float* ptr, int expert, int stride) {
  return ptr ? __ldg(ptr + static_cast<size_t>(expert) * stride) : 1.0f;
}

__device__ __forceinline__ float2 q4nv_decode_fp8_e4m3x2_unscaled(unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 = (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 = (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 q4nv_fast_e4m3x2_to_f2(unsigned short pair16) {
#if Q4NV_HAS_HW_FP4_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q4NV_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = q4nv_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ float q4nv_ue4m3_to_f32(unsigned int b) {
  return q4nv_fast_e4m3x2_to_f2(static_cast<unsigned short>(b & 0x7Fu)).x;
}

__device__ __forceinline__ unsigned int q4nv_e2m1_to_bf16_sw(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int q4nv_fast_e2m1x2_to_bf16x2(unsigned int byte8) {
#if Q4NV_HAS_HW_FP4_CVT
  unsigned int out;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#elif Q4NV_HAS_HW_FP4_ENCODE
  unsigned int h2;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2) : "h"(tmp));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 bf2 = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const unsigned int*>(&bf2);
#else
  return q4nv_e2m1_to_bf16_sw(byte8 & 0xFu) |
         (q4nv_e2m1_to_bf16_sw((byte8 >> 4) & 0xFu) << 16);
#endif
}

__device__ __forceinline__ float2 q4nv_fast_e2m1x2_to_f2(unsigned int byte8) {
#if Q4NV_HAS_HW_FP4_CVT
  const unsigned int bf2 = q4nv_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q4NV_HAS_HW_FP4_ENCODE
  unsigned int h2;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2) : "h"(tmp));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const unsigned int bf2 = q4nv_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#endif
}

__device__ __forceinline__ float q4nv_dot_u32_f2x4(
    unsigned int w_u32, float2 x0, float2 x1, float2 x2, float2 x3) {
  const float2 w0 = q4nv_fast_e2m1x2_to_f2(w_u32 & 0xFFu);
  const float2 w1 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 8) & 0xFFu);
  const float2 w2 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 16) & 0xFFu);
  const float2 w3 = q4nv_fast_e2m1x2_to_f2(w_u32 >> 24);
  float d = fmaf(w0.x, x0.x, w0.y * x0.y);
  d = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, d));
  d = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, d));
  d = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, d));
  return d;
}

__device__ __forceinline__ float q4nv_dot_u32_bf16x8(unsigned int w_u32, const uint4& x_u4) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x_u4);
  return q4nv_dot_u32_f2x4(
      w_u32,
      __bfloat1622float2(xp[0]),
      __bfloat1622float2(xp[1]),
      __bfloat1622float2(xp[2]),
      __bfloat1622float2(xp[3]));
}

__device__ __forceinline__ unsigned int q4nv_f32_to_ue4m3_rn(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
#if Q4NV_HAS_HW_FP8_F16_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(packed) : "f"(x));
  const unsigned int b = static_cast<unsigned int>(packed & 0x7Fu);
  return (b > 0x7Eu) ? 0x7Eu : b;
#else
  const unsigned int u = __float_as_uint(x);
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
  int k = __float2int_rn(x * 512.0f);
  if (k < 0) k = 0;
  if (k > 8) k = 8;
  return static_cast<unsigned int>(k);
#endif
}

__device__ __forceinline__ unsigned int q4nv_f32_to_e2m1_sw(float x) {
  const unsigned int sign = (__float_as_uint(x) >> 28) & 8u;
  const float a = fabsf(x);
  unsigned int code;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  else code = 7u;
  return sign | code;
}

__device__ __forceinline__ unsigned short q4nv_pack_f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3) {
#if Q4NV_HAS_HW_FP4_ENCODE
  unsigned short out;
  asm("{ .reg .b8 q0, q1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
      "  mov.b16 %0, {q0, q1}; }\n"
      : "=h"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
#else
  return static_cast<unsigned short>(
      q4nv_f32_to_e2m1_sw(v0) | (q4nv_f32_to_e2m1_sw(v1) << 4) |
      (q4nv_f32_to_e2m1_sw(v2) << 8) | (q4nv_f32_to_e2m1_sw(v3) << 12));
#endif
}

#if Q4NV_HAS_SM120_FP4_MMA
__device__ __forceinline__ void q4nv_mma_fp4(
    float d[4], const unsigned int a[4], unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}
#endif
)cuda"
R"cuda(
// ============================================================================
// REGIME 1: M == 1 (AR Decode)
//   1A. q4nv_m1_gate_up_swiglu: 2 rows/warp, 2 warps = 4 rows/CTA, 0 SMEM,
//       software-pipelined u+32 prefetch, ld.cs.u4 + ld.cs.u16, 1x BF16->f32 x.
//       Grid: dim3(I / 4, top_k, 1), Block: dim3(32, 2, 1).
//   1B. q4nv_m1_down_combine<SHARED_MODE>: 2 rows/warp (16 lanes/row), 4 warps
//       = 8 rows/CTA, hoisted half-warp reduction, 512B ld.cs.u4 + 64B ld.cs.u16
//       with 2-expert pipelining + optional sigmoid(shared_logits)*shared_out!
//       Grid: dim3(H / 8, 1, 1), Block: dim3(32, 4, 1).
// ============================================================================
extern "C" __global__ __launch_bounds__(64, 12) void q4nv_m1_gate_up_swiglu(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ top_ids,
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    int g_outer_stride,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    int u_outer_stride,
    nv_bfloat16* __restrict__ mid,
    int H,
    int I,
    int E) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int k = static_cast<int>(blockIdx.y);
  const int r0 = static_cast<int>(blockIdx.x) * 4 + warp * 2;
  if (r0 >= I) return;

  const int e = static_cast<int>(__ldg(top_ids + k));
  if (static_cast<unsigned int>(e) >= static_cast<unsigned int>(E)) {
    if (lane == 0) {
      *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
          __floats2bfloat162_rn(0.0f, 0.0f);
    }
    return;
  }
  const int h_u4 = H >> 5;       // 32 FP4 = 1 uint4 per step
  const int h_sc2 = H >> 5;      // 2 UE4M3 bytes = 1 uint16 per step
  const size_t row0 = static_cast<size_t>(e) * I + r0;

  const uint4* wg0 = reinterpret_cast<const uint4*>(wg) + row0 * h_u4;
  const uint4* wu0 = reinterpret_cast<const uint4*>(wu) + row0 * h_u4;
  const unsigned short* sg0 = reinterpret_cast<const unsigned short*>(sg) + row0 * h_sc2;
  const unsigned short* su0 = reinterpret_cast<const unsigned short*>(su) + row0 * h_sc2;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  float acc_g0 = 0.0f, acc_g1 = 0.0f;
  float acc_u0 = 0.0f, acc_u1 = 0.0f;

  if (lane < h_u4) {
    uint4 vg0 = ptx_ld_cs_u4(wg0 + lane);
    uint4 vg1 = ptx_ld_cs_u4(wg0 + h_u4 + lane);
    uint4 vu0 = ptx_ld_cs_u4(wu0 + lane);
    uint4 vu1 = ptx_ld_cs_u4(wu0 + h_u4 + lane);
    unsigned short sg0_u = q4nv_ld_cs_u16(sg0 + lane);
    unsigned short sg1_u = q4nv_ld_cs_u16(sg0 + h_sc2 + lane);
    unsigned short su0_u = q4nv_ld_cs_u16(su0 + lane);
    unsigned short su1_u = q4nv_ld_cs_u16(su0 + h_sc2 + lane);

#pragma unroll 1
    for (int u = lane; u < h_u4; u += 32) {
      const int nu = u + 32;
      uint4 n_vg0, n_vg1, n_vu0, n_vu1;
      unsigned short n_sg0 = 0, n_sg1 = 0, n_su0 = 0, n_su1 = 0;
      if (nu < h_u4) {
        n_vg0 = ptx_ld_cs_u4(wg0 + nu);
        n_vg1 = ptx_ld_cs_u4(wg0 + h_u4 + nu);
        n_vu0 = ptx_ld_cs_u4(wu0 + nu);
        n_vu1 = ptx_ld_cs_u4(wu0 + h_u4 + nu);
        n_sg0 = q4nv_ld_cs_u16(sg0 + nu);
        n_sg1 = q4nv_ld_cs_u16(sg0 + h_sc2 + nu);
        n_su0 = q4nv_ld_cs_u16(su0 + nu);
        n_su1 = q4nv_ld_cs_u16(su0 + h_sc2 + nu);
      }

      float dg0_0, dg1_0, du0_0, du1_0;
      {
        const uint4 x0 = __ldg(x_u4 + u * 4 + 0);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        dg0_0 = q4nv_dot_u32_f2x4(vg0.x, f0, f1, f2, f3);
        dg1_0 = q4nv_dot_u32_f2x4(vg1.x, f0, f1, f2, f3);
        du0_0 = q4nv_dot_u32_f2x4(vu0.x, f0, f1, f2, f3);
        du1_0 = q4nv_dot_u32_f2x4(vu1.x, f0, f1, f2, f3);
      }
      {
        const uint4 x1 = __ldg(x_u4 + u * 4 + 1);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        dg0_0 += q4nv_dot_u32_f2x4(vg0.y, f0, f1, f2, f3);
        dg1_0 += q4nv_dot_u32_f2x4(vg1.y, f0, f1, f2, f3);
        du0_0 += q4nv_dot_u32_f2x4(vu0.y, f0, f1, f2, f3);
        du1_0 += q4nv_dot_u32_f2x4(vu1.y, f0, f1, f2, f3);
      }

      const float2 fg0 = q4nv_fast_e4m3x2_to_f2(sg0_u);
      const float2 fg1 = q4nv_fast_e4m3x2_to_f2(sg1_u);
      const float2 fu0 = q4nv_fast_e4m3x2_to_f2(su0_u);
      const float2 fu1 = q4nv_fast_e4m3x2_to_f2(su1_u);
      acc_g0 = fmaf(fg0.x, dg0_0, acc_g0);
      acc_g1 = fmaf(fg1.x, dg1_0, acc_g1);
      acc_u0 = fmaf(fu0.x, du0_0, acc_u0);
      acc_u1 = fmaf(fu1.x, du1_0, acc_u1);

      float dg0_1, dg1_1, du0_1, du1_1;
      {
        const uint4 x2 = __ldg(x_u4 + u * 4 + 2);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        dg0_1 = q4nv_dot_u32_f2x4(vg0.z, f0, f1, f2, f3);
        dg1_1 = q4nv_dot_u32_f2x4(vg1.z, f0, f1, f2, f3);
        du0_1 = q4nv_dot_u32_f2x4(vu0.z, f0, f1, f2, f3);
        du1_1 = q4nv_dot_u32_f2x4(vu1.z, f0, f1, f2, f3);
      }
      {
        const uint4 x3 = __ldg(x_u4 + u * 4 + 3);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x3);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        dg0_1 += q4nv_dot_u32_f2x4(vg0.w, f0, f1, f2, f3);
        dg1_1 += q4nv_dot_u32_f2x4(vg1.w, f0, f1, f2, f3);
        du0_1 += q4nv_dot_u32_f2x4(vu0.w, f0, f1, f2, f3);
        du1_1 += q4nv_dot_u32_f2x4(vu1.w, f0, f1, f2, f3);
      }

      acc_g0 = fmaf(fg0.y, dg0_1, acc_g0);
      acc_g1 = fmaf(fg1.y, dg1_1, acc_g1);
      acc_u0 = fmaf(fu0.y, du0_1, acc_u0);
      acc_u1 = fmaf(fu1.y, du1_1, acc_u1);

      if (nu < h_u4) {
        vg0 = n_vg0; vg1 = n_vg1; vu0 = n_vu0; vu1 = n_vu1;
        sg0_u = n_sg0; sg1_u = n_sg1; su0_u = n_su0; su1_u = n_su1;
      }
    }
  }

  acc_g0 = q4nv_warp_sum(acc_g0);
  acc_g1 = q4nv_warp_sum(acc_g1);
  acc_u0 = q4nv_warp_sum(acc_u0);
  acc_u1 = q4nv_warp_sum(acc_u1);

  if (lane == 0) {
    const float go = q4nv_load_outer(g_outer, e, g_outer_stride);
    const float uo = q4nv_load_outer(u_outer, e, u_outer_stride);
    const float v0 = q4nv_silu_f32(acc_g0 * go) * (acc_u0 * uo);
    const float v1 = q4nv_silu_f32(acc_g1 * go) * (acc_u1 * uo);
    *reinterpret_cast<__nv_bfloat162*>(mid + static_cast<size_t>(k) * I + r0) =
        __floats2bfloat162_rn(v0, v1);
  }
}

// SHARED_MODE: 0=none, 1=shared_out unweighted, 2=BF16 shared_logits, 3=FP32 shared_logits
template <int SHARED_MODE>
__global__ __launch_bounds__(128, 8) void q4nv_m1_down_combine(
    const nv_bfloat16* __restrict__ mid,
    const unsigned int* __restrict__ top_ids,
    const float* __restrict__ top_w,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    int d_outer_stride,
    nv_bfloat16* __restrict__ out,
    int H,
    int I,
    int top_k,
    int E) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int sub = lane >> 4;     // 0..1 (2 rows per warp)
  const int hlane = lane & 15;   // 0..15 (16 lanes per row)
  const int row_local = warp * 2 + sub;
  const int h = static_cast<int>(blockIdx.x) * 8 + row_local;
  if (h >= H) return;

  __shared__ alignas(16) nv_bfloat16 s_out[8];
  __shared__ int s_eid[16];
  __shared__ float s_ew[17]; // [0..15] = expert weights, [16] = optional shared gate

  if (tid < top_k) {
    const int e = static_cast<int>(__ldg(top_ids + tid));
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      s_eid[tid] = e;
      s_ew[tid] = __ldg(top_w + tid) * q4nv_load_outer(d_outer, e, d_outer_stride);
    } else {
      s_eid[tid] = -1;
      s_ew[tid] = 0.0f;
    }
  }
  if constexpr (SHARED_MODE >= 2) {
    if (tid == 0) {
      const float logit = (SHARED_MODE == 2)
          ? __bfloat162float(__ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits)))
          : __ldg(reinterpret_cast<const float*>(shared_logits));
      s_ew[16] = 1.0f / (1.0f + expf(-logit));
    }
  }
  __syncthreads();

  const int i_u4 = I >> 5; // 32 FP4 weights = 1 uint4 = 2 UE4M3 scale bytes = 1 uint16
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd);
  const unsigned short* sd_u16 = reinterpret_cast<const unsigned short*>(sd);
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);

  float sum_h = 0.0f;
  if (i_u4 == 16) {
    // Fast path for I == 512: 16 lanes/row -> 512B contiguous ld.cs.u4 + 64B ld.cs.u16 per warp,
    // software-pipelined across experts (2 experts' cold DRAM loads in flight!).
    const int e_init = s_eid[0];
    uint4 w_cur = make_uint4(0, 0, 0, 0);
    unsigned short sc_cur = 0;
    if (e_init >= 0) {
      const size_t r_init = static_cast<size_t>(e_init) * H + h;
      w_cur = ptx_ld_cs_u4(wd_u4 + r_init * 16 + hlane);
      sc_cur = q4nv_ld_cs_u16(sd_u16 + r_init * 16 + hlane);
    }

    for (int k = 0; k < top_k; ++k) {
      uint4 w_nxt = make_uint4(0, 0, 0, 0);
      unsigned short sc_nxt = 0;
      if (k + 1 < top_k) {
        const int e_nxt = s_eid[k + 1];
        if (e_nxt >= 0) {
          const size_t r_nxt = static_cast<size_t>(e_nxt) * H + h;
          w_nxt = ptx_ld_cs_u4(wd_u4 + r_nxt * 16 + hlane);
          sc_nxt = q4nv_ld_cs_u16(sd_u16 + r_nxt * 16 + hlane);
        }
      }

      if (s_eid[k] >= 0) {
        const uint4* m_row = mid_u4 + static_cast<size_t>(k) * 64 + hlane * 4;
        const uint4 m0 = __ldg(m_row + 0);
        const uint4 m1 = __ldg(m_row + 1);
        const uint4 m2 = __ldg(m_row + 2);
        const uint4 m3 = __ldg(m_row + 3);
        const float2 sc = q4nv_fast_e4m3x2_to_f2(sc_cur);
        const float ew = s_ew[k];
        const float d0 = q4nv_dot_u32_bf16x8(w_cur.x, m0) + q4nv_dot_u32_bf16x8(w_cur.y, m1);
        const float d1 = q4nv_dot_u32_bf16x8(w_cur.z, m2) + q4nv_dot_u32_bf16x8(w_cur.w, m3);
        sum_h = fmaf(ew * sc.x, d0, fmaf(ew * sc.y, d1, sum_h));
      }

      if (k + 1 < top_k) {
        w_cur = w_nxt;
        sc_cur = sc_nxt;
      }
    }
  } else {
    // General fallback for any I % 64 == 0 (including I < 512 and I > 512).
    const int i_mid_u4 = I >> 3;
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
        const float2 sc = q4nv_fast_e4m3x2_to_f2(q4nv_ld_cs_u16(s_row + u));
        const uint4 m0 = __ldg(m_row + u * 4 + 0);
        const uint4 m1 = __ldg(m_row + u * 4 + 1);
        const uint4 m2 = __ldg(m_row + u * 4 + 2);
        const uint4 m3 = __ldg(m_row + u * 4 + 3);
        const float d0 = q4nv_dot_u32_bf16x8(wv.x, m0) + q4nv_dot_u32_bf16x8(wv.y, m1);
        const float d1 = q4nv_dot_u32_bf16x8(wv.z, m2) + q4nv_dot_u32_bf16x8(wv.w, m3);
        sum_h = fmaf(ew * sc.x, d0, fmaf(ew * sc.y, d1, sum_h));
      }
    }
  }

  // Hoisted single half-warp reduction across all top_k experts!
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    sum_h += __shfl_xor_sync(0xffffffffu, sum_h, off);
  }

  if (hlane == 0) {
    if constexpr (SHARED_MODE == 1) {
      sum_h += __bfloat162float(shared_out[h]);
    } else if constexpr (SHARED_MODE >= 2) {
      sum_h = fmaf(__bfloat162float(shared_out[h]), s_ew[16], sum_h);
    }
    s_out[row_local] = __float2bfloat16_rn(sum_h);
  }
  __syncthreads();
  if (tid == 0) {
    reinterpret_cast<uint4*>(out)[blockIdx.x] = *reinterpret_cast<const uint4*>(s_out);
  }
}
)cuda"
R"cuda(
// ============================================================================
// REGIME 2: M in 2..=32 (DFlash2 Verify Tree & Multi-Lane Decode)
//   2A. q4nv_plan_few: 1-CTA LPT heavy-first bitonic sort + 16-warp prefix-scan grouping
//   2B. q4nv_few_gate_up_mma: Persistent 1D BN=64 BK=64 2-stage cp.async BF16-TC
//   2C. q4nv_few_down_mma:    Persistent 1D BN=64 BK=64 2-stage cp.async BF16-TC
//   2D. q4nv_combine<SHARED_MODE, INDEXED>: Zero-atomic FP32 combine + shared
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 1) void q4nv_plan_few(
    const unsigned int* __restrict__ top_ids,
    int* __restrict__ unique_experts,
    int* __restrict__ bucket_offsets,
    int* __restrict__ pair_indices,
    int* __restrict__ pair_tokens,
    int* __restrict__ num_unique,
    int M,
    int K,
    int E) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int P = M * K;

  __shared__ int s_cnt[512];
  __shared__ int s_cur[512];
  __shared__ unsigned int s_sort[512];
  __shared__ int s_wc[16];
  __shared__ int s_wu[16];

  if (tid < E) s_cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < P; p += 512) {
    const int e = static_cast<int>(top_ids[p]);
    if (e >= 0 && e < E) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  // Pack descending-LPT key matching q4nv_route_sort_prefill:
  // higher cnt first, tie-break by ascending expert ID (511 - tid); 0u sinks to bottom.
  {
    const int c = (tid < E) ? s_cnt[tid] : 0;
    s_sort[tid] = (c > 0)
        ? ((static_cast<unsigned int>(c) << 10) | static_cast<unsigned int>(511 - tid))
        : 0u;
  }
  __syncthreads();

  // Adaptive power-of-2 bitonic sort in descending order (uniform across CTA).
  int sort_n = 32;
  while (sort_n < E && sort_n < 512) sort_n <<= 1;
  for (int k = 2; k <= sort_n; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < sort_n) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const unsigned int a = s_sort[tid];
          const unsigned int b = s_sort[ixj];
          const bool desc = ((tid & k) == 0);
          if (desc ? (a < b) : (a > b)) {
            s_sort[tid] = b;
            s_sort[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  // Parallel 16-warp exclusive prefix scan over sorted s_sort[0..511].
  const unsigned int key = s_sort[tid];
  const int c_i = static_cast<int>(key >> 10);
  const int u_i = (key != 0u) ? 1 : 0;

  int c_scan = c_i;
  int u_scan = u_i;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int nc = __shfl_up_sync(0xffffffffu, c_scan, off);
    const int nu = __shfl_up_sync(0xffffffffu, u_scan, off);
    if (lane >= off) {
      c_scan += nc;
      u_scan += nu;
    }
  }
  if (lane == 31) {
    s_wc[warp] = c_scan;
    s_wu[warp] = u_scan;
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 16) ? s_wc[lane] : 0;
    int wu = (lane < 16) ? s_wu[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int nwc = __shfl_up_sync(0xffffffffu, wc, off);
      const int nwu = __shfl_up_sync(0xffffffffu, wu, off);
      if (lane >= off) {
        wc += nwc;
        wu += nwu;
      }
    }
    if (lane < 16) {
      s_wc[lane] = wc;
      s_wu[lane] = wu;
    }
  }
  __syncthreads();

  const int excl_c = (warp > 0 ? s_wc[warp - 1] : 0) + (c_scan - c_i);
  const int excl_u = (warp > 0 ? s_wu[warp - 1] : 0) + (u_scan - u_i);
  if (key != 0u) {
    const int e = 511 - static_cast<int>(key & 0x3FFu);
    unique_experts[excl_u] = e;
    bucket_offsets[excl_u] = excl_c;
    s_cur[e] = excl_c;
  }
  if (tid == 0) {
    const int tot_u = s_wu[15];
    bucket_offsets[tot_u] = s_wc[15];
    num_unique[0] = tot_u;
  }
  __syncthreads();

  for (int p = tid; p < P; p += 512) {
    const int e = static_cast<int>(top_ids[p]);
    if (e >= 0 && e < E) {
      const int dst = atomicAdd(&s_cur[e], 1);
      pair_indices[dst] = p;
      pair_tokens[dst] = p / K;
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// Regime 2 Streaming Fast-Path Helpers (cnt in 1..=4: 0 SMEM, 0 __syncthreads,
// 512B/warp coalesced ld.cs.u4 weights + 64B/warp ld.cs.u16 scales, FP32 FMA).
// ============================================================================
__device__ __forceinline__ float q4nv_halfwarp_sum(float v) {
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ void q4nv_dot2_u32_bf16x8(
    unsigned int w_u32, const uint4& xa, const uint4& xb,
    float& da, float& db) {
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
  const float2 w0 = q4nv_fast_e2m1x2_to_f2(w_u32 & 0xFFu);
  const float2 a0 = __bfloat1622float2(pa[0]);
  const float2 b0 = __bfloat1622float2(pb[0]);
  float ra = fmaf(w0.x, a0.x, w0.y * a0.y);
  float rb = fmaf(w0.x, b0.x, w0.y * b0.y);
  const float2 w1 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 8) & 0xFFu);
  const float2 a1 = __bfloat1622float2(pa[1]);
  const float2 b1 = __bfloat1622float2(pb[1]);
  ra = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, ra));
  rb = fmaf(w1.x, b1.x, fmaf(w1.y, b1.y, rb));
  const float2 w2 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 16) & 0xFFu);
  const float2 a2 = __bfloat1622float2(pa[2]);
  const float2 b2 = __bfloat1622float2(pb[2]);
  ra = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, ra));
  rb = fmaf(w2.x, b2.x, fmaf(w2.y, b2.y, rb));
  const float2 w3 = q4nv_fast_e2m1x2_to_f2(w_u32 >> 24);
  const float2 a3 = __bfloat1622float2(pa[3]);
  const float2 b3 = __bfloat1622float2(pb[3]);
  ra = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, ra));
  rb = fmaf(w3.x, b3.x, fmaf(w3.y, b3.y, rb));
  da = ra;
  db = rb;
}

__device__ __forceinline__ void q4nv_dot2_add_u32_bf16x8(
    unsigned int w_u32, const uint4& xa, const uint4& xb,
    float& da, float& db) {
  const __nv_bfloat162* pa = reinterpret_cast<const __nv_bfloat162*>(&xa);
  const __nv_bfloat162* pb = reinterpret_cast<const __nv_bfloat162*>(&xb);
  const float2 w0 = q4nv_fast_e2m1x2_to_f2(w_u32 & 0xFFu);
  const float2 a0 = __bfloat1622float2(pa[0]);
  const float2 b0 = __bfloat1622float2(pb[0]);
  float ra = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, da));
  float rb = fmaf(w0.x, b0.x, fmaf(w0.y, b0.y, db));
  const float2 w1 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 8) & 0xFFu);
  const float2 a1 = __bfloat1622float2(pa[1]);
  const float2 b1 = __bfloat1622float2(pb[1]);
  ra = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, ra));
  rb = fmaf(w1.x, b1.x, fmaf(w1.y, b1.y, rb));
  const float2 w2 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 16) & 0xFFu);
  const float2 a2 = __bfloat1622float2(pa[2]);
  const float2 b2 = __bfloat1622float2(pb[2]);
  ra = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, ra));
  rb = fmaf(w2.x, b2.x, fmaf(w2.y, b2.y, rb));
  const float2 w3 = q4nv_fast_e2m1x2_to_f2(w_u32 >> 24);
  const float2 a3 = __bfloat1622float2(pa[3]);
  const float2 b3 = __bfloat1622float2(pb[3]);
  ra = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, ra));
  rb = fmaf(w3.x, b3.x, fmaf(w3.y, b3.y, rb));
  da = ra;
  db = rb;
}

__device__ __forceinline__ void q4nv_dot_u32_c34(
    unsigned int w_u32,
    const uint4* x0_ptr, const uint4* x1_ptr, const uint4* x2_ptr, const uint4* x3_ptr,
    bool has3,
    float& d0, float& d1, float& d2, float& d3) {
  const float2 w0 = q4nv_fast_e2m1x2_to_f2(w_u32 & 0xFFu);
  const float2 w1 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 8) & 0xFFu);
  const float2 w2 = q4nv_fast_e2m1x2_to_f2((w_u32 >> 16) & 0xFFu);
  const float2 w3 = q4nv_fast_e2m1x2_to_f2(w_u32 >> 24);
  auto dot_one = [&](const uint4& xv, float acc) -> float {
    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const float2 a0 = __bfloat1622float2(xp[0]);
    acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, acc));
    const float2 a1 = __bfloat1622float2(xp[1]);
    acc = fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc));
    const float2 a2 = __bfloat1622float2(xp[2]);
    acc = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, acc));
    const float2 a3 = __bfloat1622float2(xp[3]);
    acc = fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc));
    return acc;
  };
  d0 = dot_one(__ldg(x0_ptr), d0);
  d1 = dot_one(__ldg(x1_ptr), d1);
  d2 = dot_one(__ldg(x2_ptr), d2);
  if (has3) d3 = dot_one(__ldg(x3_ptr), d3);
}

__device__ __forceinline__ void q4nv_few_gu_fast_c1(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices, int beg,
    const uint4* wg_u4, const unsigned short* sg_u16, float go,
    const uint4* wu_u4, const unsigned short* su_u16, float uo,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_w_u4, int h_x_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int pair0 = __ldg(pair_indices + beg);
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_x_u4;
  __nv_bfloat162 my_bf2 = __floats2bfloat162_rn(0.0f, 0.0f);

  const uint4* wg0 = wg_u4 + exp_row_w * h_w_u4;
  const uint4* wu0 = wu_u4 + exp_row_w * h_w_u4;
  const unsigned short* sg0 = sg_u16 + exp_row_w * h_w_u4;
  const unsigned short* su0 = su_u16 + exp_row_w * h_w_u4;

  uint4 vg0 = make_uint4(0, 0, 0, 0);
  uint4 vg1 = make_uint4(0, 0, 0, 0);
  uint4 vu0 = make_uint4(0, 0, 0, 0);
  uint4 vu1 = make_uint4(0, 0, 0, 0);
  unsigned short sg0_u = 0, sg1_u = 0, su0_u = 0, su1_u = 0;

  if (lane < h_w_u4) {
    vg0 = ptx_ld_cs_u4(wg0 + lane);
    vg1 = ptx_ld_cs_u4(wg0 + h_w_u4 + lane);
    vu0 = ptx_ld_cs_u4(wu0 + lane);
    vu1 = ptx_ld_cs_u4(wu0 + h_w_u4 + lane);
    sg0_u = q4nv_ld_cs_u16(sg0 + lane);
    sg1_u = q4nv_ld_cs_u16(sg0 + h_w_u4 + lane);
    su0_u = q4nv_ld_cs_u16(su0 + lane);
    su1_u = q4nv_ld_cs_u16(su0 + h_w_u4 + lane);
  }

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    float acc_g0 = 0.0f, acc_g1 = 0.0f, acc_u0 = 0.0f, acc_u1 = 0.0f;

    if (lane < h_w_u4) {
#pragma unroll 1
      for (int u = lane; u < h_w_u4; u += 32) {
        const int nu = u + 32;
        const bool has_intra = (nu < h_w_u4);
        const bool has_next = has_intra || (iter + 1 < 8);
        uint4 n_vg0, n_vg1, n_vu0, n_vu1;
        unsigned short n_sg0 = 0, n_sg1 = 0, n_su0 = 0, n_su1 = 0;
        if (has_next) {
          const int off = has_intra ? nu : (2 * h_w_u4 + lane);
          n_vg0 = ptx_ld_cs_u4(wg0 + off);
          n_vg1 = ptx_ld_cs_u4(wg0 + off + h_w_u4);
          n_vu0 = ptx_ld_cs_u4(wu0 + off);
          n_vu1 = ptx_ld_cs_u4(wu0 + off + h_w_u4);
          n_sg0 = q4nv_ld_cs_u16(sg0 + off);
          n_sg1 = q4nv_ld_cs_u16(sg0 + off + h_w_u4);
          n_su0 = q4nv_ld_cs_u16(su0 + off);
          n_su1 = q4nv_ld_cs_u16(su0 + off + h_w_u4);
        }

        float dg0, dg1, du0, du1;
        {
          const uint4 x0 = __ldg(x0_u4 + u * 4 + 0);
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x0);
          const float2 f0 = __bfloat1622float2(xp[0]);
          const float2 f1 = __bfloat1622float2(xp[1]);
          const float2 f2 = __bfloat1622float2(xp[2]);
          const float2 f3 = __bfloat1622float2(xp[3]);
          dg0 = q4nv_dot_u32_f2x4(vg0.x, f0, f1, f2, f3);
          dg1 = q4nv_dot_u32_f2x4(vg1.x, f0, f1, f2, f3);
          du0 = q4nv_dot_u32_f2x4(vu0.x, f0, f1, f2, f3);
          du1 = q4nv_dot_u32_f2x4(vu1.x, f0, f1, f2, f3);
        }
        {
          const uint4 x1 = __ldg(x0_u4 + u * 4 + 1);
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x1);
          const float2 f0 = __bfloat1622float2(xp[0]);
          const float2 f1 = __bfloat1622float2(xp[1]);
          const float2 f2 = __bfloat1622float2(xp[2]);
          const float2 f3 = __bfloat1622float2(xp[3]);
          dg0 += q4nv_dot_u32_f2x4(vg0.y, f0, f1, f2, f3);
          dg1 += q4nv_dot_u32_f2x4(vg1.y, f0, f1, f2, f3);
          du0 += q4nv_dot_u32_f2x4(vu0.y, f0, f1, f2, f3);
          du1 += q4nv_dot_u32_f2x4(vu1.y, f0, f1, f2, f3);
        }
        const float2 fg0 = q4nv_fast_e4m3x2_to_f2(sg0_u);
        const float2 fg1 = q4nv_fast_e4m3x2_to_f2(sg1_u);
        const float2 fu0 = q4nv_fast_e4m3x2_to_f2(su0_u);
        const float2 fu1 = q4nv_fast_e4m3x2_to_f2(su1_u);
        acc_g0 = fmaf(fg0.x, dg0, acc_g0);
        acc_g1 = fmaf(fg1.x, dg1, acc_g1);
        acc_u0 = fmaf(fu0.x, du0, acc_u0);
        acc_u1 = fmaf(fu1.x, du1, acc_u1);

        {
          const uint4 x2 = __ldg(x0_u4 + u * 4 + 2);
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x2);
          const float2 f0 = __bfloat1622float2(xp[0]);
          const float2 f1 = __bfloat1622float2(xp[1]);
          const float2 f2 = __bfloat1622float2(xp[2]);
          const float2 f3 = __bfloat1622float2(xp[3]);
          dg0 = q4nv_dot_u32_f2x4(vg0.z, f0, f1, f2, f3);
          dg1 = q4nv_dot_u32_f2x4(vg1.z, f0, f1, f2, f3);
          du0 = q4nv_dot_u32_f2x4(vu0.z, f0, f1, f2, f3);
          du1 = q4nv_dot_u32_f2x4(vu1.z, f0, f1, f2, f3);
        }
        {
          const uint4 x3 = __ldg(x0_u4 + u * 4 + 3);
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&x3);
          const float2 f0 = __bfloat1622float2(xp[0]);
          const float2 f1 = __bfloat1622float2(xp[1]);
          const float2 f2 = __bfloat1622float2(xp[2]);
          const float2 f3 = __bfloat1622float2(xp[3]);
          dg0 += q4nv_dot_u32_f2x4(vg0.w, f0, f1, f2, f3);
          dg1 += q4nv_dot_u32_f2x4(vg1.w, f0, f1, f2, f3);
          du0 += q4nv_dot_u32_f2x4(vu0.w, f0, f1, f2, f3);
          du1 += q4nv_dot_u32_f2x4(vu1.w, f0, f1, f2, f3);
        }
        acc_g0 = fmaf(fg0.y, dg0, acc_g0);
        acc_g1 = fmaf(fg1.y, dg1, acc_g1);
        acc_u0 = fmaf(fu0.y, du0, acc_u0);
        acc_u1 = fmaf(fu1.y, du1, acc_u1);

        if (has_next) {
          vg0 = n_vg0; vg1 = n_vg1; vu0 = n_vu0; vu1 = n_vu1;
          sg0_u = n_sg0; sg1_u = n_sg1; su0_u = n_su0; su1_u = n_su1;
        }
      }
    }

    acc_g0 = q4nv_warp_sum(acc_g0);
    acc_g1 = q4nv_warp_sum(acc_g1);
    acc_u0 = q4nv_warp_sum(acc_u0);
    acc_u1 = q4nv_warp_sum(acc_u1);
    if (lane == iter) {
      const float v0 = q4nv_silu_f32(acc_g0 * go) * (acc_u0 * uo);
      const float v1 = q4nv_silu_f32(acc_g1 * go) * (acc_u1 * uo);
      my_bf2 = __floats2bfloat162_rn(v0, v1);
    }

    wg0 += 2 * h_w_u4;
    wu0 += 2 * h_w_u4;
    sg0 += 2 * h_w_u4;
    su0 += 2 * h_w_u4;
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair0) * I + row_base)[lane] = my_bf2;
  }
}

)cuda"
R"cuda(
__device__ __forceinline__ void q4nv_few_gu_fast_c2(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices, int beg,
    const uint4* wg_u4, const unsigned short* sg_u16, float go,
    const uint4* wu_u4, const unsigned short* su_u16, float uo,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_w_u4, int h_x_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int tok1 = __ldg(pair_tokens + beg + 1);
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = __ldg(pair_indices + beg + 1);
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_x_u4;
  const uint4* x1_u4 = x_u4 + static_cast<size_t>(tok1) * h_x_u4;
  __nv_bfloat162 my_bf2_0 = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 my_bf2_1 = __floats2bfloat162_rn(0.0f, 0.0f);

  const uint4* wg0 = wg_u4 + exp_row_w * h_w_u4;
  const uint4* wu0 = wu_u4 + exp_row_w * h_w_u4;
  const unsigned short* sg0 = sg_u16 + exp_row_w * h_w_u4;
  const unsigned short* su0 = su_u16 + exp_row_w * h_w_u4;

  uint4 vg0 = make_uint4(0, 0, 0, 0);
  uint4 vg1 = make_uint4(0, 0, 0, 0);
  uint4 vu0 = make_uint4(0, 0, 0, 0);
  uint4 vu1 = make_uint4(0, 0, 0, 0);
  unsigned short sg0_u = 0, sg1_u = 0, su0_u = 0, su1_u = 0;

  if (lane < h_w_u4) {
    vg0 = ptx_ld_cs_u4(wg0 + lane);
    vg1 = ptx_ld_cs_u4(wg0 + h_w_u4 + lane);
    vu0 = ptx_ld_cs_u4(wu0 + lane);
    vu1 = ptx_ld_cs_u4(wu0 + h_w_u4 + lane);
    sg0_u = q4nv_ld_cs_u16(sg0 + lane);
    sg1_u = q4nv_ld_cs_u16(sg0 + h_w_u4 + lane);
    su0_u = q4nv_ld_cs_u16(su0 + lane);
    su1_u = q4nv_ld_cs_u16(su0 + h_w_u4 + lane);
  }

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    float acc_g0_0 = 0.0f, acc_g1_0 = 0.0f, acc_u0_0 = 0.0f, acc_u1_0 = 0.0f;
    float acc_g0_1 = 0.0f, acc_g1_1 = 0.0f, acc_u0_1 = 0.0f, acc_u1_1 = 0.0f;

    if (lane < h_w_u4) {
#pragma unroll 1
      for (int u = lane; u < h_w_u4; u += 32) {
        const int nu = u + 32;
        const bool has_intra = (nu < h_w_u4);
        const bool has_next = has_intra || (iter + 1 < 8);
        uint4 n_vg0, n_vg1, n_vu0, n_vu1;
        unsigned short n_sg0 = 0, n_sg1 = 0, n_su0 = 0, n_su1 = 0;
        if (has_next) {
          const int off = has_intra ? nu : (2 * h_w_u4 + lane);
          n_vg0 = ptx_ld_cs_u4(wg0 + off);
          n_vg1 = ptx_ld_cs_u4(wg0 + off + h_w_u4);
          n_vu0 = ptx_ld_cs_u4(wu0 + off);
          n_vu1 = ptx_ld_cs_u4(wu0 + off + h_w_u4);
          n_sg0 = q4nv_ld_cs_u16(sg0 + off);
          n_sg1 = q4nv_ld_cs_u16(sg0 + off + h_w_u4);
          n_su0 = q4nv_ld_cs_u16(su0 + off);
          n_su1 = q4nv_ld_cs_u16(su0 + off + h_w_u4);
        }

        float dg0_0, dg1_0, du0_0, du1_0, dg0_1, dg1_1, du0_1, du1_1;
        {
          const uint4 xa = __ldg(x0_u4 + u * 4 + 0);
          const uint4 xb = __ldg(x1_u4 + u * 4 + 0);
          q4nv_dot2_u32_bf16x8(vg0.x, xa, xb, dg0_0, dg0_1);
          q4nv_dot2_u32_bf16x8(vg1.x, xa, xb, dg1_0, dg1_1);
          q4nv_dot2_u32_bf16x8(vu0.x, xa, xb, du0_0, du0_1);
          q4nv_dot2_u32_bf16x8(vu1.x, xa, xb, du1_0, du1_1);
        }
        {
          const uint4 xa = __ldg(x0_u4 + u * 4 + 1);
          const uint4 xb = __ldg(x1_u4 + u * 4 + 1);
          q4nv_dot2_add_u32_bf16x8(vg0.y, xa, xb, dg0_0, dg0_1);
          q4nv_dot2_add_u32_bf16x8(vg1.y, xa, xb, dg1_0, dg1_1);
          q4nv_dot2_add_u32_bf16x8(vu0.y, xa, xb, du0_0, du0_1);
          q4nv_dot2_add_u32_bf16x8(vu1.y, xa, xb, du1_0, du1_1);
        }
        const float2 fg0 = q4nv_fast_e4m3x2_to_f2(sg0_u);
        const float2 fg1 = q4nv_fast_e4m3x2_to_f2(sg1_u);
        const float2 fu0 = q4nv_fast_e4m3x2_to_f2(su0_u);
        const float2 fu1 = q4nv_fast_e4m3x2_to_f2(su1_u);
        acc_g0_0 = fmaf(fg0.x, dg0_0, acc_g0_0); acc_g0_1 = fmaf(fg0.x, dg0_1, acc_g0_1);
        acc_g1_0 = fmaf(fg1.x, dg1_0, acc_g1_0); acc_g1_1 = fmaf(fg1.x, dg1_1, acc_g1_1);
        acc_u0_0 = fmaf(fu0.x, du0_0, acc_u0_0); acc_u0_1 = fmaf(fu0.x, du0_1, acc_u0_1);
        acc_u1_0 = fmaf(fu1.x, du1_0, acc_u1_0); acc_u1_1 = fmaf(fu1.x, du1_1, acc_u1_1);

        {
          const uint4 xa = __ldg(x0_u4 + u * 4 + 2);
          const uint4 xb = __ldg(x1_u4 + u * 4 + 2);
          q4nv_dot2_u32_bf16x8(vg0.z, xa, xb, dg0_0, dg0_1);
          q4nv_dot2_u32_bf16x8(vg1.z, xa, xb, dg1_0, dg1_1);
          q4nv_dot2_u32_bf16x8(vu0.z, xa, xb, du0_0, du0_1);
          q4nv_dot2_u32_bf16x8(vu1.z, xa, xb, du1_0, du1_1);
        }
        {
          const uint4 xa = __ldg(x0_u4 + u * 4 + 3);
          const uint4 xb = __ldg(x1_u4 + u * 4 + 3);
          q4nv_dot2_add_u32_bf16x8(vg0.w, xa, xb, dg0_0, dg0_1);
          q4nv_dot2_add_u32_bf16x8(vg1.w, xa, xb, dg1_0, dg1_1);
          q4nv_dot2_add_u32_bf16x8(vu0.w, xa, xb, du0_0, du0_1);
          q4nv_dot2_add_u32_bf16x8(vu1.w, xa, xb, du1_0, du1_1);
        }
        acc_g0_0 = fmaf(fg0.y, dg0_0, acc_g0_0); acc_g0_1 = fmaf(fg0.y, dg0_1, acc_g0_1);
        acc_g1_0 = fmaf(fg1.y, dg1_0, acc_g1_0); acc_g1_1 = fmaf(fg1.y, dg1_1, acc_g1_1);
        acc_u0_0 = fmaf(fu0.y, du0_0, acc_u0_0); acc_u0_1 = fmaf(fu0.y, du0_1, acc_u0_1);
        acc_u1_0 = fmaf(fu1.y, du1_0, acc_u1_0); acc_u1_1 = fmaf(fu1.y, du1_1, acc_u1_1);

        if (has_next) {
          vg0 = n_vg0; vg1 = n_vg1; vu0 = n_vu0; vu1 = n_vu1;
          sg0_u = n_sg0; sg1_u = n_sg1; su0_u = n_su0; su1_u = n_su1;
        }
      }
    }

    acc_g0_0 = q4nv_warp_sum(acc_g0_0); acc_g1_0 = q4nv_warp_sum(acc_g1_0);
    acc_u0_0 = q4nv_warp_sum(acc_u0_0); acc_u1_0 = q4nv_warp_sum(acc_u1_0);
    acc_g0_1 = q4nv_warp_sum(acc_g0_1); acc_g1_1 = q4nv_warp_sum(acc_g1_1);
    acc_u0_1 = q4nv_warp_sum(acc_u0_1); acc_u1_1 = q4nv_warp_sum(acc_u1_1);
    if (lane == iter) {
      my_bf2_0 = __floats2bfloat162_rn(
          q4nv_silu_f32(acc_g0_0 * go) * (acc_u0_0 * uo),
          q4nv_silu_f32(acc_g1_0 * go) * (acc_u1_0 * uo));
      my_bf2_1 = __floats2bfloat162_rn(
          q4nv_silu_f32(acc_g0_1 * go) * (acc_u0_1 * uo),
          q4nv_silu_f32(acc_g1_1 * go) * (acc_u1_1 * uo));
    }

    wg0 += 2 * h_w_u4;
    wu0 += 2 * h_w_u4;
    sg0 += 2 * h_w_u4;
    su0 += 2 * h_w_u4;
  }

  if (lane < 8) {
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair0) * I + row_base)[lane] = my_bf2_0;
    reinterpret_cast<__nv_bfloat162*>(
        mid + static_cast<size_t>(pair1) * I + row_base)[lane] = my_bf2_1;
  }
}

__device__ __forceinline__ void q4nv_few_gu_fast_c34(
    const uint4* x_u4, const int* pair_tokens, const int* pair_indices, int beg, bool has3,
    const uint4* wg_u4, const unsigned short* sg_u16, float go,
    const uint4* wu_u4, const unsigned short* su_u16, float uo,
    nv_bfloat16* mid, size_t exp_row_w, int row_base,
    int h_w_u4, int h_x_u4, int I, int lane) {
  const int tok0 = __ldg(pair_tokens + beg);
  const int tok1 = __ldg(pair_tokens + beg + 1);
  const int tok2 = __ldg(pair_tokens + beg + 2);
  const int tok3 = has3 ? __ldg(pair_tokens + beg + 3) : tok2;
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = __ldg(pair_indices + beg + 1);
  const int pair2 = __ldg(pair_indices + beg + 2);
  const int pair3 = has3 ? __ldg(pair_indices + beg + 3) : pair2;
  const uint4* x0_u4 = x_u4 + static_cast<size_t>(tok0) * h_x_u4;
  const uint4* x1_u4 = x_u4 + static_cast<size_t>(tok1) * h_x_u4;
  const uint4* x2_u4 = x_u4 + static_cast<size_t>(tok2) * h_x_u4;
  const uint4* x3_u4 = x_u4 + static_cast<size_t>(tok3) * h_x_u4;
  nv_bfloat16 my_bf0 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf1 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf2 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf3 = __float2bfloat16_rn(0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 16; ++iter) {
    const size_t r = exp_row_w + iter;
    const uint4* wg_r = wg_u4 + r * h_w_u4;
    const uint4* wu_r = wu_u4 + r * h_w_u4;
    const unsigned short* sg_r = sg_u16 + r * h_w_u4;
    const unsigned short* su_r = su_u16 + r * h_w_u4;
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;

#pragma unroll 1
    for (int u = lane; u < h_w_u4; u += 32) {
      const uint4 vg = ptx_ld_cs_u4(wg_r + u);
      const uint4 vu = ptx_ld_cs_u4(wu_r + u);
      const unsigned short sg_u = q4nv_ld_cs_u16(sg_r + u);
      const unsigned short su_u = q4nv_ld_cs_u16(su_r + u);
      const int xoff = u * 4;

      const float2 fg = q4nv_fast_e4m3x2_to_f2(sg_u);
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(vg.x, x0_u4 + xoff, x1_u4 + xoff, x2_u4 + xoff, x3_u4 + xoff, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(vg.y, x0_u4 + xoff + 1, x1_u4 + xoff + 1, x2_u4 + xoff + 1, x3_u4 + xoff + 1, has3, d0, d1, d2, d3);
        ag0 = fmaf(fg.x, d0, ag0); ag1 = fmaf(fg.x, d1, ag1);
        ag2 = fmaf(fg.x, d2, ag2); if (has3) ag3 = fmaf(fg.x, d3, ag3);
      }
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(vg.z, x0_u4 + xoff + 2, x1_u4 + xoff + 2, x2_u4 + xoff + 2, x3_u4 + xoff + 2, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(vg.w, x0_u4 + xoff + 3, x1_u4 + xoff + 3, x2_u4 + xoff + 3, x3_u4 + xoff + 3, has3, d0, d1, d2, d3);
        ag0 = fmaf(fg.y, d0, ag0); ag1 = fmaf(fg.y, d1, ag1);
        ag2 = fmaf(fg.y, d2, ag2); if (has3) ag3 = fmaf(fg.y, d3, ag3);
      }

      const float2 fu = q4nv_fast_e4m3x2_to_f2(su_u);
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(vu.x, x0_u4 + xoff, x1_u4 + xoff, x2_u4 + xoff, x3_u4 + xoff, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(vu.y, x0_u4 + xoff + 1, x1_u4 + xoff + 1, x2_u4 + xoff + 1, x3_u4 + xoff + 1, has3, d0, d1, d2, d3);
        au0 = fmaf(fu.x, d0, au0); au1 = fmaf(fu.x, d1, au1);
        au2 = fmaf(fu.x, d2, au2); if (has3) au3 = fmaf(fu.x, d3, au3);
      }
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(vu.z, x0_u4 + xoff + 2, x1_u4 + xoff + 2, x2_u4 + xoff + 2, x3_u4 + xoff + 2, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(vu.w, x0_u4 + xoff + 3, x1_u4 + xoff + 3, x2_u4 + xoff + 3, x3_u4 + xoff + 3, has3, d0, d1, d2, d3);
        au0 = fmaf(fu.y, d0, au0); au1 = fmaf(fu.y, d1, au1);
        au2 = fmaf(fu.y, d2, au2); if (has3) au3 = fmaf(fu.y, d3, au3);
      }
    }

    ag0 = q4nv_warp_sum(ag0); ag1 = q4nv_warp_sum(ag1); ag2 = q4nv_warp_sum(ag2);
    au0 = q4nv_warp_sum(au0); au1 = q4nv_warp_sum(au1); au2 = q4nv_warp_sum(au2);
    if (has3) {
      ag3 = q4nv_warp_sum(ag3);
      au3 = q4nv_warp_sum(au3);
    }
    if (lane == iter) {
      my_bf0 = __float2bfloat16_rn(q4nv_silu_f32(ag0 * go) * (au0 * uo));
      my_bf1 = __float2bfloat16_rn(q4nv_silu_f32(ag1 * go) * (au1 * uo));
      my_bf2 = __float2bfloat16_rn(q4nv_silu_f32(ag2 * go) * (au2 * uo));
      if (has3) my_bf3 = __float2bfloat16_rn(q4nv_silu_f32(ag3 * go) * (au3 * uo));
    }
  }

  if (lane < 16) {
    mid[static_cast<size_t>(pair0) * I + row_base + lane] = my_bf0;
    mid[static_cast<size_t>(pair1) * I + row_base + lane] = my_bf1;
    mid[static_cast<size_t>(pair2) * I + row_base + lane] = my_bf2;
    if (has3) mid[static_cast<size_t>(pair3) * I + row_base + lane] = my_bf3;
  }
}

)cuda"
R"cuda(
// Persistent 1D BN=64 BK=64 Gate+Up SwiGLU for Regime 2 (M <= 32, or M <= 64 && P <= 2*E).
// Uniform CTA fast path for cnt <= 4 (0 SMEM, 0 barriers, 512B/warp coalesced ld.cs.u4),
// falling back to 2-stage cp.async BF16-TC m16n8k16 MMA for cnt > 4.
// Grid: dim3(nv_persistent_grid, 1, 1), Block: dim3(32, 4, 1).
extern "C" __global__ __launch_bounds__(128, 5) void q4nv_few_gate_up_mma(
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    int g_outer_stride,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    int u_outer_stride,
    nv_bfloat16* __restrict__ mid,
    int H,
    int I) {
  const int U = __ldg(num_unique);
  const int n_blocks = I >> 6; // I / 64
  const int total_units = U * n_blocks;
  if (total_units <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;

  const int k_steps = H >> 6;  // H / 64 (4 groups per step)
  const int h_w_u4 = H >> 5;   // H / 32 (weight uint4 stride & u16 scale stride)
  const int h_s_u32 = H >> 6;  // H / 64 (4 UE4M3 scale bytes = 1 u32)
  const int h_x_u4 = H >> 3;   // H / 8  (BF16 uint4 stride in x)
  const int i_x_u4 = I >> 3;   // I / 8  (BF16 uint4 stride in mid)

  const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg);
  const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu);
  const unsigned short* sg_u16 = reinterpret_cast<const unsigned short*>(sg);
  const unsigned short* su_u16 = reinterpret_cast<const unsigned short*>(su);
  const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg);
  const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  struct FewGuStage {
    alignas(16) uint4 wg[64][2];
    alignas(16) uint4 wu[64][2];
    alignas(16) uint4 x[16][8];
    alignas(16) unsigned int sg[64];
    alignas(16) unsigned int su[64];
  };
  union FewGuShared {
    FewGuStage st[2];
    alignas(16) nv_bfloat16 epi[16][64];
  };
  __shared__ alignas(16) FewGuShared sh;
  __shared__ int s_tok[16];
  __shared__ int s_pair[16];

  for (int unit = static_cast<int>(blockIdx.x);
       unit < total_units;
       unit += static_cast<int>(gridDim.x)) {
    const int u_idx = unit / n_blocks;
    const int n_block = unit - u_idx * n_blocks;
    const int row0 = n_block * 64;

    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float go = q4nv_load_outer(g_outer, expert, g_outer_stride);
    const float uo = q4nv_load_outer(u_outer, expert, u_outer_stride);
    const size_t exp_row0 = static_cast<size_t>(expert) * I + row0;

    if (cnt == 1) {
      q4nv_few_gu_fast_c1(
          x_u4, pair_tokens, pair_indices, beg,
          wg_u4, sg_u16, go, wu_u4, su_u16, uo,
          mid, exp_row0 + warp * 16, row0 + warp * 16,
          h_w_u4, h_x_u4, I, lane);
      continue;
    }
    if (cnt == 2) {
      q4nv_few_gu_fast_c2(
          x_u4, pair_tokens, pair_indices, beg,
          wg_u4, sg_u16, go, wu_u4, su_u16, uo,
          mid, exp_row0 + warp * 16, row0 + warp * 16,
          h_w_u4, h_x_u4, I, lane);
      continue;
    }
    if (cnt <= 4) {
      q4nv_few_gu_fast_c34(
          x_u4, pair_tokens, pair_indices, beg, cnt == 4,
          wg_u4, sg_u16, go, wu_u4, su_u16, uo,
          mid, exp_row0 + warp * 16, row0 + warp * 16,
          h_w_u4, h_x_u4, I, lane);
      continue;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int wr = tid >> 1;                // 0..63
    const int wc = tid & 1;                 // 0..1
    const int wcs = wc ^ ((wr >> 2) & 1);   // bank-conflict-free uint4 swizzle
    const int xr = tid >> 3;                // 0..15
    const int xc = tid & 7;                 // 0..7
    const int xcs = xc ^ (xr & 7);          // bank-conflict-free x swizzle
    const int r0_w = warp * 16 + g;
    const int r1_w = r0_w + 8;
    const int r_swz = (g >> 2) & 1;

    const uint4* wg_src = wg_u4 + (exp_row0 + wr) * h_w_u4 + wc;
    const uint4* wu_src = wu_u4 + (exp_row0 + wr) * h_w_u4 + wc;
    const bool load_su = (tid >= 64);
    const unsigned int* s_src = (load_su ? su_u32 : sg_u32) +
        (exp_row0 + (tid & 63)) * h_s_u32;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      if (tid < cur_cnt) {
        s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      const bool has_hi = (cur_cnt > 8);
      const bool x_valid = (xr < cur_cnt);
      const uint4* x_src = x_u4 + static_cast<size_t>(x_valid ? s_tok[xr] : 0) * h_x_u4 + xc;

      auto load_stage = [&](int s_idx, int step) {
        FewGuStage& p = sh.st[s_idx];
        ptx_cp_async16_cg(&p.wg[wr][wcs], wg_src + step * 2);
        ptx_cp_async16_cg(&p.wu[wr][wcs], wu_src + step * 2);
        if (xr < 8 || has_hi) {
          q4nv_cp_async16_ca_zfill(&p.x[xr][xcs], x_src + step * 8, x_valid);
        }
        ptx_cp_async4_ca(load_su ? &p.su[tid & 63] : &p.sg[tid & 63], s_src + step);
        ptx_cp_commit();
      };

      load_stage(0, 0);

      float tg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float tg1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float tu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float tu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
      for (int step = 0; step < k_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
          load_stage(nxt, step + 1);
          ptx_cp_wait<1>();
        } else {
          ptx_cp_wait<0>();
        }
        __syncthreads();

        const FewGuStage& p = sh.st[cur];
        const unsigned int sg0_u32 = p.sg[r0_w];
        const unsigned int sg1_u32 = p.sg[r1_w];
        const unsigned int su0_u32 = p.su[r0_w];
        const unsigned int su1_u32 = p.su[r1_w];
        const uint4* sx0_row = p.x[g];
        const uint4* sx1_row = p.x[g + 8];
)cuda"
R"cuda(
#pragma unroll 1
        for (int half = 0; half < 2; ++half) {
          const int w_col = half ^ r_swz;
          const float2 sg0_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (sg0_u32 & 0xFFFFu) : (sg0_u32 >> 16)));
          const float2 sg1_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (sg1_u32 & 0xFFFFu) : (sg1_u32 >> 16)));
          const float2 su0_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (su0_u32 & 0xFFFFu) : (su0_u32 >> 16)));
          const float2 su1_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (su1_u32 & 0xFFFFu) : (su1_u32 >> 16)));

          // Load x for both groups in this half once and reuse across Gate + Up!
          const int g0 = half * 2;
          const int g1 = g0 + 1;
          const unsigned int b0_0a = reinterpret_cast<const unsigned int*>(&sx0_row[(g0 * 2) ^ g])[t];
          const unsigned int b1_0a = reinterpret_cast<const unsigned int*>(&sx0_row[(g0 * 2 + 1) ^ g])[t];
          const unsigned int b0_0b = reinterpret_cast<const unsigned int*>(&sx0_row[(g1 * 2) ^ g])[t];
          const unsigned int b1_0b = reinterpret_cast<const unsigned int*>(&sx0_row[(g1 * 2 + 1) ^ g])[t];

          // Gate MMA (both sub-groups)
          {
            const uint4 wg0_v = p.wg[r0_w][w_col];
            const uint4 wg1_v = p.wg[r1_w][w_col];
            {
              const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((wg0_v.x >> (t * 8)) & 0xFFu);
              const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((wg1_v.x >> (t * 8)) & 0xFFu);
              const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((wg0_v.y >> (t * 8)) & 0xFFu);
              const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((wg1_v.y >> (t * 8)) & 0xFFu);
              float d0[4];
              ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0a, b1_0a);
              tg0[0] = fmaf(sg0_f.x, d0[0], tg0[0]);
              tg0[1] = fmaf(sg0_f.x, d0[1], tg0[1]);
              tg0[2] = fmaf(sg1_f.x, d0[2], tg0[2]);
              tg0[3] = fmaf(sg1_f.x, d0[3], tg0[3]);
              if (has_hi) {
                const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g0 * 2) ^ g])[t];
                const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g0 * 2 + 1) ^ g])[t];
                float d1[4];
                ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
                tg1[0] = fmaf(sg0_f.x, d1[0], tg1[0]);
                tg1[1] = fmaf(sg0_f.x, d1[1], tg1[1]);
                tg1[2] = fmaf(sg1_f.x, d1[2], tg1[2]);
                tg1[3] = fmaf(sg1_f.x, d1[3], tg1[3]);
              }
            }
            {
              const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((wg0_v.z >> (t * 8)) & 0xFFu);
              const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((wg1_v.z >> (t * 8)) & 0xFFu);
              const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((wg0_v.w >> (t * 8)) & 0xFFu);
              const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((wg1_v.w >> (t * 8)) & 0xFFu);
              float d0[4];
              ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0b, b1_0b);
              tg0[0] = fmaf(sg0_f.y, d0[0], tg0[0]);
              tg0[1] = fmaf(sg0_f.y, d0[1], tg0[1]);
              tg0[2] = fmaf(sg1_f.y, d0[2], tg0[2]);
              tg0[3] = fmaf(sg1_f.y, d0[3], tg0[3]);
              if (has_hi) {
                const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g1 * 2) ^ g])[t];
                const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g1 * 2 + 1) ^ g])[t];
                float d1[4];
                ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
                tg1[0] = fmaf(sg0_f.y, d1[0], tg1[0]);
                tg1[1] = fmaf(sg0_f.y, d1[1], tg1[1]);
                tg1[2] = fmaf(sg1_f.y, d1[2], tg1[2]);
                tg1[3] = fmaf(sg1_f.y, d1[3], tg1[3]);
              }
            }
          }

          // Up MMA (both sub-groups, reuses b0_0a..b1_0b!)
          {
            const uint4 wu0_v = p.wu[r0_w][w_col];
            const uint4 wu1_v = p.wu[r1_w][w_col];
            {
              const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((wu0_v.x >> (t * 8)) & 0xFFu);
              const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((wu1_v.x >> (t * 8)) & 0xFFu);
              const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((wu0_v.y >> (t * 8)) & 0xFFu);
              const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((wu1_v.y >> (t * 8)) & 0xFFu);
              float d0[4];
              ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0a, b1_0a);
              tu0[0] = fmaf(su0_f.x, d0[0], tu0[0]);
              tu0[1] = fmaf(su0_f.x, d0[1], tu0[1]);
              tu0[2] = fmaf(su1_f.x, d0[2], tu0[2]);
              tu0[3] = fmaf(su1_f.x, d0[3], tu0[3]);
              if (has_hi) {
                const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g0 * 2) ^ g])[t];
                const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g0 * 2 + 1) ^ g])[t];
                float d1[4];
                ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
                tu1[0] = fmaf(su0_f.x, d1[0], tu1[0]);
                tu1[1] = fmaf(su0_f.x, d1[1], tu1[1]);
                tu1[2] = fmaf(su1_f.x, d1[2], tu1[2]);
                tu1[3] = fmaf(su1_f.x, d1[3], tu1[3]);
              }
            }
            {
              const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((wu0_v.z >> (t * 8)) & 0xFFu);
              const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((wu1_v.z >> (t * 8)) & 0xFFu);
              const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((wu0_v.w >> (t * 8)) & 0xFFu);
              const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((wu1_v.w >> (t * 8)) & 0xFFu);
              float d0[4];
              ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0b, b1_0b);
              tu0[0] = fmaf(su0_f.y, d0[0], tu0[0]);
              tu0[1] = fmaf(su0_f.y, d0[1], tu0[1]);
              tu0[2] = fmaf(su1_f.y, d0[2], tu0[2]);
              tu0[3] = fmaf(su1_f.y, d0[3], tu0[3]);
              if (has_hi) {
                const unsigned int b0_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g1 * 2) ^ g])[t];
                const unsigned int b1_1 = reinterpret_cast<const unsigned int*>(&sx1_row[(g1 * 2 + 1) ^ g])[t];
                float d1[4];
                ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
                tu1[0] = fmaf(su0_f.y, d1[0], tu1[0]);
                tu1[1] = fmaf(su0_f.y, d1[1], tu1[1]);
                tu1[2] = fmaf(su1_f.y, d1[2], tu1[2]);
                tu1[3] = fmaf(su1_f.y, d1[3], tu1[3]);
              }
            }
          }
        }
        __syncthreads();
      }

      // Epilogue: fuse SwiGLU -> SMEM -> 100% coalesced uint4 stores!
      if (2 * t < cur_cnt) {
        sh.epi[2 * t][r0_w] = __float2bfloat16_rn(q4nv_silu_f32(tg0[0] * go) * (tu0[0] * uo));
        sh.epi[2 * t][r1_w] = __float2bfloat16_rn(q4nv_silu_f32(tg0[2] * go) * (tu0[2] * uo));
      }
      if (2 * t + 1 < cur_cnt) {
        sh.epi[2 * t + 1][r0_w] = __float2bfloat16_rn(q4nv_silu_f32(tg0[1] * go) * (tu0[1] * uo));
        sh.epi[2 * t + 1][r1_w] = __float2bfloat16_rn(q4nv_silu_f32(tg0[3] * go) * (tu0[3] * uo));
      }
      if (has_hi) {
        if (8 + 2 * t < cur_cnt) {
          sh.epi[8 + 2 * t][r0_w] = __float2bfloat16_rn(q4nv_silu_f32(tg1[0] * go) * (tu1[0] * uo));
          sh.epi[8 + 2 * t][r1_w] = __float2bfloat16_rn(q4nv_silu_f32(tg1[2] * go) * (tu1[2] * uo));
        }
        if (8 + 2 * t + 1 < cur_cnt) {
          sh.epi[8 + 2 * t + 1][r0_w] = __float2bfloat16_rn(q4nv_silu_f32(tg1[1] * go) * (tu1[1] * uo));
          sh.epi[8 + 2 * t + 1][r1_w] = __float2bfloat16_rn(q4nv_silu_f32(tg1[3] * go) * (tu1[3] * uo));
        }
      }
      __syncthreads();

      if (xr < cur_cnt) {
        reinterpret_cast<uint4*>(mid)[static_cast<size_t>(s_pair[xr]) * i_x_u4 + n_block * 8 + xc] =
            reinterpret_cast<const uint4*>(sh.epi[xr])[xc];
      }
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
__device__ __forceinline__ void q4nv_few_dn_fast_c1(
    const uint4* mid_u4, const int* pair_indices, int beg,
    const uint4* wd_u4, const unsigned short* sd_u16, float d_o,
    nv_bfloat16* down_out, size_t hw_exp_row, int hw_row0,
    int i_w_u4, int i_x_u4, int H, int hlane) {
  const int pair0 = __ldg(pair_indices + beg);
  const uint4* m0_u4 = mid_u4 + static_cast<size_t>(pair0) * i_x_u4;
  __nv_bfloat162 my_bf2 = __floats2bfloat162_rn(0.0f, 0.0f);

  const uint4* wd0 = wd_u4 + hw_exp_row * i_w_u4;
  const unsigned short* sd0 = sd_u16 + hw_exp_row * i_w_u4;

  uint4 w0 = make_uint4(0, 0, 0, 0);
  uint4 w1 = make_uint4(0, 0, 0, 0);
  unsigned short sc0_u = 0, sc1_u = 0;

  if (hlane < i_w_u4) {
    w0 = ptx_ld_cs_u4(wd0 + hlane);
    w1 = ptx_ld_cs_u4(wd0 + i_w_u4 + hlane);
    sc0_u = q4nv_ld_cs_u16(sd0 + hlane);
    sc1_u = q4nv_ld_cs_u16(sd0 + i_w_u4 + hlane);
  }

#pragma unroll 1
  for (int iter = 0; iter < 4; ++iter) {
    float acc0 = 0.0f, acc1 = 0.0f;

    if (hlane < i_w_u4) {
#pragma unroll 1
      for (int u = hlane; u < i_w_u4; u += 16) {
        const int nu = u + 16;
        const bool has_intra = (nu < i_w_u4);
        const bool has_next = has_intra || (iter + 1 < 4);
        uint4 n_w0, n_w1;
        unsigned short n_sc0 = 0, n_sc1 = 0;
        if (has_next) {
          const int off = has_intra ? nu : (2 * i_w_u4 + hlane);
          n_w0 = ptx_ld_cs_u4(wd0 + off);
          n_w1 = ptx_ld_cs_u4(wd0 + off + i_w_u4);
          n_sc0 = q4nv_ld_cs_u16(sd0 + off);
          n_sc1 = q4nv_ld_cs_u16(sd0 + off + i_w_u4);
        }

        float d0, d1;
        {
          const uint4 m0 = __ldg(m0_u4 + u * 4 + 0);
          const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&m0);
          const float2 f0 = __bfloat1622float2(mp[0]);
          const float2 f1 = __bfloat1622float2(mp[1]);
          const float2 f2 = __bfloat1622float2(mp[2]);
          const float2 f3 = __bfloat1622float2(mp[3]);
          d0 = q4nv_dot_u32_f2x4(w0.x, f0, f1, f2, f3);
          d1 = q4nv_dot_u32_f2x4(w1.x, f0, f1, f2, f3);
        }
        {
          const uint4 m1 = __ldg(m0_u4 + u * 4 + 1);
          const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&m1);
          const float2 f0 = __bfloat1622float2(mp[0]);
          const float2 f1 = __bfloat1622float2(mp[1]);
          const float2 f2 = __bfloat1622float2(mp[2]);
          const float2 f3 = __bfloat1622float2(mp[3]);
          d0 += q4nv_dot_u32_f2x4(w0.y, f0, f1, f2, f3);
          d1 += q4nv_dot_u32_f2x4(w1.y, f0, f1, f2, f3);
        }
        const float2 fsc0 = q4nv_fast_e4m3x2_to_f2(sc0_u);
        const float2 fsc1 = q4nv_fast_e4m3x2_to_f2(sc1_u);
        acc0 = fmaf(fsc0.x, d0, acc0);
        acc1 = fmaf(fsc1.x, d1, acc1);

        {
          const uint4 m2 = __ldg(m0_u4 + u * 4 + 2);
          const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&m2);
          const float2 f0 = __bfloat1622float2(mp[0]);
          const float2 f1 = __bfloat1622float2(mp[1]);
          const float2 f2 = __bfloat1622float2(mp[2]);
          const float2 f3 = __bfloat1622float2(mp[3]);
          d0 = q4nv_dot_u32_f2x4(w0.z, f0, f1, f2, f3);
          d1 = q4nv_dot_u32_f2x4(w1.z, f0, f1, f2, f3);
        }
        {
          const uint4 m3 = __ldg(m0_u4 + u * 4 + 3);
          const __nv_bfloat162* mp = reinterpret_cast<const __nv_bfloat162*>(&m3);
          const float2 f0 = __bfloat1622float2(mp[0]);
          const float2 f1 = __bfloat1622float2(mp[1]);
          const float2 f2 = __bfloat1622float2(mp[2]);
          const float2 f3 = __bfloat1622float2(mp[3]);
          d0 += q4nv_dot_u32_f2x4(w0.w, f0, f1, f2, f3);
          d1 += q4nv_dot_u32_f2x4(w1.w, f0, f1, f2, f3);
        }
        acc0 = fmaf(fsc0.y, d0, acc0);
        acc1 = fmaf(fsc1.y, d1, acc1);

        if (has_next) {
          w0 = n_w0; w1 = n_w1;
          sc0_u = n_sc0; sc1_u = n_sc1;
        }
      }
    }

    acc0 = q4nv_halfwarp_sum(acc0);
    acc1 = q4nv_halfwarp_sum(acc1);
    if (hlane == iter) {
      my_bf2 = __floats2bfloat162_rn(acc0 * d_o, acc1 * d_o);
    }

    wd0 += 2 * i_w_u4;
    sd0 += 2 * i_w_u4;
  }

  if (hlane < 4) {
    reinterpret_cast<__nv_bfloat162*>(
        down_out + static_cast<size_t>(pair0) * H + hw_row0)[hlane] = my_bf2;
  }
}

__device__ __forceinline__ void q4nv_few_dn_fast_c2(
    const uint4* mid_u4, const int* pair_indices, int beg,
    const uint4* wd_u4, const unsigned short* sd_u16, float d_o,
    nv_bfloat16* down_out, size_t hw_exp_row, int hw_row0,
    int i_w_u4, int i_x_u4, int H, int hlane) {
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = __ldg(pair_indices + beg + 1);
  const uint4* m0_u4 = mid_u4 + static_cast<size_t>(pair0) * i_x_u4;
  const uint4* m1_u4 = mid_u4 + static_cast<size_t>(pair1) * i_x_u4;
  __nv_bfloat162 my_bf2_a = __floats2bfloat162_rn(0.0f, 0.0f);
  __nv_bfloat162 my_bf2_b = __floats2bfloat162_rn(0.0f, 0.0f);

  const uint4* wd0 = wd_u4 + hw_exp_row * i_w_u4;
  const unsigned short* sd0 = sd_u16 + hw_exp_row * i_w_u4;

  uint4 w0 = make_uint4(0, 0, 0, 0);
  uint4 w1 = make_uint4(0, 0, 0, 0);
  unsigned short sc0_u = 0, sc1_u = 0;

  if (hlane < i_w_u4) {
    w0 = ptx_ld_cs_u4(wd0 + hlane);
    w1 = ptx_ld_cs_u4(wd0 + i_w_u4 + hlane);
    sc0_u = q4nv_ld_cs_u16(sd0 + hlane);
    sc1_u = q4nv_ld_cs_u16(sd0 + i_w_u4 + hlane);
  }

#pragma unroll 1
  for (int iter = 0; iter < 4; ++iter) {
    float acc0_a = 0.0f, acc1_a = 0.0f, acc0_b = 0.0f, acc1_b = 0.0f;

    if (hlane < i_w_u4) {
#pragma unroll 1
      for (int u = hlane; u < i_w_u4; u += 16) {
        const int nu = u + 16;
        const bool has_intra = (nu < i_w_u4);
        const bool has_next = has_intra || (iter + 1 < 4);
        uint4 n_w0, n_w1;
        unsigned short n_sc0 = 0, n_sc1 = 0;
        if (has_next) {
          const int off = has_intra ? nu : (2 * i_w_u4 + hlane);
          n_w0 = ptx_ld_cs_u4(wd0 + off);
          n_w1 = ptx_ld_cs_u4(wd0 + off + i_w_u4);
          n_sc0 = q4nv_ld_cs_u16(sd0 + off);
          n_sc1 = q4nv_ld_cs_u16(sd0 + off + i_w_u4);
        }

        float d0_a, d1_a, d0_b, d1_b;
        {
          const uint4 ma = __ldg(m0_u4 + u * 4 + 0);
          const uint4 mb = __ldg(m1_u4 + u * 4 + 0);
          q4nv_dot2_u32_bf16x8(w0.x, ma, mb, d0_a, d0_b);
          q4nv_dot2_u32_bf16x8(w1.x, ma, mb, d1_a, d1_b);
        }
        {
          const uint4 ma = __ldg(m0_u4 + u * 4 + 1);
          const uint4 mb = __ldg(m1_u4 + u * 4 + 1);
          q4nv_dot2_add_u32_bf16x8(w0.y, ma, mb, d0_a, d0_b);
          q4nv_dot2_add_u32_bf16x8(w1.y, ma, mb, d1_a, d1_b);
        }
        const float2 fsc0 = q4nv_fast_e4m3x2_to_f2(sc0_u);
        const float2 fsc1 = q4nv_fast_e4m3x2_to_f2(sc1_u);
        acc0_a = fmaf(fsc0.x, d0_a, acc0_a); acc0_b = fmaf(fsc0.x, d0_b, acc0_b);
        acc1_a = fmaf(fsc1.x, d1_a, acc1_a); acc1_b = fmaf(fsc1.x, d1_b, acc1_b);

        {
          const uint4 ma = __ldg(m0_u4 + u * 4 + 2);
          const uint4 mb = __ldg(m1_u4 + u * 4 + 2);
          q4nv_dot2_u32_bf16x8(w0.z, ma, mb, d0_a, d0_b);
          q4nv_dot2_u32_bf16x8(w1.z, ma, mb, d1_a, d1_b);
        }
        {
          const uint4 ma = __ldg(m0_u4 + u * 4 + 3);
          const uint4 mb = __ldg(m1_u4 + u * 4 + 3);
          q4nv_dot2_add_u32_bf16x8(w0.w, ma, mb, d0_a, d0_b);
          q4nv_dot2_add_u32_bf16x8(w1.w, ma, mb, d1_a, d1_b);
        }
        acc0_a = fmaf(fsc0.y, d0_a, acc0_a); acc0_b = fmaf(fsc0.y, d0_b, acc0_b);
        acc1_a = fmaf(fsc1.y, d1_a, acc1_a); acc1_b = fmaf(fsc1.y, d1_b, acc1_b);

        if (has_next) {
          w0 = n_w0; w1 = n_w1;
          sc0_u = n_sc0; sc1_u = n_sc1;
        }
      }
    }

    acc0_a = q4nv_halfwarp_sum(acc0_a); acc1_a = q4nv_halfwarp_sum(acc1_a);
    acc0_b = q4nv_halfwarp_sum(acc0_b); acc1_b = q4nv_halfwarp_sum(acc1_b);
    if (hlane == iter) {
      my_bf2_a = __floats2bfloat162_rn(acc0_a * d_o, acc1_a * d_o);
      my_bf2_b = __floats2bfloat162_rn(acc0_b * d_o, acc1_b * d_o);
    }

    wd0 += 2 * i_w_u4;
    sd0 += 2 * i_w_u4;
  }

  if (hlane < 4) {
    reinterpret_cast<__nv_bfloat162*>(
        down_out + static_cast<size_t>(pair0) * H + hw_row0)[hlane] = my_bf2_a;
    reinterpret_cast<__nv_bfloat162*>(
        down_out + static_cast<size_t>(pair1) * H + hw_row0)[hlane] = my_bf2_b;
  }
}

__device__ __forceinline__ void q4nv_few_dn_fast_c34(
    const uint4* mid_u4, const int* pair_indices, int beg, bool has3,
    const uint4* wd_u4, const unsigned short* sd_u16, float d_o,
    nv_bfloat16* down_out, size_t hw_exp_row, int hw_row0,
    int i_w_u4, int i_x_u4, int H, int hlane) {
  const int pair0 = __ldg(pair_indices + beg);
  const int pair1 = __ldg(pair_indices + beg + 1);
  const int pair2 = __ldg(pair_indices + beg + 2);
  const int pair3 = has3 ? __ldg(pair_indices + beg + 3) : pair2;
  const uint4* m0_u4 = mid_u4 + static_cast<size_t>(pair0) * i_x_u4;
  const uint4* m1_u4 = mid_u4 + static_cast<size_t>(pair1) * i_x_u4;
  const uint4* m2_u4 = mid_u4 + static_cast<size_t>(pair2) * i_x_u4;
  const uint4* m3_u4 = mid_u4 + static_cast<size_t>(pair3) * i_x_u4;
  nv_bfloat16 my_bf0 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf1 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf2 = __float2bfloat16_rn(0.0f);
  nv_bfloat16 my_bf3 = __float2bfloat16_rn(0.0f);

#pragma unroll 1
  for (int iter = 0; iter < 8; ++iter) {
    const size_t r = hw_exp_row + iter;
    const uint4* wd_r = wd_u4 + r * i_w_u4;
    const unsigned short* sd_r = sd_u16 + r * i_w_u4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

#pragma unroll 1
    for (int u = hlane; u < i_w_u4; u += 16) {
      const uint4 w = ptx_ld_cs_u4(wd_r + u);
      const float2 fsc = q4nv_fast_e4m3x2_to_f2(q4nv_ld_cs_u16(sd_r + u));
      const int moff = u * 4;
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(w.x, m0_u4 + moff, m1_u4 + moff, m2_u4 + moff, m3_u4 + moff, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(w.y, m0_u4 + moff + 1, m1_u4 + moff + 1, m2_u4 + moff + 1, m3_u4 + moff + 1, has3, d0, d1, d2, d3);
        a0 = fmaf(fsc.x, d0, a0); a1 = fmaf(fsc.x, d1, a1);
        a2 = fmaf(fsc.x, d2, a2); if (has3) a3 = fmaf(fsc.x, d3, a3);
      }
      {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4nv_dot_u32_c34(w.z, m0_u4 + moff + 2, m1_u4 + moff + 2, m2_u4 + moff + 2, m3_u4 + moff + 2, has3, d0, d1, d2, d3);
        q4nv_dot_u32_c34(w.w, m0_u4 + moff + 3, m1_u4 + moff + 3, m2_u4 + moff + 3, m3_u4 + moff + 3, has3, d0, d1, d2, d3);
        a0 = fmaf(fsc.y, d0, a0); a1 = fmaf(fsc.y, d1, a1);
        a2 = fmaf(fsc.y, d2, a2); if (has3) a3 = fmaf(fsc.y, d3, a3);
      }
    }

    a0 = q4nv_halfwarp_sum(a0); a1 = q4nv_halfwarp_sum(a1); a2 = q4nv_halfwarp_sum(a2);
    if (has3) a3 = q4nv_halfwarp_sum(a3);
    if (hlane == iter) {
      my_bf0 = __float2bfloat16_rn(a0 * d_o);
      my_bf1 = __float2bfloat16_rn(a1 * d_o);
      my_bf2 = __float2bfloat16_rn(a2 * d_o);
      if (has3) my_bf3 = __float2bfloat16_rn(a3 * d_o);
    }
  }

  if (hlane < 8) {
    down_out[static_cast<size_t>(pair0) * H + hw_row0 + hlane] = my_bf0;
    down_out[static_cast<size_t>(pair1) * H + hw_row0 + hlane] = my_bf1;
    down_out[static_cast<size_t>(pair2) * H + hw_row0 + hlane] = my_bf2;
    if (has3) down_out[static_cast<size_t>(pair3) * H + hw_row0 + hlane] = my_bf3;
  }
}

)cuda"
R"cuda(
// Persistent 1D BN=64 BK=64 Down projection for Regime 2 (M <= 32, or M <= 64 && P <= 2*E).
// Uniform CTA fast path for cnt <= 4 (16 lanes/row, 0 SMEM, 0 barriers, coalesced ld.cs.u4),
// falling back to 2-stage cp.async BF16-TC m16n8k16 MMA for cnt > 4.
// Grid: dim3(nv_persistent_grid, 1, 1), Block: dim3(32, 4, 1).
extern "C" __global__ __launch_bounds__(128, 6) void q4nv_few_down_mma(
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    int d_outer_stride,
    nv_bfloat16* __restrict__ down_out,
    int H,
    int I) {
  const int U = __ldg(num_unique);
  const int n_blocks = H >> 6; // H / 64
  const int total_units = U * n_blocks;
  if (total_units <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;

  const int k_steps = I >> 6;  // I / 64 (4 groups per step)
  const int i_w_u4 = I >> 5;   // I / 32 (weight uint4 stride & u16 scale stride)
  const int i_s_u32 = I >> 6;  // I / 64 (scale u32 stride)
  const int i_x_u4 = I >> 3;   // I / 8  (BF16 uint4 stride in mid)
  const int h_x_u4 = H >> 3;   // H / 8  (BF16 uint4 stride in down_out)

  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd);
  const unsigned short* sd_u16 = reinterpret_cast<const unsigned short*>(sd);
  const unsigned int* sd_u32 = reinterpret_cast<const unsigned int*>(sd);
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);

  struct FewDnStage {
    alignas(16) uint4 wd[64][2];
    alignas(16) uint4 x[16][8];
    alignas(16) unsigned int sd[64];
  };
  union FewDnShared {
    FewDnStage st[2];
    alignas(16) nv_bfloat16 epi[16][64];
  };
  __shared__ alignas(16) FewDnShared sh;
  __shared__ int s_pair[16];

  for (int unit = static_cast<int>(blockIdx.x);
       unit < total_units;
       unit += static_cast<int>(gridDim.x)) {
    const int u_idx = unit / n_blocks;
    const int n_block = unit - u_idx * n_blocks;
    const int row0 = n_block * 64;

    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const float d_o = q4nv_load_outer(d_outer, expert, d_outer_stride);
    const size_t exp_row0 = static_cast<size_t>(expert) * H + row0;

    if (cnt <= 4) {
      const int sub = lane >> 4;
      const int hlane = lane & 15;
      const size_t hw_exp_row = exp_row0 + warp * 16 + sub * 8;
      const int hw_row0 = row0 + warp * 16 + sub * 8;
      if (cnt == 1) {
        q4nv_few_dn_fast_c1(
            mid_u4, pair_indices, beg, wd_u4, sd_u16, d_o,
            down_out, hw_exp_row, hw_row0, i_w_u4, i_x_u4, H, hlane);
      } else if (cnt == 2) {
        q4nv_few_dn_fast_c2(
            mid_u4, pair_indices, beg, wd_u4, sd_u16, d_o,
            down_out, hw_exp_row, hw_row0, i_w_u4, i_x_u4, H, hlane);
      } else {
        q4nv_few_dn_fast_c34(
            mid_u4, pair_indices, beg, cnt == 4, wd_u4, sd_u16, d_o,
            down_out, hw_exp_row, hw_row0, i_w_u4, i_x_u4, H, hlane);
      }
      continue;
    }

    const int g = lane >> 2;
    const int t = lane & 3;
    const int wr = tid >> 1;
    const int wc = tid & 1;
    const int wcs = wc ^ ((wr >> 2) & 1);
    const int xr = tid >> 3;
    const int xc = tid & 7;
    const int xcs = xc ^ (xr & 7);
    const int r0_w = warp * 16 + g;
    const int r1_w = r0_w + 8;
    const int r_swz = (g >> 2) & 1;

    const uint4* wd_src = wd_u4 + (exp_row0 + wr) * i_w_u4 + wc;
    const unsigned int* sd_src = (tid < 64) ? (sd_u32 + (exp_row0 + tid) * i_s_u32) : sd_u32;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      if (tid < cur_cnt) {
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      const bool has_hi = (cur_cnt > 8);
      const bool x_valid = (xr < cur_cnt);
      const uint4* m_src = mid_u4 + static_cast<size_t>(x_valid ? s_pair[xr] : 0) * i_x_u4 + xc;

      auto load_stage = [&](int s_idx, int step) {
        FewDnStage& p = sh.st[s_idx];
        ptx_cp_async16_cg(&p.wd[wr][wcs], wd_src + step * 2);
        if (xr < 8 || has_hi) {
          q4nv_cp_async16_ca_zfill(&p.x[xr][xcs], m_src + step * 8, x_valid);
        }
        if (tid < 64) ptx_cp_async4_ca(&p.sd[tid], sd_src + step);
        ptx_cp_commit();
      };

      load_stage(0, 0);

      float td0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float td1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
      for (int step = 0; step < k_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < k_steps) {
          load_stage(nxt, step + 1);
          ptx_cp_wait<1>();
        } else {
          ptx_cp_wait<0>();
        }
        __syncthreads();

        const FewDnStage& p = sh.st[cur];
        const unsigned int sd0_u32 = p.sd[r0_w];
        const unsigned int sd1_u32 = p.sd[r1_w];
        const uint4* sx0_row = p.x[g];
        const uint4* sx1_row = p.x[g + 8];

#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int w_col = half ^ r_swz;
          const uint4 wd0_v = p.wd[r0_w][w_col];
          const uint4 wd1_v = p.wd[r1_w][w_col];
          const float2 sd0_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (sd0_u32 & 0xFFFFu) : (sd0_u32 >> 16)));
          const float2 sd1_f = q4nv_fast_e4m3x2_to_f2(
              static_cast<unsigned short>(half == 0 ? (sd1_u32 & 0xFFFFu) : (sd1_u32 >> 16)));

#pragma unroll
          for (int sg_i = 0; sg_i < 2; ++sg_i) {
            const int grp = half * 2 + sg_i;
            const unsigned int b0_0 =
                reinterpret_cast<const unsigned int*>(&sx0_row[(grp * 2) ^ g])[t];
            const unsigned int b1_0 =
                reinterpret_cast<const unsigned int*>(&sx0_row[(grp * 2 + 1) ^ g])[t];
            const unsigned int w0_lo = (sg_i == 0) ? wd0_v.x : wd0_v.z;
            const unsigned int w0_hi = (sg_i == 0) ? wd0_v.y : wd0_v.w;
            const unsigned int w1_lo = (sg_i == 0) ? wd1_v.x : wd1_v.z;
            const unsigned int w1_hi = (sg_i == 0) ? wd1_v.y : wd1_v.w;
            const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((w0_lo >> (t * 8)) & 0xFFu);
            const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((w1_lo >> (t * 8)) & 0xFFu);
            const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((w0_hi >> (t * 8)) & 0xFFu);
            const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((w1_hi >> (t * 8)) & 0xFFu);
            const float sc0 = (sg_i == 0) ? sd0_f.x : sd0_f.y;
            const float sc1 = (sg_i == 0) ? sd1_f.x : sd1_f.y;

            float d0[4];
            ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
            td0[0] = fmaf(sc0, d0[0], td0[0]);
            td0[1] = fmaf(sc0, d0[1], td0[1]);
            td0[2] = fmaf(sc1, d0[2], td0[2]);
            td0[3] = fmaf(sc1, d0[3], td0[3]);

            if (has_hi) {
              const unsigned int b0_1 =
                  reinterpret_cast<const unsigned int*>(&sx1_row[(grp * 2) ^ g])[t];
              const unsigned int b1_1 =
                  reinterpret_cast<const unsigned int*>(&sx1_row[(grp * 2 + 1) ^ g])[t];
              float d1[4];
              ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
              td1[0] = fmaf(sc0, d1[0], td1[0]);
              td1[1] = fmaf(sc0, d1[1], td1[1]);
              td1[2] = fmaf(sc1, d1[2], td1[2]);
              td1[3] = fmaf(sc1, d1[3], td1[3]);
            }
          }
        }
        __syncthreads();
      }

      if (2 * t < cur_cnt) {
        sh.epi[2 * t][r0_w] = __float2bfloat16_rn(td0[0] * d_o);
        sh.epi[2 * t][r1_w] = __float2bfloat16_rn(td0[2] * d_o);
      }
      if (2 * t + 1 < cur_cnt) {
        sh.epi[2 * t + 1][r0_w] = __float2bfloat16_rn(td0[1] * d_o);
        sh.epi[2 * t + 1][r1_w] = __float2bfloat16_rn(td0[3] * d_o);
      }
      if (has_hi) {
        if (8 + 2 * t < cur_cnt) {
          sh.epi[8 + 2 * t][r0_w] = __float2bfloat16_rn(td1[0] * d_o);
          sh.epi[8 + 2 * t][r1_w] = __float2bfloat16_rn(td1[2] * d_o);
        }
        if (8 + 2 * t + 1 < cur_cnt) {
          sh.epi[8 + 2 * t + 1][r0_w] = __float2bfloat16_rn(td1[1] * d_o);
          sh.epi[8 + 2 * t + 1][r1_w] = __float2bfloat16_rn(td1[3] * d_o);
        }
      }
      __syncthreads();

      if (xr < cur_cnt) {
        reinterpret_cast<uint4*>(down_out)[static_cast<size_t>(s_pair[xr]) * h_x_u4 + n_block * 8 + xc] =
            reinterpret_cast<const uint4*>(sh.epi[xr])[xc];
      }
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
// Zero-atomic deterministic FP32 combine (+ optional sigmoid(shared_logits)*shared_out).
// SHARED_MODE: 0=none, 1=unweighted shared_out, 2=BF16 shared_logits, 3=FP32 shared_logits.
// INDEXED=false: down_out is in natural [M*K, H] order (Regime 2).
// INDEXED=true:  down_out is in sorted order, indexed via pair_to_sorted[m*K+k] (Regime 3).
// Grid: dim3((H / 8 + 255) / 256, M, 1), Block: dim3(256, 1, 1).
template <int SHARED_MODE, bool INDEXED>
__global__ __launch_bounds__(256, 4) void q4nv_combine(
    const nv_bfloat16* __restrict__ down_out,
    const float* __restrict__ top_w,
    const int* __restrict__ pair_to_sorted,
    const unsigned int* __restrict__ top_ids,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int M,
    int H,
    int top_k,
    int E) {
  const int m = static_cast<int>(blockIdx.y);
  const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  const int h8 = H >> 3;
  if (m >= M || c8 >= h8) return;

  const uint4* dn_u4 = reinterpret_cast<const uint4*>(down_out);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  for (int k = 0; k < top_k; ++k) {
    const int pair = m * top_k + k;
    int row;
    if constexpr (INDEXED) {
      row = __ldg(pair_to_sorted + pair);
      if (row < 0) continue;
    } else {
      const unsigned int eid = __ldg(top_ids + pair);
      if (eid >= static_cast<unsigned int>(E)) continue;
      row = pair;
    }
    const float w = __ldg(top_w + pair);
    const uint4 v = dn_u4[static_cast<size_t>(row) * h8 + c8];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      acc[2 * j]     = fmaf(w, f.x, acc[2 * j]);
      acc[2 * j + 1] = fmaf(w, f.y, acc[2 * j + 1]);
    }
  }

  if constexpr (SHARED_MODE != 0) {
    const uint4 sv = reinterpret_cast<const uint4*>(shared_out)[static_cast<size_t>(m) * h8 + c8];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    if constexpr (SHARED_MODE == 1) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(sp[j]);
        acc[2 * j]     += f.x;
        acc[2 * j + 1] += f.y;
      }
    } else {
      const float logit = (SHARED_MODE == 2)
          ? __bfloat162float(__ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits) + m))
          : __ldg(reinterpret_cast<const float*>(shared_logits) + m);
      const float sg_val = 1.0f / (1.0f + expf(-logit));
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(sp[j]);
        acc[2 * j]     = fmaf(f.x, sg_val, acc[2 * j]);
        acc[2 * j + 1] = fmaf(f.y, sg_val, acc[2 * j + 1]);
      }
    }
  }

  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    op[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
  }
  reinterpret_cast<uint4*>(out)[static_cast<size_t>(m) * h8 + c8] = out_v;
}
)cuda"
R"cuda(
// ============================================================================
// REGIME 3: M > 32 (Prefill — Blackwell sm_120a/sm_121a Native m16n8k64 FP4xFP4
//           + Pre-Blackwell BF16-TC fallback)
// ============================================================================

// 3A. 1-CTA LPT descending-cnt 2-bucket route sort (Hot BM=128 for cnt>32, Cold BM=32 for 1..32).
//     Grid: dim3(1, 1, 1), Block: dim3(512, 1, 1).
extern "C" __global__ __launch_bounds__(512, 1) void q4nv_route_sort_prefill(
    const unsigned int* __restrict__ top_ids,
    const float* __restrict__ top_w,
    int* __restrict__ sorted_tokens,
    float* __restrict__ sorted_weights,
    int* __restrict__ pair_to_sorted,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_begin,
    int* __restrict__ tile_end,
    int* __restrict__ num_tiles,
    int P,
    int top_k,
    int E) {
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ int s_cnt[512];
  __shared__ int s_cur[512];
  __shared__ unsigned int s_sort[512];

  if (tid < E) s_cnt[tid] = 0;
  __syncthreads();

  for (int p = tid; p < P; p += 512) {
    const int e = static_cast<int>(top_ids[p]);
    if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  // Parallel bitonic sort of hot experts (cnt > 32) in descending cnt order (LPT)
  // so multi-tile experts run first in lockstep with all tiles per expert contiguous.
  {
    const int c = (tid < E) ? s_cnt[tid] : 0;
    s_sort[tid] = (c > 32)
        ? ((static_cast<unsigned int>(c) << 10) | static_cast<unsigned int>(511 - tid))
        : 0u;
  }
  __syncthreads();

  for (int k = 2; k <= 512; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      const int ixj = tid ^ j;
      if (ixj > tid) {
        const unsigned int a = s_sort[tid];
        const unsigned int b = s_sort[ixj];
        const bool desc = ((tid & k) == 0);
        if (desc ? (a < b) : (a > b)) {
          s_sort[tid] = b;
          s_sort[ixj] = a;
        }
      }
      __syncthreads();
    }
  }

  if (tid == 0) {
    int pos = 0;
    int t_idx = 0;
    // Hot bucket (LPT descending cnt): cnt > 32 -> BM=128 tiles
    for (int i = 0; i < E; ++i) {
      const unsigned int key = s_sort[i];
      if (key == 0u) break;
      const int e = 511 - static_cast<int>(key & 0x3FFu);
      const int c = s_cnt[e];
      s_cur[e] = pos;
      const int end = pos + c;
      for (int b = pos; b < end; b += 128) {
        tile_expert[t_idx] = e;
        tile_begin[t_idx] = b;
        tile_end[t_idx] = (b + 128 < end) ? (b + 128) : end;
        ++t_idx;
      }
      pos = end;
    }
    num_tiles[1] = t_idx; // hot tile count
    // Cold bucket: 1 <= cnt <= 32 -> BM=32 tiles
    for (int e = 0; e < E; ++e) {
      const int c = s_cnt[e];
      if (c > 0 && c <= 32) {
        s_cur[e] = pos;
        tile_expert[t_idx] = e;
        tile_begin[t_idx] = pos;
        tile_end[t_idx] = pos + c;
        ++t_idx;
        pos += c;
      } else if (c == 0) {
        s_cur[e] = 0;
      }
    }
    num_tiles[0] = t_idx; // total tile count (hot + cold)
  }
  __syncthreads();

  for (int p = tid; p < P; p += 512) {
    const int e = static_cast<int>(top_ids[p]);
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      const int dst = atomicAdd(&s_cur[e], 1);
      sorted_tokens[dst] = p / top_k;
      if (sorted_weights) sorted_weights[dst] = __ldg(top_w + p);
      if (pair_to_sorted) pair_to_sorted[p] = dst;
    } else {
      if (pair_to_sorted) pair_to_sorted[p] = -1;
    }
  }
}

// 3B-fast. Single-pass 128-thread BF16 -> NVFP4 quantization for K <= 2048 (k_g16 <= 128).
// Each thread loads 16 BF16s (2 uint4s) ONCE into registers, computes warp+block
// row_amax across 4 warps, and quantizes directly from registers (no 2nd DRAM read!).
// Grid: dim3(N_rows, 1, 1), Block: dim3(128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 8) void q4nv_quant_bf16_to_nvfp4_1pass(
    const nv_bfloat16* __restrict__ src,
    unsigned int* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    float* __restrict__ dst_inv_g,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_g16 = K >> 4;
  const int k_u4 = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * k_u4;

  float f[16];
  float lam = 0.0f;
  const bool active = (tid < k_g16);
  if (active) {
    const uint4 v0 = x_row[tid * 2 + 0];
    const uint4 v1 = x_row[tid * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a = __bfloat1622float2(p0[j]);
      const float2 b = __bfloat1622float2(p1[j]);
      f[2 * j]         = a.x;
      f[2 * j + 1]     = a.y;
      f[8 + 2 * j]     = b.x;
      f[8 + 2 * j + 1] = b.y;
      lam = fmaxf(lam, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                             fmaxf(fabsf(b.x), fabsf(b.y))));
    }
  }

  float am = lam;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
  }
  __shared__ float s_am[4];
  if (lane == 0) s_am[warp] = am;
  __syncthreads();
  if (warp == 0) {
    float bm = (lane < 4) ? s_am[lane] : 0.0f;
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 2));
    bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, 1));
    if (lane == 0) s_am[0] = bm;
  }
  __syncthreads();

  const float row_amax = s_am[0];
  const bool valid = (row_amax > 0.0f) && isfinite(row_amax);
  const float row_g = valid ? (2688.0f / row_amax) : 0.0f;
  if (tid == 0) {
    dst_inv_g[row] = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
  }

  if (active) {
    const unsigned int sf8 = q4nv_f32_to_ue4m3_rn((lam * row_g) * (1.0f / 6.0f));
    const float sf = q4nv_ue4m3_to_f32(sf8);
    const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
    const unsigned short pk0 = q4nv_pack_f32x4_to_e2m1x4(
        (f[0] * row_g) * inv_sf, (f[1] * row_g) * inv_sf,
        (f[2] * row_g) * inv_sf, (f[3] * row_g) * inv_sf);
    const unsigned short pk1 = q4nv_pack_f32x4_to_e2m1x4(
        (f[4] * row_g) * inv_sf, (f[5] * row_g) * inv_sf,
        (f[6] * row_g) * inv_sf, (f[7] * row_g) * inv_sf);
    const unsigned short pk2 = q4nv_pack_f32x4_to_e2m1x4(
        (f[8] * row_g) * inv_sf, (f[9] * row_g) * inv_sf,
        (f[10] * row_g) * inv_sf, (f[11] * row_g) * inv_sf);
    const unsigned short pk3 = q4nv_pack_f32x4_to_e2m1x4(
        (f[12] * row_g) * inv_sf, (f[13] * row_g) * inv_sf,
        (f[14] * row_g) * inv_sf, (f[15] * row_g) * inv_sf);
    uint2* q_row = reinterpret_cast<uint2*>(dst_q) + static_cast<size_t>(row) * k_g16;
    unsigned char* s_row = dst_s + static_cast<size_t>(row) * k_g16;
    q_row[tid] = make_uint2(
        static_cast<unsigned int>(pk0) | (static_cast<unsigned int>(pk1) << 16),
        static_cast<unsigned int>(pk2) | (static_cast<unsigned int>(pk3) << 16));
    s_row[tid] = static_cast<unsigned char>(sf8);
  }
}

// 3B. Dynamic per-row BF16 [N_rows, K] -> NVFP4 (xq [N_rows, K/8] u32,
//     xs [N_rows, K/16] u8 UE4M3, x_inv_g [N_rows] f32).
//     row_g = 2688 / amax, inv_g = amax / 2688 (0 for zero row).
//     Grid: dim3(N_rows, 1, 1), Block: dim3(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void q4nv_quant_bf16_to_nvfp4(
    const nv_bfloat16* __restrict__ src,
    unsigned int* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    float* __restrict__ dst_inv_g,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_u4 = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * k_u4;

  // Pass 1: row amax
  float am = 0.0f;
  for (int u = tid; u < k_u4; u += 256) {
    const uint4 v = x_row[u];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
  }
  __shared__ float s_am[8];
  if (lane == 0) s_am[warp] = am;
  __syncthreads();
  if (warp == 0) {
    float bm = (lane < 8) ? s_am[lane] : 0.0f;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
    }
    if (lane == 0) s_am[0] = bm;
  }
  __syncthreads();

  const float row_amax = s_am[0];
  const bool valid = (row_amax > 0.0f) && isfinite(row_amax);
  const float row_g = valid ? (2688.0f / row_amax) : 0.0f;
  if (tid == 0) {
    dst_inv_g[row] = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
  }

  // Pass 2: 1 thread per 16 elements (1 UE4M3 scale byte + 2 u32 FP4 words)
  const int k_g16 = K >> 4;
  uint2* q_row = reinterpret_cast<uint2*>(dst_q) + static_cast<size_t>(row) * k_g16;
  unsigned char* s_row = dst_s + static_cast<size_t>(row) * k_g16;

  for (int g = tid; g < k_g16; g += 256) {
    const uint4 v0 = x_row[g * 2 + 0];
    const uint4 v1 = x_row[g * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
    float f[16];
    float lam = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 a = __bfloat1622float2(p0[j]);
      const float2 b = __bfloat1622float2(p1[j]);
      f[2 * j]         = a.x * row_g;
      f[2 * j + 1]     = a.y * row_g;
      f[8 + 2 * j]     = b.x * row_g;
      f[8 + 2 * j + 1] = b.y * row_g;
      lam = fmaxf(lam, fmaxf(fmaxf(fabsf(f[2 * j]), fabsf(f[2 * j + 1])),
                             fmaxf(fabsf(f[8 + 2 * j]), fabsf(f[8 + 2 * j + 1]))));
    }
    const unsigned int sf8 = q4nv_f32_to_ue4m3_rn(lam * (1.0f / 6.0f));
    const float sf = q4nv_ue4m3_to_f32(sf8);
    const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
    const unsigned short pk0 = q4nv_pack_f32x4_to_e2m1x4(
        f[0] * inv_sf, f[1] * inv_sf, f[2] * inv_sf, f[3] * inv_sf);
    const unsigned short pk1 = q4nv_pack_f32x4_to_e2m1x4(
        f[4] * inv_sf, f[5] * inv_sf, f[6] * inv_sf, f[7] * inv_sf);
    const unsigned short pk2 = q4nv_pack_f32x4_to_e2m1x4(
        f[8] * inv_sf, f[9] * inv_sf, f[10] * inv_sf, f[11] * inv_sf);
    const unsigned short pk3 = q4nv_pack_f32x4_to_e2m1x4(
        f[12] * inv_sf, f[13] * inv_sf, f[14] * inv_sf, f[15] * inv_sf);
    q_row[g] = make_uint2(
        static_cast<unsigned int>(pk0) | (static_cast<unsigned int>(pk1) << 16),
        static_cast<unsigned int>(pk2) | (static_cast<unsigned int>(pk3) << 16));
    s_row[g] = static_cast<unsigned char>(sf8);
  }
}

)cuda"
R"cuda(
// 3C. Blackwell Native sm_120a/sm_121a Persistent FP4xFP4 Gate+Up + SwiGLU +
//     Fused NVFP4 Mid Quantization (4-stage cp.async, ldmatrix_x4, m16n8k64).
//     Parametric in H (H % 128 == 0) and I (I % 64 == 0).
//     Hot:  BM=128, 8 warps (256 thr), 2 CTAs/SM.
//     Cold: BM=32,  4 warps (128 thr), 4 CTAs/SM.
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void q4nv_fp4_gate_up_swiglu(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    int g_outer_stride,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    int u_outer_stride,
    const unsigned int* __restrict__ xq,
    const unsigned char* __restrict__ xs,
    const float* __restrict__ x_inv_g,
    const int* __restrict__ sorted_tokens,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    unsigned int* __restrict__ mid_q,
    unsigned char* __restrict__ mid_s,
    int H,
    int I) {
#if Q4NV_HAS_SM120_FP4_MMA
  constexpr int PSTAGES = 4;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;

  const int n_blocks = I >> 6;  // I / 64
  const int k_steps = H >> 6;   // H / 64
  const int h_u4 = H >> 5;      // H / 32
  const int h_su32 = H >> 6;    // H / 64 (4 UE4M3 bytes = 1 u32)
  const int i_u4 = I >> 5;      // I / 32
  const int i_su32 = I >> 6;    // I / 64

  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int tile_cnt = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  const int total_units = tile_cnt * n_blocks;
  if (tile_cnt <= 0 || static_cast<int>(blockIdx.x) >= total_units) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp4GuStage {
    alignas(16) uint4 a[BM][2];
    alignas(16) uint4 b[128][2]; // 0..63 = gate, 64..127 = up
    alignas(16) unsigned int sa[BM];
    alignas(16) unsigned int sb[(BM == 128) ? 1 : 128];
  };
  struct Fp4GuEpi {
    alignas(16) uint2 codes[BM][4];
    alignas(16) unsigned char scales[BM][4];
  };
  __shared__ alignas(128) Fp4GuStage st[PSTAGES];
  [[maybe_unused]] __shared__ alignas(16) unsigned int sb_blk[(BM == 128) ? 2 : 1][(BM == 128) ? 128 : 1][4];
  __shared__ alignas(16) Fp4GuEpi epi;
  __shared__ float s_inv_g[2][BM];

  const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg);
  const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg);
  const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu);
  const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su);
  [[maybe_unused]] const uint4* sg_u4 = reinterpret_cast<const uint4*>(sg);
  [[maybe_unused]] const uint4* su_u4 = reinterpret_cast<const uint4*>(su);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(xs);
  [[maybe_unused]] const bool use_sb16 = (BM == 128) && ((k_steps & 3) == 0);
  [[maybe_unused]] const int h_su4 = h_su32 >> 2;

  const int arow = tid >> 1;
  const int ahalf = tid & 1;
  const int acs = ahalf ^ ((arow >> 2) & 1);
  const int br = tid >> 1;
  const int bc = tid & 1;
  const int bcs = bc ^ ((br >> 2) & 1);

  int u_nblock = 0, u_begin = 0, u_cnt = 0;
  float u_g_outer = 1.0f, u_u_outer = 1.0f;
  bool a_valid = false;
  const uint4* a_src = xq_u4;
  const unsigned int* sa_src = xs_u32;
  const uint4* b_src = wg_u4;
  [[maybe_unused]] const uint4* bu_src = wu_u4;
  const unsigned int* sb_src = sg_u32;
  [[maybe_unused]] const uint4* sb_u4_src = sg_u4;

  auto load_stage = [&](int s_idx, int step) {
    Fp4GuStage& p = st[s_idx];
    if constexpr (BM == 128) {
      q4nv_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
      if (!ahalf) q4nv_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      if (tid < 128) {
        if (use_sb16) {
          if ((step & 3) == 0) {
            ptx_cp_async16_ca(&sb_blk[(step >> 2) & 1][tid][0], sb_u4_src + (step >> 2));
          }
        } else {
          ptx_cp_async4_ca(&sb_blk[0][tid][s_idx], sb_src + step);
        }
      }
    } else {
      if (tid < 64) {
        q4nv_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
        if (!ahalf) q4nv_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      }
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      ptx_cp_async16_cg(&p.b[br + 64][bcs], bu_src + step * 2);
      ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    }
  };

  auto stage_unit = [&](int unit, int buf) {
    // Tile-major scheduling: 8x L2 multicast on xq+xs, eliminates mid_s partial-sector write amp.
    const int local_tile = unit / n_blocks;
    const int n_block = unit - local_tile * n_blocks;
    const int tile_idx = base_tile + local_tile;
    const int expert = __ldg(tile_expert + tile_idx);
    u_nblock = n_block;
    u_begin = __ldg(tile_begin + tile_idx);
    u_cnt = __ldg(tile_end + tile_idx) - u_begin;
    u_g_outer = q4nv_load_outer(g_outer, expert, g_outer_stride);
    u_u_outer = q4nv_load_outer(u_outer, expert, u_outer_stride);
    const int col0 = n_block * 64;

    if (BM == 128 || tid < 64) {
      a_valid = (arow < u_cnt);
      const int tok = a_valid ? __ldg(sorted_tokens + u_begin + arow) : 0;
      a_src = xq_u4 + static_cast<size_t>(tok) * h_u4 + ahalf;
      sa_src = xs_u32 + static_cast<size_t>(tok) * h_su32;
      if (!ahalf) s_inv_g[buf][arow] = a_valid ? __ldg(x_inv_g + tok) : 0.0f;
    }

    const size_t exp_col0 = static_cast<size_t>(expert) * I + col0;
    if constexpr (BM == 128) {
      const bool is_up = (br >= 64);
      const size_t r_idx = exp_col0 + (br & 63);
      b_src = (is_up ? wu_u4 : wg_u4) + r_idx * h_u4 + bc;
      if (tid < 128) {
        const bool s_up = (tid >= 64);
        const size_t sr_idx = exp_col0 + (tid & 63);
        sb_src = (s_up ? su_u32 : sg_u32) + sr_idx * h_su32;
        sb_u4_src = (s_up ? su_u4 : sg_u4) + sr_idx * h_su4;
      }
    } else {
      b_src = wg_u4 + (exp_col0 + br) * h_u4 + bc;
      bu_src = wu_u4 + (exp_col0 + br) * h_u4 + bc;
      const bool s_up = (tid >= 64);
      sb_src = (s_up ? su_u32 : sg_u32) + (exp_col0 + (tid & 63)) * h_su32;
    }

#pragma unroll
    for (int s = 0; s < PSTAGES - 1; ++s) {
      if (s < k_steps) {
        load_stage(s, s);
      }
      ptx_cp_commit();
    }
  };

  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_g = wn * 16 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_row_u = lb_row_g + 64;
  const int lb_cb = ((lane >> 3) & 1) ^ ((lb_row_g >> 2) & 1);
  const int c_sc = wn * 16 + g;

  stage_unit(static_cast<int>(blockIdx.x), 0);

  for (int unit = static_cast<int>(blockIdx.x), cur_buf = 0;
       unit < total_units;
       unit += static_cast<int>(gridDim.x), cur_buf ^= 1) {
    const int n_block = u_nblock;
    const int begin = u_begin;
    const int cnt = u_cnt;
    const float go = u_g_outer;
    const float uo = u_u_outer;

    float acc_g[M_ITERS][2][4];
    float acc_u[M_ITERS][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        acc_g[mi][j][0] = acc_g[mi][j][1] = acc_g[mi][j][2] = acc_g[mi][j][3] = 0.0f;
        acc_u[mi][j][0] = acc_u[mi][j][1] = acc_u[mi][j][2] = acc_u[mi][j][3] = 0.0f;
      }
    }

#pragma unroll 1
    for (int step = 0; step < k_steps; ++step) {
      ptx_cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (step + PSTAGES - 1 < k_steps) {
        load_stage((step + PSTAGES - 1) % PSTAGES, step + PSTAGES - 1);
      }
      ptx_cp_commit();

      const Fp4GuStage& p = st[step % PSTAGES];
      unsigned int bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3;
      ptx_ldmatrix_x4(bg0, bg1, bg2, bg3, &p.b[lb_row_g][lb_cb]);
      ptx_ldmatrix_x4(bu0, bu1, bu2, bu3, &p.b[lb_row_u][lb_cb]);
      unsigned int sbg0, sbg1, sbu0, sbu1;
      if constexpr (BM == 128) {
        const int sb_buf = use_sb16 ? ((step >> 2) & 1) : 0;
        const int sb_col = step & 3;
        sbg0 = sb_blk[sb_buf][c_sc][sb_col];
        sbg1 = sb_blk[sb_buf][c_sc + 8][sb_col];
        sbu0 = sb_blk[sb_buf][64 + c_sc][sb_col];
        sbu1 = sb_blk[sb_buf][64 + c_sc + 8][sb_col];
      } else {
        sbg0 = p.sb[c_sc];
        sbg1 = p.sb[c_sc + 8];
        sbu0 = p.sb[64 + c_sc];
        sbu1 = p.sb[64 + c_sc + 8];
      }

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
        const int ra = r0 + la_row_off;
        unsigned int a[4];
        ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_chk ^ ((ra >> 2) & 1)]);
        const unsigned int sa = p.sa[r0 + g + (t & 1) * 8];
        q4nv_mma_fp4(acc_g[mi][0], a, bg0, bg1, sa, sbg0);
        q4nv_mma_fp4(acc_g[mi][1], a, bg2, bg3, sa, sbg1);
        q4nv_mma_fp4(acc_u[mi][0], a, bu0, bu1, sa, sbu0);
        q4nv_mma_fp4(acc_u[mi][1], a, bu2, bu3, sa, sbu1);
      }
    }

    ptx_cp_wait<0>();
    __syncthreads();
    const int nxt_unit = unit + static_cast<int>(gridDim.x);
    if (nxt_unit < total_units) stage_unit(nxt_unit, cur_buf ^ 1);

    // Fused fast-SFU SwiGLU + NVFP4 mid quantization -> coalesced uint4/u32 stores!
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = r0 + g + h * 8;
        const float inv_g = (r_loc < cnt) ? s_inv_g[cur_buf][r_loc] : 0.0f;
        const float sc_g = go * inv_g;
        const float sc_u = uo * inv_g;
        const int d0 = h * 2;
        const int d1 = d0 + 1;
        const float v0 = q4nv_silu_fast_f32(acc_g[mi][0][d0] * sc_g) * (acc_u[mi][0][d0] * sc_u);
        const float v1 = q4nv_silu_fast_f32(acc_g[mi][0][d1] * sc_g) * (acc_u[mi][0][d1] * sc_u);
        const float v2 = q4nv_silu_fast_f32(acc_g[mi][1][d0] * sc_g) * (acc_u[mi][1][d0] * sc_u);
        const float v3 = q4nv_silu_fast_f32(acc_g[mi][1][d1] * sc_g) * (acc_u[mi][1][d1] * sc_u);
        float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        const unsigned int sf8 = q4nv_f32_to_ue4m3_rn(am * (1.0f / 6.0f));
        const float sf = q4nv_ue4m3_to_f32(sf8);
        const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
        const unsigned short pk = q4nv_pack_f32x4_to_e2m1x4(
            v0 * inv_sf, v1 * inv_sf, v2 * inv_sf, v3 * inv_sf);
        unsigned int lo = static_cast<unsigned int>(pk & 0xFFu) << (8 * t);
        unsigned int hi = static_cast<unsigned int>((pk >> 8) & 0xFFu) << (8 * t);
        lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
        lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
        hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
        hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
        if (t == 0 && r_loc < cnt) {
          epi.codes[r_loc][wn] = make_uint2(lo, hi);
          epi.scales[r_loc][wn] = static_cast<unsigned char>(sf8);
        }
      }
    }
    __syncthreads();
    if (BM == 128 || tid < 64) {
      const int r = tid >> 1;
      const int part = tid & 1;
      if (r < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid_q) + static_cast<size_t>(begin + r) * i_u4 + n_block * 2 + part,
            reinterpret_cast<const uint4*>(epi.codes[r])[part]);
        if (part == 0) {
          reinterpret_cast<unsigned int*>(mid_s)[static_cast<size_t>(begin + r) * i_su32 + n_block] =
              *reinterpret_cast<const unsigned int*>(epi.scales[r]);
        }
      }
    }
  }
#endif
}

)cuda"
R"cuda(
// 3D-0. Reverse-slab vectorized zeroing of accum_f32[H/128, M, 128] (compute kernel,
//       never cudaMemsetAsync). Iterates n_block from (H/128 - 1) down to 0 so
//       n_block = 0..7 stays L2-warm for q4nv_fp4_down!
//       Grid: dim3((M * 32 + 255) / 256, H / 128, 1), Block: dim3(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void q4nv_zero_accum_f32(
    float* __restrict__ accum_f32,
    int M,
    int H) {
  const int n_blocks = H >> 7;
  const int n_block = (n_blocks - 1) - static_cast<int>(blockIdx.y);
  const int slab_f4 = M << 5; // M * 32 float4s (= M * 128 floats)
  const int idx = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
  if (idx >= slab_f4) return;
  float4* dst = reinterpret_cast<float4*>(accum_f32) +
      static_cast<size_t>(n_block) * static_cast<size_t>(slab_f4);
  dst[idx] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
}

// 3D. Blackwell Native sm_120a/sm_121a Persistent N-Block-Major BN=128 FP4xFP4
//     Down Projection with fused weighted FP32 atomic scatter into slab-major
//     accum_f32[H/128, M, 128] + next-unit cp.async prefetch + sd preload!
//     Hot:  BM=128, 8 warps (256 thr), 2 CTAs/SM.
//     Cold: BM=32,  4 warps (128 thr), 4 CTAs/SM.
//     Grid: dim3(nv_persistent_grid, 1, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void q4nv_fp4_down(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    int d_outer_stride,
    const unsigned int* __restrict__ mid_q,
    const unsigned char* __restrict__ mid_s,
    const int* __restrict__ sorted_tokens,
    const float* __restrict__ sorted_weights,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    float* __restrict__ accum_f32,
    int M,
    int H,
    int I) {
#if Q4NV_HAS_SM120_FP4_MMA
  constexpr int PSTAGES = 4;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;

  const int n_blocks = H >> 7; // H / 128
  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int tile_cnt = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  const int total_units = tile_cnt * n_blocks;
  if (tile_cnt <= 0 || static_cast<int>(blockIdx.x) >= total_units) return;

  const int k_steps = I >> 6; // I / 64
  const int i_u4 = I >> 5;    // I / 32
  const int i_su32 = I >> 6;  // I / 64
  [[maybe_unused]] const int i_su4 = i_su32 >> 2;
  [[maybe_unused]] const bool preload_sd8 = (BM == 128) && (k_steps == 8);
  [[maybe_unused]] const bool use_sb16 = (BM == 128) && ((k_steps & 3) == 0);

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp4DnStage {
    alignas(16) uint4 a[BM][2];
    alignas(16) uint4 b[128][2];
    alignas(16) unsigned int sa[BM];
    alignas(16) unsigned int sb[(BM == 128) ? 1 : 128];
  };
  __shared__ alignas(128) Fp4DnStage st[PSTAGES];
  [[maybe_unused]] __shared__ alignas(16) unsigned int sb_blk[(BM == 128) ? 2 : 1][(BM == 128) ? 128 : 1][4];
  __shared__ int s_tok[2][BM];
  __shared__ float s_scale[2][BM];

  const uint4* w_u4 = reinterpret_cast<const uint4*>(wd);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(sd);
  [[maybe_unused]] const uint4* ws_u4 = reinterpret_cast<const uint4*>(sd);
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const unsigned int* ms_u32 = reinterpret_cast<const unsigned int*>(mid_s);

  const int arow = tid >> 1;
  const int ahalf = tid & 1;
  const int acs = ahalf ^ ((arow >> 2) & 1);
  const int br = tid >> 1;
  const int bc = tid & 1;
  const int bcs = bc ^ ((br >> 2) & 1);

  int u_nblock = 0, u_cnt = 0;
  bool a_valid = false;
  const uint4* a_src = mq_u4;
  const unsigned int* sa_src = ms_u32;
  const uint4* b_src = w_u4;
  [[maybe_unused]] const uint4* b1_src = w_u4;
  const unsigned int* sb_src = ws_u32;
  [[maybe_unused]] const uint4* sb_u4_src = ws_u4;

  auto load_stage = [&](int s_idx, int step) {
    Fp4DnStage& p = st[s_idx];
    if constexpr (BM == 128) {
      q4nv_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
      if (!ahalf) q4nv_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      if (!preload_sd8 && tid < 128) {
        if (use_sb16) {
          if ((step & 3) == 0) {
            ptx_cp_async16_ca(&sb_blk[(step >> 2) & 1][tid][0], sb_u4_src + (step >> 2));
          }
        } else {
          ptx_cp_async4_ca(&sb_blk[0][tid][s_idx], sb_src + step);
        }
      }
    } else {
      if (tid < 64) {
        q4nv_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
        if (!ahalf) q4nv_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      }
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      ptx_cp_async16_cg(&p.b[br + 64][bcs], b1_src + step * 2);
      ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    }
  };

  auto stage_unit = [&](int unit, int buf) {
    // N-block-major scheduling: each [M, 128] FP32 slab stays 100% L2-resident across all K atomicAdds!
    const int n_block = unit / tile_cnt;
    const int local_tile = unit - n_block * tile_cnt;
    const int tile_idx = base_tile + local_tile;
    const int expert = __ldg(tile_expert + tile_idx);
    const int begin = __ldg(tile_begin + tile_idx);
    const int cnt = __ldg(tile_end + tile_idx) - begin;
    u_nblock = n_block;
    u_cnt = cnt;

    const float d_o = q4nv_load_outer(d_outer, expert, d_outer_stride);
    if (BM == 128 || tid < 64) {
      a_valid = (arow < cnt);
      const size_t srow = a_valid ? static_cast<size_t>(begin + arow) : 0u;
      a_src = mq_u4 + srow * i_u4 + ahalf;
      sa_src = ms_u32 + srow * i_su32;
      if (!ahalf) {
        s_tok[buf][arow] = a_valid ? __ldg(sorted_tokens + srow) : 0;
        s_scale[buf][arow] = a_valid ? (d_o * __ldg(sorted_weights + srow)) : 0.0f;
      }
    }

    const int col0 = n_block * 128;
    const size_t exp_base = static_cast<size_t>(expert) * H + col0;
    b_src = w_u4 + (exp_base + br) * i_u4 + bc;
    if constexpr (BM == 32) {
      b1_src = w_u4 + (exp_base + br + 64) * i_u4 + bc;
      sb_src = ws_u32 + (exp_base + tid) * i_su32;
    } else {
      if (preload_sd8) {
        // Coalesced 512B/warp preload of all 4096 B of sd (I == 512 -> 32 B/row = 2 uint4/row).
        ptx_cp_async16_ca(&sb_blk[bc][br][0], ws_u4 + (exp_base + br) * 2 + bc);
      } else if (tid < 128) {
        sb_src = ws_u32 + (exp_base + tid) * i_su32;
        sb_u4_src = ws_u4 + (exp_base + tid) * i_su4;
      }
    }

#pragma unroll
    for (int s = 0; s < PSTAGES - 1; ++s) {
      if (s < k_steps) {
        load_stage(s, s);
      }
      ptx_cp_commit();
    }
  };

  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_chk = (lane >> 3) & 1;
  const int lb_cb0 = lb_chk ^ ((lb_row_base >> 2) & 1);
  const int c_sc0 = wn * 32 + g;

  stage_unit(static_cast<int>(blockIdx.x), 0);

  for (int unit = static_cast<int>(blockIdx.x), cur_buf = 0;
       unit < total_units;
       unit += static_cast<int>(gridDim.x), cur_buf ^= 1) {
    const int n_block = u_nblock;
    const int cnt = u_cnt;

    float acc[M_ITERS][4][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
      }
    }

#pragma unroll 1
    for (int step = 0; step < k_steps; ++step) {
      ptx_cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (step + PSTAGES - 1 < k_steps) {
        load_stage((step + PSTAGES - 1) % PSTAGES, step + PSTAGES - 1);
      }
      ptx_cp_commit();

      const Fp4DnStage& p = st[step % PSTAGES];
      unsigned int b0, b1, b2, b3, b4, b5, b6, b7;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[lb_row_base][lb_cb0]);
      ptx_ldmatrix_x4(b4, b5, b6, b7, &p.b[lb_row_base + 16][lb_cb0]);
      unsigned int sb0, sb1, sb2, sb3;
      if constexpr (BM == 128) {
        const int sb_buf = use_sb16 ? ((step >> 2) & 1) : 0;
        const int sb_col = step & 3;
        sb0 = sb_blk[sb_buf][c_sc0][sb_col];
        sb1 = sb_blk[sb_buf][c_sc0 + 8][sb_col];
        sb2 = sb_blk[sb_buf][c_sc0 + 16][sb_col];
        sb3 = sb_blk[sb_buf][c_sc0 + 24][sb_col];
      } else {
        sb0 = p.sb[c_sc0];
        sb1 = p.sb[c_sc0 + 8];
        sb2 = p.sb[c_sc0 + 16];
        sb3 = p.sb[c_sc0 + 24];
      }

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
        const int ra = r0 + la_row_off;
        unsigned int a[4];
        ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_chk ^ ((ra >> 2) & 1)]);
        const unsigned int sa = p.sa[r0 + g + (t & 1) * 8];
        q4nv_mma_fp4(acc[mi][0], a, b0, b1, sa, sb0);
        q4nv_mma_fp4(acc[mi][1], a, b2, b3, sa, sb1);
        q4nv_mma_fp4(acc[mi][2], a, b4, b5, sa, sb2);
        q4nv_mma_fp4(acc[mi][3], a, b6, b7, sa, sb3);
      }
    }

    ptx_cp_wait<0>();
    __syncthreads();
    const int nxt_unit = unit + static_cast<int>(gridDim.x);
    if (nxt_unit < total_units) stage_unit(nxt_unit, cur_buf ^ 1);

    // Fused weighted FP32 atomic scatter into slab-major accum_f32[n_block, tok, 128]
    // (overlaps next-unit cp.async loads!).
    float* slab_base = accum_f32 +
        static_cast<size_t>(n_block) * static_cast<size_t>(M) * 128u +
        static_cast<size_t>(wn * 32 + 2 * t);
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + g + h * 8;
        if (r < cnt) {
          const int tok = s_tok[cur_buf][r];
          const float sc = s_scale[cur_buf][r];
          float* row_ptr = slab_base + static_cast<size_t>(tok) * 128u;
          const int d0 = h * 2;
          const int d1 = d0 + 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            q4nv_red_add_v2_f32(
                row_ptr + j * 8,
                acc[mi][j][d0] * sc,
                acc[mi][j][d1] * sc);
          }
        }
      }
    }
  }
#endif
}

// 3D-2. Reverse-slab FP32 -> BF16 finalize + optional shared_out / sigmoid(shared_logits).
//       Iterates n_block in reverse (H/128 - 1 down to 0) hitting L2-warm slabs left by
//       q4nv_fp4_down, and writes BF16 out[tok, n_block * 128 + col] with streaming st.cs.
//       SHARED_MODE: 0=none, 1=unweighted shared_out, 2=BF16 shared_logits, 3=FP32 shared_logits.
//       Grid: dim3((M + 15) / 16, H / 128, 1), Block: dim3(256, 1, 1).
template <int SHARED_MODE>
__global__ __launch_bounds__(256, 4) void q4nv_finalize_shared(
    const float* __restrict__ accum_f32,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int M,
    int H) {
  const int tid = static_cast<int>(threadIdx.x);
  const int tok = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
  if (tok >= M) return;

  const int c8 = tid & 15; // 0..15 -> 8 columns each within 128-col slab
  const int n_blocks = H >> 7;
  const int n_block = (n_blocks - 1) - static_cast<int>(blockIdx.y);

  const float4* acc_f4 = reinterpret_cast<const float4*>(accum_f32) +
      (static_cast<size_t>(n_block) * static_cast<size_t>(M) + static_cast<size_t>(tok)) * 32u +
      static_cast<size_t>(c8) * 2u;
  float4 a0 = acc_f4[0];
  float4 a1 = acc_f4[1];

  const int h8 = H >> 3;
  const size_t out_idx = static_cast<size_t>(tok) * h8 + static_cast<size_t>(n_block) * 16u + c8;

  if constexpr (SHARED_MODE != 0) {
    const uint4 sv = ptx_ld_cs_u4(reinterpret_cast<const uint4*>(shared_out) + out_idx);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sv);
    const float2 s0 = __bfloat1622float2(sp[0]);
    const float2 s1 = __bfloat1622float2(sp[1]);
    const float2 s2 = __bfloat1622float2(sp[2]);
    const float2 s3 = __bfloat1622float2(sp[3]);
    if constexpr (SHARED_MODE == 1) {
      a0.x += s0.x; a0.y += s0.y;
      a0.z += s1.x; a0.w += s1.y;
      a1.x += s2.x; a1.y += s2.y;
      a1.z += s3.x; a1.w += s3.y;
    } else {
      const float logit = (SHARED_MODE == 2)
          ? __bfloat162float(__ldg(reinterpret_cast<const nv_bfloat16*>(shared_logits) + tok))
          : __ldg(reinterpret_cast<const float*>(shared_logits) + tok);
      const float sg_val = 1.0f / (1.0f + expf(-logit));
      a0.x = fmaf(s0.x, sg_val, a0.x); a0.y = fmaf(s0.y, sg_val, a0.y);
      a0.z = fmaf(s1.x, sg_val, a0.z); a0.w = fmaf(s1.y, sg_val, a0.w);
      a1.x = fmaf(s2.x, sg_val, a1.x); a1.y = fmaf(s2.y, sg_val, a1.y);
      a1.z = fmaf(s3.x, sg_val, a1.z); a1.w = fmaf(s3.y, sg_val, a1.w);
    }
  }

  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
  op[0] = __floats2bfloat162_rn(a0.x, a0.y);
  op[1] = __floats2bfloat162_rn(a0.z, a0.w);
  op[2] = __floats2bfloat162_rn(a1.x, a1.y);
  op[3] = __floats2bfloat162_rn(a1.z, a1.w);
  ptx_st_cs_u4(reinterpret_cast<uint4*>(out) + out_idx, out_v);
}

)cuda"
R"cuda(
// 3E. Pre-Blackwell (SM80/SM89/SM90) Exact BF16-TC Prefill Fallback
//     Reuses the exact same tile_expert/tile_begin/tile_end schedule in sorted order!
extern "C" __global__ __launch_bounds__(128, 4) void q4nv_prefill_bf16_gate_up_mma(
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_tokens,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    int g_outer_stride,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    int u_outer_stride,
    nv_bfloat16* __restrict__ mid_sorted,
    int H,
    int I) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles)) return;

  const int row0 = static_cast<int>(blockIdx.x) * 16;
  if (row0 >= I) return;

  const int expert = __ldg(tile_expert + tile_idx);
  const int beg = __ldg(tile_begin + tile_idx);
  const int cnt = __ldg(tile_end + tile_idx) - beg;
  if (cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int h_u32 = H >> 3;
  const int h_g16 = H >> 4;
  const int h_bf2 = H >> 1;
  const size_t exp_base = static_cast<size_t>(expert) * I + row0;

  const unsigned int* wg_base = wg + exp_base * h_u32;
  const unsigned int* wu_base = wu + exp_base * h_u32;
  const unsigned char* sg_base = sg + exp_base * h_g16;
  const unsigned char* su_base = su + exp_base * h_g16;
  const unsigned int* x_u32 = reinterpret_cast<const unsigned int*>(x);

  const float go = q4nv_load_outer(g_outer, expert, g_outer_stride);
  const float uo = q4nv_load_outer(u_outer, expert, u_outer_stride);

  __shared__ unsigned int s_wg[4][16][2];
  __shared__ unsigned int s_wu[4][16][2];
  __shared__ unsigned char s_sg[4][16];
  __shared__ unsigned char s_su[4][16];
  __shared__ int s_tok[16];
  __shared__ float s_red_g[4][16][16];
  __shared__ float s_red_u[4][16][16];

  const int ld_r = lane >> 1;
  const int ld_c = lane & 1;

  for (int c_off = 0; c_off < cnt; c_off += 16) {
    const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
    if (tid < cur_cnt) {
      s_tok[tid] = __ldg(sorted_tokens + beg + c_off + tid);
    }
    __syncthreads();

    const bool has_hi = (cur_cnt > 8);
    const bool valid_b0 = (g < cur_cnt);
    const bool valid_b1 = (g + 8 < cur_cnt);
    const unsigned int* x0_row = x_u32 + static_cast<size_t>(valid_b0 ? s_tok[g] : 0) * h_bf2;
    const unsigned int* x1_row = x_u32 + static_cast<size_t>(valid_b1 ? s_tok[g + 8] : 0) * h_bf2;

    float tg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tg1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tu0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tu1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int grp = warp; grp < h_g16; grp += 4) {
      s_wg[warp][ld_r][ld_c] = __ldcs(wg_base + static_cast<size_t>(ld_r) * h_u32 + grp * 2 + ld_c);
      s_wu[warp][ld_r][ld_c] = __ldcs(wu_base + static_cast<size_t>(ld_r) * h_u32 + grp * 2 + ld_c);
      if (lane < 16) {
        s_sg[warp][lane] = __ldg(sg_base + static_cast<size_t>(lane) * h_g16 + grp);
      } else {
        s_su[warp][lane - 16] = __ldg(su_base + static_cast<size_t>(lane - 16) * h_g16 + grp);
      }
      __syncwarp();

      const unsigned int b0_0 = valid_b0 ? __ldg(x0_row + grp * 8 + t) : 0u;
      const unsigned int b1_0 = valid_b0 ? __ldg(x0_row + grp * 8 + 4 + t) : 0u;
      unsigned int b0_1 = 0u, b1_1 = 0u;
      if (has_hi && valid_b1) {
        b0_1 = __ldg(x1_row + grp * 8 + t);
        b1_1 = __ldg(x1_row + grp * 8 + 4 + t);
      }

      {
        const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((s_wg[warp][g][0] >> (t * 8)) & 0xFFu);
        const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((s_wg[warp][g + 8][0] >> (t * 8)) & 0xFFu);
        const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((s_wg[warp][g][1] >> (t * 8)) & 0xFFu);
        const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((s_wg[warp][g + 8][1] >> (t * 8)) & 0xFFu);
        const float sc0 = q4nv_ue4m3_to_f32(s_sg[warp][g]);
        const float sc1 = q4nv_ue4m3_to_f32(s_sg[warp][g + 8]);
        float d0[4];
        ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
        tg0[0] = fmaf(sc0, d0[0], tg0[0]);
        tg0[1] = fmaf(sc0, d0[1], tg0[1]);
        tg0[2] = fmaf(sc1, d0[2], tg0[2]);
        tg0[3] = fmaf(sc1, d0[3], tg0[3]);
        if (has_hi) {
          float d1[4];
          ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
          tg1[0] = fmaf(sc0, d1[0], tg1[0]);
          tg1[1] = fmaf(sc0, d1[1], tg1[1]);
          tg1[2] = fmaf(sc1, d1[2], tg1[2]);
          tg1[3] = fmaf(sc1, d1[3], tg1[3]);
        }
      }
      {
        const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((s_wu[warp][g][0] >> (t * 8)) & 0xFFu);
        const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((s_wu[warp][g + 8][0] >> (t * 8)) & 0xFFu);
        const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((s_wu[warp][g][1] >> (t * 8)) & 0xFFu);
        const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((s_wu[warp][g + 8][1] >> (t * 8)) & 0xFFu);
        const float sc0 = q4nv_ue4m3_to_f32(s_su[warp][g]);
        const float sc1 = q4nv_ue4m3_to_f32(s_su[warp][g + 8]);
        float d0[4];
        ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
        tu0[0] = fmaf(sc0, d0[0], tu0[0]);
        tu0[1] = fmaf(sc0, d0[1], tu0[1]);
        tu0[2] = fmaf(sc1, d0[2], tu0[2]);
        tu0[3] = fmaf(sc1, d0[3], tu0[3]);
        if (has_hi) {
          float d1[4];
          ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
          tu1[0] = fmaf(sc0, d1[0], tu1[0]);
          tu1[1] = fmaf(sc0, d1[1], tu1[1]);
          tu1[2] = fmaf(sc1, d1[2], tu1[2]);
          tu1[3] = fmaf(sc1, d1[3], tu1[3]);
        }
      }
      __syncwarp();
    }

    s_red_g[warp][2 * t][g] = tg0[0];
    s_red_g[warp][2 * t + 1][g] = tg0[1];
    s_red_g[warp][2 * t][g + 8] = tg0[2];
    s_red_g[warp][2 * t + 1][g + 8] = tg0[3];
    s_red_u[warp][2 * t][g] = tu0[0];
    s_red_u[warp][2 * t + 1][g] = tu0[1];
    s_red_u[warp][2 * t][g + 8] = tu0[2];
    s_red_u[warp][2 * t + 1][g + 8] = tu0[3];
    if (has_hi) {
      s_red_g[warp][8 + 2 * t][g] = tg1[0];
      s_red_g[warp][8 + 2 * t + 1][g] = tg1[1];
      s_red_g[warp][8 + 2 * t][g + 8] = tg1[2];
      s_red_g[warp][8 + 2 * t + 1][g + 8] = tg1[3];
      s_red_u[warp][8 + 2 * t][g] = tu1[0];
      s_red_u[warp][8 + 2 * t + 1][g] = tu1[1];
      s_red_u[warp][8 + 2 * t][g + 8] = tu1[2];
      s_red_u[warp][8 + 2 * t + 1][g + 8] = tu1[3];
    }
    __syncthreads();

    for (int idx = tid; idx < cur_cnt * 16; idx += 128) {
      const int lm = idx >> 4;
      const int lr = idx & 15;
      const float sg_sum =
          (s_red_g[0][lm][lr] + s_red_g[1][lm][lr]) +
          (s_red_g[2][lm][lr] + s_red_g[3][lm][lr]);
      const float su_sum =
          (s_red_u[0][lm][lr] + s_red_u[1][lm][lr]) +
          (s_red_u[2][lm][lr] + s_red_u[3][lm][lr]);
      const float val = q4nv_silu_f32(sg_sum * go) * (su_sum * uo);
      mid_sorted[static_cast<size_t>(beg + c_off + lm) * I + row0 + lr] =
          __float2bfloat16_rn(val);
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 4) void q4nv_prefill_bf16_down_mma(
    const nv_bfloat16* __restrict__ mid_sorted,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    int d_outer_stride,
    nv_bfloat16* __restrict__ down_out,
    int H,
    int I) {
  const int tile_idx = static_cast<int>(blockIdx.y);
  if (tile_idx >= __ldg(num_tiles)) return;

  const int row0 = static_cast<int>(blockIdx.x) * 16;
  if (row0 >= H) return;

  const int expert = __ldg(tile_expert + tile_idx);
  const int beg = __ldg(tile_begin + tile_idx);
  const int cnt = __ldg(tile_end + tile_idx) - beg;
  if (cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int i_u32 = I >> 3;
  const int i_g16 = I >> 4;
  const int i_bf2 = I >> 1;
  const size_t exp_base = static_cast<size_t>(expert) * H + row0;

  const unsigned int* wd_base = wd + exp_base * i_u32;
  const unsigned char* sd_base = sd + exp_base * i_g16;
  const unsigned int* mid_u32 = reinterpret_cast<const unsigned int*>(mid_sorted);
  const float d_o = q4nv_load_outer(d_outer, expert, d_outer_stride);

  __shared__ unsigned int s_wd[4][16][2];
  __shared__ unsigned char s_sd[4][16];
  __shared__ float s_red[4][16][16];

  const int ld_r = lane >> 1;
  const int ld_c = lane & 1;

  for (int c_off = 0; c_off < cnt; c_off += 16) {
    const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
    const bool has_hi = (cur_cnt > 8);
    const bool valid_b0 = (g < cur_cnt);
    const bool valid_b1 = (g + 8 < cur_cnt);
    const unsigned int* m0_row =
        mid_u32 + static_cast<size_t>(beg + c_off + (valid_b0 ? g : 0)) * i_bf2;
    const unsigned int* m1_row =
        mid_u32 + static_cast<size_t>(beg + c_off + (valid_b1 ? (g + 8) : 0)) * i_bf2;

    float td0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float td1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int grp = warp; grp < i_g16; grp += 4) {
      s_wd[warp][ld_r][ld_c] = __ldcs(wd_base + static_cast<size_t>(ld_r) * i_u32 + grp * 2 + ld_c);
      if (lane < 16) {
        s_sd[warp][lane] = __ldg(sd_base + static_cast<size_t>(lane) * i_g16 + grp);
      }
      __syncwarp();

      const unsigned int b0_0 = valid_b0 ? __ldg(m0_row + grp * 8 + t) : 0u;
      const unsigned int b1_0 = valid_b0 ? __ldg(m0_row + grp * 8 + 4 + t) : 0u;
      const unsigned int a0 = q4nv_fast_e2m1x2_to_bf16x2((s_wd[warp][g][0] >> (t * 8)) & 0xFFu);
      const unsigned int a1 = q4nv_fast_e2m1x2_to_bf16x2((s_wd[warp][g + 8][0] >> (t * 8)) & 0xFFu);
      const unsigned int a2 = q4nv_fast_e2m1x2_to_bf16x2((s_wd[warp][g][1] >> (t * 8)) & 0xFFu);
      const unsigned int a3 = q4nv_fast_e2m1x2_to_bf16x2((s_wd[warp][g + 8][1] >> (t * 8)) & 0xFFu);
      const float sc0 = q4nv_ue4m3_to_f32(s_sd[warp][g]);
      const float sc1 = q4nv_ue4m3_to_f32(s_sd[warp][g + 8]);

      float d0[4];
      ptx_mma_m16n8k16_bf16_z(d0[0], d0[1], d0[2], d0[3], a0, a1, a2, a3, b0_0, b1_0);
      td0[0] = fmaf(sc0, d0[0], td0[0]);
      td0[1] = fmaf(sc0, d0[1], td0[1]);
      td0[2] = fmaf(sc1, d0[2], td0[2]);
      td0[3] = fmaf(sc1, d0[3], td0[3]);

      if (has_hi) {
        const unsigned int b0_1 = valid_b1 ? __ldg(m1_row + grp * 8 + t) : 0u;
        const unsigned int b1_1 = valid_b1 ? __ldg(m1_row + grp * 8 + 4 + t) : 0u;
        float d1[4];
        ptx_mma_m16n8k16_bf16_z(d1[0], d1[1], d1[2], d1[3], a0, a1, a2, a3, b0_1, b1_1);
        td1[0] = fmaf(sc0, d1[0], td1[0]);
        td1[1] = fmaf(sc0, d1[1], td1[1]);
        td1[2] = fmaf(sc1, d1[2], td1[2]);
        td1[3] = fmaf(sc1, d1[3], td1[3]);
      }
      __syncwarp();
    }

    s_red[warp][2 * t][g] = td0[0];
    s_red[warp][2 * t + 1][g] = td0[1];
    s_red[warp][2 * t][g + 8] = td0[2];
    s_red[warp][2 * t + 1][g + 8] = td0[3];
    if (has_hi) {
      s_red[warp][8 + 2 * t][g] = td1[0];
      s_red[warp][8 + 2 * t + 1][g] = td1[1];
      s_red[warp][8 + 2 * t][g + 8] = td1[2];
      s_red[warp][8 + 2 * t + 1][g + 8] = td1[3];
    }
    __syncthreads();

    for (int idx = tid; idx < cur_cnt * 16; idx += 128) {
      const int lm = idx >> 4;
      const int lr = idx & 15;
      const float sum =
          (s_red[0][lm][lr] + s_red[1][lm][lr]) +
          (s_red[2][lm][lr] + s_red[3][lm][lr]);
      down_out[static_cast<size_t>(beg + c_off + lm) * H + row0 + lr] =
          __float2bfloat16_rn(sum * d_o);
    }
    __syncthreads();
  }
}
)cuda"
