R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Shared Hy4 CUDA FP4 / FP8 / Q8 / SwiGLU / BF16 helpers.
// Dual-target PTX gating:
//   - Windows RTX Spark CUDA 13.4+ (sm_121a): PTX 9.2 cvt.rn.bf16x2.{e2m1x2,e4m3x2}
//   - Linux DGX Spark CUDA 13.0   (sm_121a): PTX 8.1 cvt.rn.f16x2.e4m3x2 + SMEM E2M1 LUT
//   - sm_80 fallback: pure bitwise software decode

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define HY4_HAS_HW_FP4_CVT 1
#else
#define HY4_HAS_HW_FP4_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define HY4_HAS_HW_FP8_F16_CVT 1
#else
#define HY4_HAS_HW_FP8_F16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define HY4_HAS_HW_FP4_ENCODE 1
#else
#define HY4_HAS_HW_FP4_ENCODE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define HY4_HAS_SM120_FP4_MMA 1
#else
#define HY4_HAS_SM120_FP4_MMA 0
#endif

__device__ __forceinline__ unsigned int hy4_pack_bf16x2(float f0, float f1) {
  __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float hy4_decode_fp8_e4m3(unsigned int bits) {
  const unsigned int v = bits & 127u;
  const unsigned int sign_bit = (bits & 128u) << 8;
  const unsigned int u = (v << 7) | (((v + 1u) >> 7) << 14) | sign_bit;
  return __half2float(__ushort_as_half(static_cast<unsigned short>(u))) * 256.0f;
}

__device__ __forceinline__ float2 hy4_decode_fp8_e4m3x2_unscaled(unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 = (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 = (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 hy4_fast_e4m3x2_to_f2(unsigned short pair16) {
#if HY4_HAS_HW_FP4_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif HY4_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = hy4_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ float hy4_fast_e4m3_to_f(unsigned int byte8) {
  return hy4_fast_e4m3x2_to_f2(static_cast<unsigned short>(byte8 & 0xFFu)).x;
}

// Exact 0-ULP 4-bit E2M1 nibble -> BF16 bits (scale 1.0).
__device__ __forceinline__ unsigned int hy4_e2m1_to_bf16(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int hy4_e2m1x2_to_bf16x2(unsigned int byte8) {
  return hy4_e2m1_to_bf16(byte8 & 0xFu) | (hy4_e2m1_to_bf16((byte8 >> 4) & 0xFu) << 16);
}

__device__ __forceinline__ unsigned int hy4_fast_e2m1x2_to_bf16x2(unsigned int byte8) {
#if HY4_HAS_HW_FP4_CVT
  unsigned int out;
  unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#else
  return hy4_e2m1x2_to_bf16x2(byte8);
#endif
}

__device__ __forceinline__ unsigned int hy4_lut_e2m1x2_to_bf16x2(
    unsigned int byte8, const unsigned int* __restrict__ lut) {
#if HY4_HAS_HW_FP4_CVT
  (void)lut;
  return hy4_fast_e2m1x2_to_bf16x2(byte8);
#else
  return lut[byte8 & 0xFFu];
#endif
}

__device__ __forceinline__ float2 hy4_e2m1x2_to_f2(unsigned int byte8) {
  unsigned int bf2 = hy4_fast_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
}

// Asymmetric clamped SwiGLU for Hy4 routed experts:
//   L > 0: silu(min(g, L)) * clamp(u, -L, +L)
//   L <= 0: silu(g) * u
__device__ __forceinline__ float hy4_clamped_swiglu(float g, float u, float limit) {
  if (limit > 0.0f) {
    if (g > limit) g = limit;
    if (u > limit) u = limit;
    if (u < -limit) u = -limit;
  }
  float sig = 1.0f / (1.0f + expf(-g));
  return (g * sig) * u;
}

__device__ __forceinline__ uint2 hy4_ld_cs_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
  return v;
}

__device__ __forceinline__ float hy4_warp_sum(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float hy4_warp_max(float v) {
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ void hy4_cp_async16_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 16 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ void hy4_cp_async4_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 4 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

// Exact round-to-nearest-even non-negative FP32 -> unsigned FP8 E4M3FN byte (0x00..0x7E).
__device__ __forceinline__ unsigned int hy4_f32_to_ue4m3_rn(float x) {
  if (!(x > 0.0f)) {
    return 0u;
  }
  if (x >= 448.0f) {
    return 0x7Eu;
  }
#if HY4_HAS_HW_FP8_F16_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(packed) : "f"(x));
  unsigned int b = static_cast<unsigned int>(packed & 0x7Fu);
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
      if (m3 == 8u) {
        m3 = 0u;
        ++e8;
      }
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

// Exact round-to-nearest-even FP32 -> 4-bit E2M1 nibble (software fallback).
__device__ __forceinline__ unsigned int hy4_f32_to_e2m1_sw(float x) {
  const unsigned int sign = (__float_as_uint(x) >> 28) & 8u;
  const float a = fabsf(x);
  unsigned int code;
  if (a <= 0.25f) {
    code = 0u;
  } else if (a < 0.75f) {
    code = 1u;
  } else if (a <= 1.25f) {
    code = 2u;
  } else if (a < 1.75f) {
    code = 3u;
  } else if (a <= 2.5f) {
    code = 4u;
  } else if (a < 3.5f) {
    code = 5u;
  } else if (a <= 5.0f) {
    code = 6u;
  } else {
    code = 7u;
  }
  return sign | code;
}

__device__ __forceinline__ unsigned short hy4_pack_f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3) {
#if HY4_HAS_HW_FP4_ENCODE
  unsigned short out;
  asm("{ .reg .b8 q0, q1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
      "  mov.b16 %0, {q0, q1}; }\n"
      : "=h"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
#else
  const unsigned int c0 = hy4_f32_to_e2m1_sw(v0);
  const unsigned int c1 = hy4_f32_to_e2m1_sw(v1);
  const unsigned int c2 = hy4_f32_to_e2m1_sw(v2);
  const unsigned int c3 = hy4_f32_to_e2m1_sw(v3);
  return static_cast<unsigned short>(c0 | (c1 << 4) | (c2 << 8) | (c3 << 12));
#endif
}

#if HY4_HAS_SM120_FP4_MMA
__device__ __forceinline__ void hy4_mma_fp4(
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
