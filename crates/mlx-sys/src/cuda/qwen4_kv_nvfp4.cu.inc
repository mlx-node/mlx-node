R"cuda(
#ifndef QWEN4_KV_NVFP4_CU_INC
#define QWEN4_KV_NVFP4_CU_INC

#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// Shared NVFP4 (E2M1 + UE4M3 group-16) & FP8 E4M3 KV/Index PTX Device Helpers
// Supports:
//   - Blackwell PTX 9.2 (sm_120a/sm_121a, CUDA >= 13.2):
//       cvt.rn.bf16x2.e2m1x2, cvt.rn.bf16x2.e4m3x2, cvt.rn.satfinite.e2m1x2.f32
//   - Blackwell PTX 8.7 (sm_100+, CUDA >= 12.8):
//       cvt.rn.satfinite.e2m1x2.f32, cvt.rn.f16x2.e2m1x2
//   - Ada / Hopper (sm_89+, CUDA >= 12.1):
//       cvt.rn.satfinite.e4m3x2.f32, cvt.rn.f16x2.e4m3x2
//   - Ampere (sm_80) and older: exact IEEE software fallbacks
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define Q4KV_HAS_HW_FP4_BF16_CVT 1
#else
#define Q4KV_HAS_HW_FP4_BF16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define Q4KV_HAS_HW_FP4_ENCODE 1
#else
#define Q4KV_HAS_HW_FP4_ENCODE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define Q4KV_HAS_HW_FP8_CVT 1
#else
#define Q4KV_HAS_HW_FP8_CVT 0
#endif

// Convert non-negative float -> UE4M3 scale byte in 0x00..=0x7E (NEVER 0x7F NaN).
// Non-finite or <= 0 inputs map to 0x00; >= 448.0f clamps to 0x7E (448.0).
__device__ __forceinline__ unsigned char kv_f32_to_ue4m3_rn(float val) {
  if (!isfinite(val) || !(val > 0.0f)) {
    return 0u;
  }
  if (val >= 448.0f) {
    return 0x7Eu;
  }
#if Q4KV_HAS_HW_FP8_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(packed) : "f"(val));
  const unsigned int b = static_cast<unsigned int>(packed & 0x7Fu);
  return static_cast<unsigned char>((b > 0x7Eu) ? 0x7Eu : b);
#else
  const unsigned int u = __float_as_uint(val);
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
    return static_cast<unsigned char>((res > 0x7Eu) ? 0x7Eu : res);
  }
  int k = __float2int_rn(val * 512.0f);
  if (k < 0) k = 0;
  if (k > 8) k = 8;
  return static_cast<unsigned char>(k);
#endif
}

// Software signed FP8 E4M3x2 -> float2 (unscaled by 256x via half2 trick).
__device__ __forceinline__ float2 kv_e4m3x2_to_f2_sw(unsigned short packed) {
  const unsigned int b0 = packed & 0xFFu;
  const unsigned int b1 = (packed >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 = (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 = (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  return make_float2(f.x * 256.0f, f.y * 256.0f);
}

// Signed FP8 E4M3x2 (low byte -> .x, high byte -> .y) -> float2.
__device__ __forceinline__ float2 kv_e4m3x2_to_f2(unsigned short packed) {
#if Q4KV_HAS_HW_FP4_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(packed));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q4KV_HAS_HW_FP8_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(packed));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return kv_e4m3x2_to_f2_sw(packed);
#endif
}

// Signed FP8 E4M3x2 (low byte -> .x, high byte -> .y) -> __nv_bfloat162.
__device__ __forceinline__ __nv_bfloat162 kv_e4m3x2_to_bf16x2(unsigned short packed) {
#if Q4KV_HAS_HW_FP4_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(packed));
  return *reinterpret_cast<const __nv_bfloat162*>(&bf2);
#elif Q4KV_HAS_HW_FP8_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(packed));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  return __floats2bfloat162_rn(f.x, f.y);
#else
  const float2 f = kv_e4m3x2_to_f2_sw(packed);
  return __floats2bfloat162_rn(f.x, f.y);
#endif
}

// UE4M3 scale byte -> float.
__device__ __forceinline__ float kv_ue4m3_to_f32(unsigned char sf_u8) {
  const unsigned short s = static_cast<unsigned short>(sf_u8 & 0x7Fu);
  return kv_e4m3x2_to_f2(s).x;
}

// UE4M3 scale byte -> broadcast __nv_bfloat162 (both lanes equal to sf).
__device__ __forceinline__ __nv_bfloat162 kv_ue4m3_to_bf16x2(unsigned char sf_u8) {
  const unsigned short b = static_cast<unsigned short>(sf_u8 & 0x7Fu);
  const unsigned short pair = static_cast<unsigned short>(b | (b << 8));
  return kv_e4m3x2_to_bf16x2(pair);
}

// Pack two floats -> signed FP8 E4M3x2 (low byte = x0, high byte = x1).
// NaNs map to 0.0f and finite clamping to [-448.0f, 448.0f] ensures 0x7F/0xFF
// are NEVER emitted.
__device__ __forceinline__ unsigned short kv_pack_f32x2_to_e4m3x2_rn(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if Q4KV_HAS_HW_FP8_CVT
  // PTX operand order: first src (%2 = a1) -> high byte, second src (%1 = a0) -> low byte.
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = kv_f32_to_ue4m3_rn(fabsf(a0));
  const unsigned int m1 = kv_f32_to_ue4m3_rn(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

// Software float -> 4-bit E2M1 nibble (round-to-nearest-even, ties to even).
__device__ __forceinline__ unsigned int kv_f32_to_e2m1_sw(float x) {
  if (isnan(x)) {
    return 0u;
  }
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

// Pack two floats -> 1 byte E2M1x2 (low nibble = x0, high nibble = x1).
__device__ __forceinline__ unsigned char kv_pack_f32x2_to_e2m1x2_rn(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : x0;
  const float a1 = isnan(x1) ? 0.0f : x1;
#if Q4KV_HAS_HW_FP4_ENCODE
  // PTX operand order: first src (%2 = a1) -> high nibble, second src (%1 = a0) -> low nibble.
  unsigned short out16;
  asm("{ .reg .b8 q0; cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1; mov.b16 %0, {q0, q0}; }"
      : "=h"(out16) : "f"(a0), "f"(a1));
  return static_cast<unsigned char>(out16 & 0xFFu);
#else
  return static_cast<unsigned char>(
      kv_f32_to_e2m1_sw(a0) | (kv_f32_to_e2m1_sw(a1) << 4));
#endif
}

// Software 4-bit E2M1 nibble -> exact BF16 bit pattern.
__device__ __forceinline__ unsigned int kv_e2m1_to_bf16_sw(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

// Unscaled E2M1x2 byte -> float2 (low nibble -> .x, high nibble -> .y).
__device__ __forceinline__ float2 kv_e2m1x2_to_f2(unsigned char packed) {
#if Q4KV_HAS_HW_FP4_BF16_CVT
  unsigned int bf2;
  const unsigned short tmp = static_cast<unsigned short>(packed);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(bf2) : "h"(tmp));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q4KV_HAS_HW_FP4_ENCODE
  unsigned int h2;
  const unsigned short tmp = static_cast<unsigned short>(packed);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.f16x2.e2m1x2 %0, b0; }"
      : "=r"(h2) : "h"(tmp));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const unsigned int bf2 =
      kv_e2m1_to_bf16_sw(packed & 0xFu) |
      (kv_e2m1_to_bf16_sw((packed >> 4) & 0xFu) << 16);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#endif
}

// Scaled E2M1x2 byte -> __nv_bfloat162 (2-instruction 0-ULP exact on Blackwell).
__device__ __forceinline__ __nv_bfloat162 kv_e2m1x2_to_bf16x2_scaled(
    unsigned char packed, __nv_bfloat162 sf2) {
#if Q4KV_HAS_HW_FP4_BF16_CVT
  unsigned int bf2_raw;
  const unsigned short tmp = static_cast<unsigned short>(packed);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(bf2_raw) : "h"(tmp));
  return __hmul2(*reinterpret_cast<const __nv_bfloat162*>(&bf2_raw), sf2);
#else
  const float2 v = kv_e2m1x2_to_f2(packed);
  const float2 s = __bfloat1622float2(sf2);
  return __floats2bfloat162_rn(v.x * s.x, v.y * s.y);
#endif
}

// Quantize 16 floats with a single candidate UE4M3 scale byte and return MSE.
__device__ __forceinline__ float kv_eval_nvfp4_candidate(
    const float x[16], unsigned char sf_u8, uint2& out_packed) {
  const float sf = kv_ue4m3_to_f32(sf_u8);
  const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
  unsigned int w0 = 0u;
  unsigned int w1 = 0u;
  float mse = 0.0f;
#pragma unroll
  for (int p = 0; p < 8; ++p) {
    const float v0 = x[2 * p];
    const float v1 = x[2 * p + 1];
    const unsigned char b = kv_pack_f32x2_to_e2m1x2_rn(v0 * inv_sf, v1 * inv_sf);
    const float2 dq = kv_e2m1x2_to_f2(b);
    const float e0 = v0 - dq.x * sf;
    const float e1 = v1 - dq.y * sf;
    mse = fmaf(e0, e0, fmaf(e1, e1, mse));
    if (p < 4) {
      w0 |= static_cast<unsigned int>(b) << (p * 8);
    } else {
      w1 |= static_cast<unsigned int>(b) << ((p - 4) * 8);
    }
  }
  out_packed = make_uint2(w0, w1);
  return mse;
}

// Quantize one 16-element group x[0..15] to NVFP4 (uint2 packed E2M1x16 + uint8
// UE4M3 scale in 0x00..=0x7E) using 4over6 candidate search (s6 = amax/6 vs
// s4 = amax/4, selecting whichever minimizes squared reconstruction error).
__device__ __forceinline__ void kv_quantize_group16_nvfp4(
    const float raw_x[16], uint2& out_packed, unsigned char& out_sf) {
  float x[16];
  float amax = 0.0f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    float v = raw_x[j];
    if (isnan(v)) {
      v = 0.0f;
    } else if (!isfinite(v)) {
      v = (v > 0.0f) ? 2688.0f : -2688.0f;
    }
    x[j] = v;
    amax = fmaxf(amax, fabsf(v));
  }
  if (!(amax > 0.0f)) {
    out_packed = make_uint2(0u, 0u);
    out_sf = 0u;
    return;
  }
  unsigned char sf6 = kv_f32_to_ue4m3_rn(amax * (1.0f / 6.0f));
  if (sf6 == 0u) sf6 = 1u;
  unsigned char sf4 = kv_f32_to_ue4m3_rn(amax * 0.25f);
  if (sf4 == 0u) sf4 = 1u;

  uint2 pk6;
  const float mse6 = kv_eval_nvfp4_candidate(x, sf6, pk6);
  if (sf4 != sf6) {
    uint2 pk4;
    const float mse4 = kv_eval_nvfp4_candidate(x, sf4, pk4);
    if (mse4 < mse6) {
      out_packed = pk4;
      out_sf = sf4;
      return;
    }
  }
  out_packed = pk6;
  out_sf = sf6;
}

// Unpack 16 NVFP4 values (uint2 = 8 bytes) + UE4M3 scale -> 16 BF16 values
// packed as two uint4 vectors (8 BF16 each).
__device__ __forceinline__ void kv_dequant_group16_nvfp4_to_bf16_u4x2(
    uint2 packed, unsigned char sf_u8, uint4& out_lo, uint4& out_hi) {
  const __nv_bfloat162 sf2 = kv_ue4m3_to_bf16x2(sf_u8);
  const __nv_bfloat162 d0 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>(packed.x & 0xFFu), sf2);
  const __nv_bfloat162 d1 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>((packed.x >> 8) & 0xFFu), sf2);
  const __nv_bfloat162 d2 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>((packed.x >> 16) & 0xFFu), sf2);
  const __nv_bfloat162 d3 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>(packed.x >> 24), sf2);
  const __nv_bfloat162 d4 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>(packed.y & 0xFFu), sf2);
  const __nv_bfloat162 d5 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>((packed.y >> 8) & 0xFFu), sf2);
  const __nv_bfloat162 d6 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>((packed.y >> 16) & 0xFFu), sf2);
  const __nv_bfloat162 d7 = kv_e2m1x2_to_bf16x2_scaled(static_cast<unsigned char>(packed.y >> 24), sf2);
  out_lo = make_uint4(
      *reinterpret_cast<const unsigned int*>(&d0),
      *reinterpret_cast<const unsigned int*>(&d1),
      *reinterpret_cast<const unsigned int*>(&d2),
      *reinterpret_cast<const unsigned int*>(&d3));
  out_hi = make_uint4(
      *reinterpret_cast<const unsigned int*>(&d4),
      *reinterpret_cast<const unsigned int*>(&d5),
      *reinterpret_cast<const unsigned int*>(&d6),
      *reinterpret_cast<const unsigned int*>(&d7));
}

#endif // QWEN4_KV_NVFP4_CU_INC
)cuda"
