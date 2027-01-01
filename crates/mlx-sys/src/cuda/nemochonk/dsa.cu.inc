R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// NemoChonk CUDA DeepSeek Sparse Attention (DSA) Suite
//   1. nc_dsa_fp8_roundtrip_128_cuda
//  1b. nc_dsa_fp8_quantize_128_cuda
//   2. nc_dsa_kv_index_store_cuda<KV_FMT, IDX_FMT>
//  2b. nc_dsa_kv_index_store_decoupled_cuda<KV_FMT, IDX_FMT>
//   3. nc_dsa_indexer_score_simd_cuda<W_F32, HAS_OVERLAY, IDX_FP8>
//   4. nc_dsa_indexer_score_decode_sharedk_cuda<W_F32, HAS_OVERLAY, IDX_FP8>
//   5. nc_dsa_indexer_score_tc_cuda<W_F32, HAS_OVERLAY, H_IDX>
//  5b. nc_dsa_indexer_score_tc_fp8_cuda<W_F32, HAS_OVERLAY, H_IDX>
//   6. nc_dsa_indexer_select_radix11_cuda (+ _res / _bonus)
//  6b. nc_dsa_score_mean_cuda
//   7. nc_dsa_indexer_select_radix11_part_cuda (+ _res / _bonus)
//   8. nc_dsa_indexer_select_radix11_merge_cuda (+ _res)
//   9. nc_dsa_paged_mqa_splitk_cuda<KV_FMT, USE_SPARSE>
//  10. nc_dsa_flat_overlay_mqa_splitk_cuda<USE_SPARSE>
//  11. nc_dsa_mqa_reduce_cuda
//  12. nc_dsa_paged_mqa_prefill_sparse_tc_cuda<KV_FMT, USE_SPARSE>
//  13. nc_dsa_paged_mqa_prefill_dense_tc_cuda<KV_FMT>
// ============================================================================

#ifndef INFINITY
#define INFINITY __int_as_float(0x7F800000)
#endif

constexpr int kNcDsaHeadDim = 256;
[[maybe_unused]] constexpr int kNcDsaIdxDim = 128;

__device__ __forceinline__ float nc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
  }
  return v;
}

__device__ __forceinline__ float nc_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
  }
  return v;
}

__device__ __forceinline__ float nc_hw16_sum(float v, unsigned int mask) {
  v += __shfl_xor_sync(mask, v, 8, 16);
  v += __shfl_xor_sync(mask, v, 4, 16);
  v += __shfl_xor_sync(mask, v, 2, 16);
  v += __shfl_xor_sync(mask, v, 1, 16);
  return v;
}

__device__ __forceinline__ float nc_hw16_max(float v, unsigned int mask) {
  v = fmaxf(v, __shfl_xor_sync(mask, v, 8, 16));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 4, 16));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 2, 16));
  v = fmaxf(v, __shfl_xor_sync(mask, v, 1, 16));
  return v;
}

__device__ __forceinline__ unsigned int nc_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ int nc_swiz256(int row, int c8) {
  return row * 256 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int nc_swiz128(int row, int c8) {
  return row * 128 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ int nc_swiz128b(int row, int c16) {
  return row * 128 + ((c16 ^ (row & 7)) << 4);
}

__device__ __forceinline__ int nc_swiz32(int row, int c8) {
  return row * 32 + ((c8 ^ (row & 3)) << 3);
}

// Exact UE8M0 decode to packed BF16x2 (handles e == 0 as exact 2^-127 = 0x0040,
// NEVER +0.0, so mul.rn.bf16x2 is 0-ULP exact across all e in [0, 254]).
__device__ __forceinline__ unsigned int nc_decode_ue8m0_bf16x2(unsigned int e) {
  e &= 0xFFu;
  const unsigned int bf = (e == 0u) ? 0x0040u : ((e == 255u) ? 0x7FC0u : (e << 7u));
  return bf | (bf << 16u);
}

__device__ __forceinline__ float nc_decode_ue8m0_f32(unsigned int e) {
  e &= 0xFFu;
  const unsigned int bits =
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23u));
  return __uint_as_float(bits);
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
  return nc_pack_bf16x2(fa.x * fb.x, fa.y * fb.y);
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define NC_DSA_HAS_HW_BF16_E4M3_CVT 1
#else
#define NC_DSA_HAS_HW_BF16_E4M3_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define NC_DSA_HAS_HW_FP8_CVT 1
#else
#define NC_DSA_HAS_HW_FP8_CVT 0
#endif

// Bit-exact match to MLX `fp8.h::fp8_e4m3` & Metal `nc_fp8_e4m3_encode`
// (round-to-nearest-even, saturating +-448, preserves -0.0 and signed NaN).
__device__ __forceinline__ unsigned char nc_fp8_e4m3_encode(float f) {
#if NC_DSA_HAS_HW_FP8_CVT
  if (isnan(f)) {
    return static_cast<unsigned char>(
        0x7Fu | ((__float_as_uint(f) & 0x80000000u) >> 24u));
  }
  unsigned short p16;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(p16) : "f"(f));
  return static_cast<unsigned char>(p16 & 0xFFu);
#else
  const unsigned int fp8_max = 543u << 21u;
  const unsigned int denorm_mask = 141u << 23u;
  unsigned int f_bits = __float_as_uint(f);
  const unsigned int sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  unsigned char bits;
  if (f_bits >= fp8_max) {
    bits = (f_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = __float_as_uint(__fadd_rn(__uint_as_float(f_bits), __uint_as_float(denorm_mask)));
    bits = static_cast<unsigned char>(f_bits - denorm_mask);
  } else {
    const unsigned char mant_odd = static_cast<unsigned char>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<unsigned int>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<unsigned char>(f_bits >> 20u);
  }
  bits |= static_cast<unsigned char>(sign >> 24u);
  return bits;
#endif
}

__device__ __forceinline__ float nc_fp8_e4m3_decode(unsigned char bits) {
#if NC_DSA_HAS_HW_BF16_E4M3_CVT
  const unsigned short p16 = static_cast<unsigned short>(bits);
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(p16));
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&bf2));
#elif NC_DSA_HAS_HW_FP8_CVT
  const unsigned short p16 = static_cast<unsigned short>(bits);
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(p16));
  return __half2float(*reinterpret_cast<const __half*>(&h2));
#else
  const unsigned short v = static_cast<unsigned short>(bits & 127u);
  const unsigned short sign_bit = static_cast<unsigned short>((bits >> 7u) & 1u) << 15u;
  const unsigned short u =
      static_cast<unsigned short>((v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit);
  return __half2float(__ushort_as_half(u)) * 256.0f;
#endif
}

// Paired finite E4M3FN encode -> uint16 (low byte = a, high byte = b).
__device__ __forceinline__ unsigned short nc_fp8_e4m3x2_encode_finite(
    float a, float b) {
#if NC_DSA_HAS_HW_FP8_CVT
  unsigned short p16;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(p16) : "f"(a), "f"(b));
  return p16;
#else
  return static_cast<unsigned short>(nc_fp8_e4m3_encode(a)) |
         (static_cast<unsigned short>(nc_fp8_e4m3_encode(b)) << 8u);
#endif
}

// Paired E4M3FN decode -> float2 (x = low byte, y = high byte).
__device__ __forceinline__ float2 nc_e4m3x2_to_f2(unsigned short p16) {
#if NC_DSA_HAS_HW_BF16_E4M3_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(p16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif NC_DSA_HAS_HW_FP8_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(p16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  return make_float2(
      nc_fp8_e4m3_decode(static_cast<unsigned char>(p16 & 0xFFu)),
      nc_fp8_e4m3_decode(static_cast<unsigned char>(p16 >> 8u)));
#endif
}

// Paired E4M3FN decode * packed UE8M0 BF16x2 scale -> packed BF16x2 (0-ULP exact).
__device__ __forceinline__ unsigned int nc_e4m3x2_to_bf16x2_scaled(
    unsigned short p16, unsigned int sc_bf2) {
#if NC_DSA_HAS_HW_BF16_E4M3_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(p16));
  return nc_mul_bf16x2_u32(bf2, sc_bf2);
#else
  const float2 f = nc_e4m3x2_to_f2(p16);
  const float sc = __uint_as_float(sc_bf2 << 16u);
  return nc_pack_bf16x2(f.x * sc, f.y * sc);
#endif
}

// Paired bit-exact E4M3FN encode+decode for finite values clamped to [-448, 448].
// Every finite E4M3FN value (incl. subnormals, -0.0, +-448) has <= 3 mantissa
// bits and exponent in [-9, +8], so BF16/FP16 hardware decode is 100% lossless.
__device__ __forceinline__ float2 nc_fp8_e4m3x2_roundtrip_finite(float a, float b) {
  return nc_e4m3x2_to_f2(nc_fp8_e4m3x2_encode_finite(a, b));
}

// Exact upward-pow2 UE8M0 ceiling for positive finite `r` (in [2^-127, 2^127]).
__device__ __forceinline__ float nc_ue8m0_ceil(float r) {
  if (!(r > 0.0f)) {
    return 0.0f;
  }
  const float min_scale = __uint_as_float(0x00400000u); // 2^-127 (e8m0 = 0)
  const float min_norm = __uint_as_float(0x00800000u);  // 2^-126 (e8m0 = 1)
  const float max_scale = __uint_as_float(0x7F000000u); // 2^127  (e8m0 = 254)
  if (r <= min_scale) {
    return min_scale;
  }
  if (r <= min_norm) {
    return min_norm;
  }
  if (r >= max_scale) {
    return max_scale;
  }
  const unsigned int bits = __float_as_uint(r);
  const unsigned int exp_bits = ((bits & 0x007FFFFFu) != 0u)
      ? ((bits & 0x7F800000u) + 0x00800000u)
      : (bits & 0x7F800000u);
  return __uint_as_float(exp_bits);
}

// Per-128-element exact E4M3FN + upward-pow2 UE8M0 quantizer across 1 warp
// (32 lanes x 4 floats = 128 elements). Guards NaN -> 0.0f before clamping so
// E4M3 NaN (0x7F/0xFF) is never emitted.
__device__ __forceinline__ void nc_fp8_quant_128_warp(
    float v0, float v1, float v2, float v3,
    unsigned int& out_u32,
    unsigned char& out_e) {
  const float a0 = isnan(v0) ? 0.0f : v0;
  const float a1 = isnan(v1) ? 0.0f : v1;
  const float a2 = isnan(v2) ? 0.0f : v2;
  const float a3 = isnan(v3) ? 0.0f : v3;
  const float lane_max =
      fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3)));
  const float amax = nc_warp_max(lane_max);
  if (!(amax > 0.0f)) {
    out_e = 0u;
    out_u32 = 0u;
    return;
  }
  const float scale = nc_ue8m0_ceil(__fdiv_rn(amax, 448.0f));
  out_e = static_cast<unsigned char>(__float_as_uint(scale) >> 23u);
  const float inv_scale = __fdiv_rn(1.0f, scale);
  const float c0 = fminf(fmaxf(a0 * inv_scale, -448.0f), 448.0f);
  const float c1 = fminf(fmaxf(a1 * inv_scale, -448.0f), 448.0f);
  const float c2 = fminf(fmaxf(a2 * inv_scale, -448.0f), 448.0f);
  const float c3 = fminf(fmaxf(a3 * inv_scale, -448.0f), 448.0f);
  const unsigned short p01 = nc_fp8_e4m3x2_encode_finite(c0, c1);
  const unsigned short p23 = nc_fp8_e4m3x2_encode_finite(c2, c3);
  out_u32 = static_cast<unsigned int>(p01) | (static_cast<unsigned int>(p23) << 16u);
}

// Per-128-element exact E4M3FN + upward-pow2 UE8M0 quantizer across 1 half-warp
// (16 lanes x 8 floats = 128 elements) for parallel K/V half-vector quantization.
__device__ __forceinline__ void nc_fp8_quant_128_hw16(
    float2 f0, float2 f1, float2 f2, float2 f3,
    unsigned int hw_mask,
    uint2& out_u2,
    unsigned char& out_e) {
  const float a0 = isnan(f0.x) ? 0.0f : f0.x;
  const float a1 = isnan(f0.y) ? 0.0f : f0.y;
  const float a2 = isnan(f1.x) ? 0.0f : f1.x;
  const float a3 = isnan(f1.y) ? 0.0f : f1.y;
  const float a4 = isnan(f2.x) ? 0.0f : f2.x;
  const float a5 = isnan(f2.y) ? 0.0f : f2.y;
  const float a6 = isnan(f3.x) ? 0.0f : f3.x;
  const float a7 = isnan(f3.y) ? 0.0f : f3.y;
  const float lane_max = fmaxf(
      fmaxf(fmaxf(fabsf(a0), fabsf(a1)), fmaxf(fabsf(a2), fabsf(a3))),
      fmaxf(fmaxf(fabsf(a4), fabsf(a5)), fmaxf(fabsf(a6), fabsf(a7))));
  const float amax = nc_hw16_max(lane_max, hw_mask);
  if (!(amax > 0.0f)) {
    out_e = 0u;
    out_u2 = make_uint2(0u, 0u);
    return;
  }
  const float scale = nc_ue8m0_ceil(__fdiv_rn(amax, 448.0f));
  out_e = static_cast<unsigned char>(__float_as_uint(scale) >> 23u);
  const float inv_scale = __fdiv_rn(1.0f, scale);
  auto enc2 = [&](float x, float y) -> unsigned short {
    const float cx = fminf(fmaxf(x * inv_scale, -448.0f), 448.0f);
    const float cy = fminf(fmaxf(y * inv_scale, -448.0f), 448.0f);
    return nc_fp8_e4m3x2_encode_finite(cx, cy);
  };
  const unsigned short p01 = enc2(a0, a1);
  const unsigned short p23 = enc2(a2, a3);
  const unsigned short p45 = enc2(a4, a5);
  const unsigned short p67 = enc2(a6, a7);
  out_u2.x = static_cast<unsigned int>(p01) | (static_cast<unsigned int>(p23) << 16u);
  out_u2.y = static_cast<unsigned int>(p45) | (static_cast<unsigned int>(p67) << 16u);
}
)cuda"
R"cuda(

// Per-128-element exact E4M3FN + upward-pow2 UE8M0 round-trip across 1 warp
// (32 lanes x 4 floats = 128 elements).
__device__ __forceinline__ float4 nc_fp8_roundtrip_128_warp(float4 v) {
  const float lane_max =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  const float amax = nc_warp_max(lane_max);
  if (!(amax > 0.0f)) {
    return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  }
  const float scale = nc_ue8m0_ceil(__fdiv_rn(amax, 448.0f));
  const float inv_scale = __fdiv_rn(1.0f, scale);
  const float c0 = fminf(fmaxf(v.x * inv_scale, -448.0f), 448.0f);
  const float c1 = fminf(fmaxf(v.y * inv_scale, -448.0f), 448.0f);
  const float c2 = fminf(fmaxf(v.z * inv_scale, -448.0f), 448.0f);
  const float c3 = fminf(fmaxf(v.w * inv_scale, -448.0f), 448.0f);
  const float2 d01 = nc_fp8_e4m3x2_roundtrip_finite(c0, c1);
  const float2 d23 = nc_fp8_e4m3x2_roundtrip_finite(c2, c3);
  return make_float4(d01.x * scale, d01.y * scale, d23.x * scale, d23.y * scale);
}

// Per-128-element exact E4M3FN + upward-pow2 UE8M0 round-trip across 1
// half-warp (16 lanes x 8 floats = 128 elements), bit-identical to
// `nc_dsa_fp8_roundtrip_128_cuda` (including BF16 packing).
__device__ __forceinline__ void nc_fp8_roundtrip_128_hw16(
    float2& q0, float2& q1, float2& q2, float2& q3, unsigned int hw_mask) {
  const float lane_max = fmaxf(
      fmaxf(fmaxf(fabsf(q0.x), fabsf(q0.y)), fmaxf(fabsf(q1.x), fabsf(q1.y))),
      fmaxf(fmaxf(fabsf(q2.x), fabsf(q2.y)), fmaxf(fabsf(q3.x), fabsf(q3.y))));
  const float amax = nc_hw16_max(lane_max, hw_mask);
  if (!(amax > 0.0f)) {
    q0 = make_float2(0.0f, 0.0f);
    q1 = make_float2(0.0f, 0.0f);
    q2 = make_float2(0.0f, 0.0f);
    q3 = make_float2(0.0f, 0.0f);
    return;
  }
  const float scale = nc_ue8m0_ceil(__fdiv_rn(amax, 448.0f));
  const float inv_scale = __fdiv_rn(1.0f, scale);
  auto rt2 = [&](float2 p) -> float2 {
    const float c0 = fminf(fmaxf(p.x * inv_scale, -448.0f), 448.0f);
    const float c1 = fminf(fmaxf(p.y * inv_scale, -448.0f), 448.0f);
    const float2 d = nc_fp8_e4m3x2_roundtrip_finite(c0, c1);
    const unsigned int packed = nc_pack_bf16x2(d.x * scale, d.y * scale);
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&packed));
  };
  q0 = rt2(q0);
  q1 = rt2(q1);
  q2 = rt2(q2);
  q3 = rt2(q3);
}

constexpr unsigned int kNcDsaSharedQMaxRows = 32u;

// Cooperatively FP8-roundtrip `total_rows` rows of `q_idx` (starting at
// `q_row_base0`) into shared memory `sQ` using the exact warp primitive
// `nc_fp8_roundtrip_128_warp` + `nc_pack_bf16x2` (bit-identical to
// `nc_dsa_fp8_roundtrip_128_cuda`). All 256 threads in the CTA must enter.
__device__ __forceinline__ void nc_dsa_stage_q_fp8_smem(
    const nv_bfloat16* __restrict__ q_idx,
    nv_bfloat16* __restrict__ sQ,
    size_t q_row_base0,
    unsigned int total_rows,
    unsigned int tid) {
  const unsigned int warp = tid >> 5;
  const unsigned int lane = tid & 31u;
  for (unsigned int row = warp; row < total_rows; row += 8u) {
    const size_t src_off =
        (q_row_base0 + static_cast<size_t>(row)) * 128u +
        static_cast<size_t>(lane) * 4u;
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_idx + src_off));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    const float4 rt = nc_fp8_roundtrip_128_warp(make_float4(f0.x, f0.y, f1.x, f1.y));
    uint2 out_u2;
    out_u2.x = nc_pack_bf16x2(rt.x, rt.y);
    out_u2.y = nc_pack_bf16x2(rt.z, rt.w);
    *reinterpret_cast<uint2*>(
        sQ + static_cast<size_t>(row) * 128u + static_cast<size_t>(lane) * 4u) = out_u2;
  }
  __syncthreads();
}

template <bool W_F32>
__device__ __forceinline__ float nc_dsa_read_weight(
    const void* __restrict__ weights, size_t idx) {
  if constexpr (W_F32) {
    return __ldg(reinterpret_cast<const float*>(weights) + idx);
  } else {
    return __bfloat162float(__ldg(reinterpret_cast<const nv_bfloat16*>(weights) + idx));
  }
}

__device__ __forceinline__ int nc_dsa_pow2_shift(unsigned int block_size) {
  return (block_size > 0u && (block_size & (block_size - 1u)) == 0u)
      ? (__ffs(static_cast<int>(block_size)) - 1)
      : -1;
}

__device__ __forceinline__ long long nc_dsa_idx_key_row_off(
    unsigned int s,
    int seq_id,
    const int* __restrict__ block_tables,
    unsigned int block_size,
    int b_shift,
    unsigned int b_mask,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs) {
  if (seq_id < 0 || static_cast<unsigned int>(seq_id) >= num_seqs) {
    return -1LL;
  }
  const unsigned int page_idx = (b_shift >= 0) ? (s >> b_shift) : (s / block_size);
  if (page_idx >= max_blocks) {
    return -1LL;
  }
  const int phys_page = __ldg(
      block_tables + static_cast<size_t>(static_cast<unsigned int>(seq_id)) *
                         static_cast<size_t>(max_blocks) +
      static_cast<size_t>(page_idx));
  if (phys_page < 0 || static_cast<unsigned int>(phys_page) >= num_pages) {
    return -1LL;
  }
  const unsigned int off =
      (b_shift >= 0) ? (s & b_mask) : (s - page_idx * block_size);
  const long long slot = (b_shift >= 0)
      ? ((static_cast<long long>(static_cast<unsigned int>(phys_page)) << b_shift) |
         static_cast<long long>(off))
      : (static_cast<long long>(static_cast<unsigned int>(phys_page)) *
             static_cast<long long>(block_size) +
         static_cast<long long>(off));
  return slot * 128LL;
}

template <bool HAS_OVERLAY>
__device__ __forceinline__ const nv_bfloat16* nc_dsa_idx_key_ptr(
    unsigned int s,
    int seq_id,
    const nv_bfloat16* __restrict__ index_cache,
    const nv_bfloat16* __restrict__ overlay_index_keys,
    const int* __restrict__ block_tables,
    unsigned int block_size,
    int b_shift,
    unsigned int b_mask,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len) {
  if constexpr (HAS_OVERLAY) {
    if (seq_id < 0 || static_cast<unsigned int>(seq_id) >= num_seqs) {
      return nullptr;
    }
    if (s < base_len) {
      return index_cache + static_cast<size_t>(s) * 128u;
    }
    const unsigned int ov_idx = s - base_len;
    if (ov_idx < overlay_len) {
      return overlay_index_keys + static_cast<size_t>(ov_idx) * 128u;
    }
    return nullptr;
  } else {
    const long long off = nc_dsa_idx_key_row_off(
        s, seq_id, block_tables, block_size, b_shift, b_mask,
        num_pages, max_blocks, num_seqs);
    return (off >= 0LL) ? (index_cache + off) : nullptr;
  }
}

__device__ __forceinline__ long long nc_dsa_resolve_kv_slot(
    int key_pos,
    int seq_id,
    const int* __restrict__ block_tables,
    unsigned int block_size,
    int b_shift,
    unsigned int b_mask,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs) {
  if (key_pos < 0 || seq_id < 0 || static_cast<unsigned int>(seq_id) >= num_seqs) {
    return -1LL;
  }
  const unsigned int kp = static_cast<unsigned int>(key_pos);
  const unsigned int page_idx = (b_shift >= 0) ? (kp >> b_shift) : (kp / block_size);
  if (page_idx >= max_blocks) {
    return -1LL;
  }
  const int phys_page = __ldg(
      block_tables + static_cast<size_t>(static_cast<unsigned int>(seq_id)) *
                         static_cast<size_t>(max_blocks) +
      static_cast<size_t>(page_idx));
  if (phys_page < 0 || static_cast<unsigned int>(phys_page) >= num_pages) {
    return -1LL;
  }
  const unsigned int page_off =
      (b_shift >= 0) ? (kp & b_mask) : (kp - page_idx * block_size);
  return (b_shift >= 0)
      ? ((static_cast<long long>(static_cast<unsigned int>(phys_page)) << b_shift) |
         static_cast<long long>(page_off))
      : (static_cast<long long>(static_cast<unsigned int>(phys_page)) *
             static_cast<long long>(block_size) +
         static_cast<long long>(page_off));
}

template <bool HAS_OVERLAY, bool IDX_FP8>
__device__ __forceinline__ const void* nc_dsa_idx_key_and_scale(
    unsigned int s,
    int seq_id,
    const void* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const void* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    unsigned int block_size,
    int b_shift,
    unsigned int b_mask,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    unsigned char& out_scale) {
  out_scale = 0u;
  if constexpr (HAS_OVERLAY) {
    if (seq_id < 0 || static_cast<unsigned int>(seq_id) >= num_seqs) {
      return nullptr;
    }
    if (s < base_len) {
      if constexpr (IDX_FP8) {
        out_scale = __ldg(index_scales + s);
        return reinterpret_cast<const unsigned char*>(index_cache) +
               static_cast<size_t>(s) * 128u;
      } else {
        return reinterpret_cast<const nv_bfloat16*>(index_cache) +
               static_cast<size_t>(s) * 128u;
      }
    }
    const unsigned int ov_idx = s - base_len;
    if (ov_idx < overlay_len) {
      if constexpr (IDX_FP8) {
        out_scale = __ldg(overlay_index_scales + ov_idx);
        return reinterpret_cast<const unsigned char*>(overlay_index_keys) +
               static_cast<size_t>(ov_idx) * 128u;
      } else {
        return reinterpret_cast<const nv_bfloat16*>(overlay_index_keys) +
               static_cast<size_t>(ov_idx) * 128u;
      }
    }
    return nullptr;
  } else {
    const long long slot = nc_dsa_resolve_kv_slot(
        static_cast<int>(s), seq_id, block_tables, block_size, b_shift, b_mask,
        num_pages, max_blocks, num_seqs);
    if (slot < 0LL) {
      return nullptr;
    }
    if constexpr (IDX_FP8) {
      out_scale = __ldg(index_scales + slot);
      return reinterpret_cast<const unsigned char*>(index_cache) + slot * 128LL;
    } else {
      return reinterpret_cast<const nv_bfloat16*>(index_cache) + slot * 128LL;
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// Kernel 1: 1-Shot Per-128 E4M3FN + UE8M0 Round-Trip
// Grid: (ceil(total_rows / 4), 1, 1), Block: (128, 1, 1) (4 warps = 4 rows/CTA)
// ============================================================================
__global__ __launch_bounds__(128, 4) void nc_dsa_fp8_roundtrip_128_cuda(
    const nv_bfloat16* __restrict__ q_in,
    nv_bfloat16* __restrict__ q_out,
    unsigned int total_rows) {
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int lane = threadIdx.x & 31;
  const unsigned int row = blockIdx.x * 4u + warp;
  if (row >= total_rows) {
    return;
  }
  const size_t off = static_cast<size_t>(row) * 128u + static_cast<size_t>(lane) * 4u;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(q_in + off));
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(bp[0]);
  const float2 f1 = __bfloat1622float2(bp[1]);
  const float4 rt = nc_fp8_roundtrip_128_warp(make_float4(f0.x, f0.y, f1.x, f1.y));
  uint2 out_u2;
  out_u2.x = nc_pack_bf16x2(rt.x, rt.y);
  out_u2.y = nc_pack_bf16x2(rt.z, rt.w);
  *reinterpret_cast<uint2*>(q_out + off) = out_u2;
}

// ============================================================================
// Kernel 1b: Per-128 E4M3FN + Upward-Pow2 UE8M0 Quantize
//   [..., 128] BF16 -> (q_out [..., 128] U8, scales_out [..., 1] U8)
// Grid: (ceil(total_rows / 4), 1, 1), Block: (128, 1, 1) (4 warps = 4 rows/CTA)
// ============================================================================
__global__ __launch_bounds__(128, 4) void nc_dsa_fp8_quantize_128_cuda(
    const nv_bfloat16* __restrict__ x_in,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ scales_out,
    unsigned int total_rows) {
  const unsigned int warp = threadIdx.x >> 5;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int row = blockIdx.x * 4u + warp;
  if (row >= total_rows) {
    return;
  }
  const size_t off = static_cast<size_t>(row) * 128u + static_cast<size_t>(lane) * 4u;
  const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_in + off));
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(bp[0]);
  const float2 f1 = __bfloat1622float2(bp[1]);
  unsigned int out_u32 = 0u;
  unsigned char e = 0u;
  nc_fp8_quant_128_warp(f0.x, f0.y, f1.x, f1.y, out_u32, e);
  *reinterpret_cast<unsigned int*>(q_out + off) = out_u32;
  if (lane == 0u) {
    scales_out[row] = e;
  }
}

// ============================================================================
// Kernel 2: Fused In-Place Paged KV (BF16 / INT8 / FP8_UE8M0) + Indexer Key Store
//   KV_FMT:  0 = BF16, 1 = INT8, 2 = FP8_UE8M0 (per-128 -> 2 U8 scales/slot)
//   IDX_FMT: 0 = BF16, 1 = BF16_FP8RT, 2 = FP8_UE8M0 (native U8 + U8 scale)
// Grid: (T, 1, 1), Block: (96, 1, 1) (Warp 0=K, Warp 1=V, Warp 2=k_idx)
// ============================================================================
template <int KV_FMT>
__device__ __forceinline__ void nc_dsa_store_kv_row(
    const nv_bfloat16* __restrict__ src_row,
    void* __restrict__ dst_pool,
    void* __restrict__ dst_scales,
    unsigned long long slot,
    unsigned int lane) {
  const uint4 u = __ldg(reinterpret_cast<const uint4*>(src_row + lane * 8u));
  if constexpr (KV_FMT == 0) {
    nv_bfloat16* dst =
        reinterpret_cast<nv_bfloat16*>(dst_pool) + slot * 256ull + lane * 8u;
    *reinterpret_cast<uint4*>(dst) = u;
  } else if constexpr (KV_FMT == 1) {
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    const float2 f2 = __bfloat1622float2(bp[2]);
    const float2 f3 = __bfloat1622float2(bp[3]);
    const float lmax = fmaxf(
        fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
        fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    const float maximum = nc_warp_max(lmax);
    const float scale = (maximum == 0.0f) ? 0.0f : (maximum / 127.0f);
    signed char* dst =
        reinterpret_cast<signed char*>(dst_pool) + slot * 256ull + lane * 8u;
    if (maximum == 0.0f) {
      *reinterpret_cast<uint2*>(dst) = make_uint2(0u, 0u);
    } else {
      auto q8 = [&](float x) -> signed char {
        const int qi = static_cast<int>(rintf(__fdiv_rn(x * 127.0f, maximum)));
        return static_cast<signed char>(qi < -127 ? -127 : (qi > 127 ? 127 : qi));
      };
      char4 c0 = make_char4(q8(f0.x), q8(f0.y), q8(f1.x), q8(f1.y));
      char4 c1 = make_char4(q8(f2.x), q8(f2.y), q8(f3.x), q8(f3.y));
      *reinterpret_cast<char4*>(dst) = c0;
      *reinterpret_cast<char4*>(dst + 4) = c1;
    }
    if (lane == 0u) {
      reinterpret_cast<float*>(dst_scales)[slot] = scale;
    }
  } else {
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    const float2 f2 = __bfloat1622float2(bp[2]);
    const float2 f3 = __bfloat1622float2(bp[3]);
    const unsigned int hw_mask = (lane >= 16u) ? 0xFFFF0000u : 0x0000FFFFu;
    uint2 out_u2;
    unsigned char e = 0u;
    nc_fp8_quant_128_hw16(f0, f1, f2, f3, hw_mask, out_u2, e);
    unsigned char* dst =
        reinterpret_cast<unsigned char*>(dst_pool) + slot * 256ull + lane * 8u;
    *reinterpret_cast<uint2*>(dst) = out_u2;
    const unsigned int e_other =
        __shfl_xor_sync(0xFFFFFFFFu, static_cast<unsigned int>(e), 16);
    if (lane == 0u) {
      unsigned short* sc_dst = reinterpret_cast<unsigned short*>(
          reinterpret_cast<unsigned char*>(dst_scales) + slot * 2ull);
      *sc_dst = static_cast<unsigned short>(
          static_cast<unsigned int>(e) | (e_other << 8u));
    }
  }
}

template <int KV_FMT, int IDX_FMT>
__global__ __launch_bounds__(96, 4) void nc_dsa_kv_index_store_cuda(
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const nv_bfloat16* __restrict__ k_idx,
    const int* __restrict__ slot_mapping,
    void* __restrict__ key_cache,
    void* __restrict__ value_cache,
    void* __restrict__ k_scales,
    void* __restrict__ v_scales,
    void* __restrict__ index_cache,
    unsigned char* __restrict__ index_scales,
    unsigned int T,
    unsigned int nb,
    unsigned int block_size,
    unsigned long long k_row_stride,
    unsigned long long v_row_stride,
    unsigned long long k_idx_row_stride) {
  __shared__ unsigned int s_sup[3];
  const unsigned int t = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5;
  if (t >= T) {
    return;
  }
  const int slot_i = __ldg(slot_mapping + t);
  if (slot_i < 0) {
    return;
  }
  const unsigned long long slot = static_cast<unsigned long long>(static_cast<unsigned int>(slot_i));
  const unsigned long long total_slots =
      static_cast<unsigned long long>(nb) * static_cast<unsigned long long>(block_size);
  if (slot >= total_slots) {
    return;
  }

  // Deterministic last-row-wins when `slot_mapping` contains duplicate slots.
  if (t + 1u < T) {
    bool superseded = false;
    for (unsigned int later = t + 1u + tid; later < T; later += 96u) {
      if (__ldg(slot_mapping + later) == slot_i) {
        superseded = true;
        break;
      }
    }
    const int w_sup = __any_sync(0xFFFFFFFFu, superseded);
    if (lane == 0u && warp < 3u) {
      s_sup[warp] = w_sup ? 1u : 0u;
    }
    __syncthreads();
    if ((s_sup[0] | s_sup[1] | s_sup[2]) != 0u) {
      return;
    }
  }

  if (warp == 0u) {
    nc_dsa_store_kv_row<KV_FMT>(
        k + static_cast<size_t>(t) * static_cast<size_t>(k_row_stride),
        key_cache, k_scales, slot, lane);
  } else if (warp == 1u) {
    nc_dsa_store_kv_row<KV_FMT>(
        v + static_cast<size_t>(t) * static_cast<size_t>(v_row_stride),
        value_cache, v_scales, slot, lane);
  } else if (warp == 2u) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
        k_idx + static_cast<size_t>(t) * static_cast<size_t>(k_idx_row_stride) +
        lane * 4u));
    if constexpr (IDX_FMT == 2) {
      const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(bp[0]);
      const float2 f1 = __bfloat1622float2(bp[1]);
      unsigned int out_u32 = 0u;
      unsigned char e = 0u;
      nc_fp8_quant_128_warp(f0.x, f0.y, f1.x, f1.y, out_u32, e);
      *reinterpret_cast<unsigned int*>(
          reinterpret_cast<unsigned char*>(index_cache) + slot * 128ull + lane * 4u) = out_u32;
      if (lane == 0u) {
        index_scales[slot] = e;
      }
    } else {
      uint2 out_u2 = raw;
      if constexpr (IDX_FMT == 1) {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(bp[0]);
        const float2 f1 = __bfloat1622float2(bp[1]);
        const float4 rt = nc_fp8_roundtrip_128_warp(make_float4(f0.x, f0.y, f1.x, f1.y));
        out_u2.x = nc_pack_bf16x2(rt.x, rt.y);
        out_u2.y = nc_pack_bf16x2(rt.z, rt.w);
      }
      *reinterpret_cast<uint2*>(
          reinterpret_cast<nv_bfloat16*>(index_cache) + slot * 128ull + lane * 4u) = out_u2;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 2b: Decoupled Paged Hot-KV + Optional Linear VRAM Index Store (SSD-KV)
//   KV_FMT:  0 = BF16, 1 = INT8, 2 = FP8_UE8M0
//   IDX_FMT: -1 = KV-only (Shared DSA layer, 2 warps / 64 thr),
//             0 = BF16 linear index, 1 = BF16_FP8RT linear index,
//             2 = FP8_UE8M0 linear index (Full DSA layer, 3 warps / 96 thr)
// Grid: (T, 1, 1), Block: (IDX_FMT < 0 ? 64 : 96, 1, 1)
// ============================================================================
template <int KV_FMT, int IDX_FMT>
__global__ __launch_bounds__(96, 4) void nc_dsa_kv_index_store_decoupled_cuda(
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const nv_bfloat16* __restrict__ k_idx,
    const int* __restrict__ kv_slot_mapping,
    const int* __restrict__ idx_slot_mapping,
    void* __restrict__ key_cache,
    void* __restrict__ value_cache,
    void* __restrict__ k_scales,
    void* __restrict__ v_scales,
    void* __restrict__ index_cache,
    unsigned char* __restrict__ index_scales,
    unsigned int T,
    unsigned long long kv_total_slots,
    unsigned long long idx_total_slots,
    unsigned long long k_row_stride,
    unsigned long long v_row_stride,
    unsigned long long k_idx_row_stride) {
  __shared__ unsigned int s_sup[2][3];
  const unsigned int t = blockIdx.x;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int stride_thr = (IDX_FMT < 0) ? 64u : 96u;
  if (t >= T) {
    return;
  }

  const int kv_slot_i = __ldg(kv_slot_mapping + t);
  bool do_kv = (kv_slot_i >= 0) &&
               (static_cast<unsigned long long>(static_cast<unsigned int>(kv_slot_i)) < kv_total_slots);

  [[maybe_unused]] int idx_slot_i = -1;
  bool do_idx = false;
  if constexpr (IDX_FMT >= 0) {
    idx_slot_i = __ldg(idx_slot_mapping + t);
    do_idx = (idx_slot_i >= 0) &&
             (static_cast<unsigned long long>(static_cast<unsigned int>(idx_slot_i)) < idx_total_slots);
  }
  if (!do_kv && !do_idx) {
    return;
  }

  // Deterministic last-row-wins independently for kv_slot_mapping and idx_slot_mapping.
  if (t + 1u < T) {
    bool kv_sup = false;
    bool idx_sup = false;
    for (unsigned int later = t + 1u + tid; later < T; later += stride_thr) {
      if (do_kv && __ldg(kv_slot_mapping + later) == kv_slot_i) {
        kv_sup = true;
      }
      if constexpr (IDX_FMT >= 0) {
        if (do_idx && __ldg(idx_slot_mapping + later) == idx_slot_i) {
          idx_sup = true;
        }
      }
      if ((!do_kv || kv_sup) && (!do_idx || idx_sup)) {
        break;
      }
    }
    const int w_kv_sup = __any_sync(0xFFFFFFFFu, kv_sup);
    const int w_idx_sup = (IDX_FMT >= 0) ? __any_sync(0xFFFFFFFFu, idx_sup) : 0;
    if (lane == 0u && warp < 3u) {
      s_sup[0][warp] = w_kv_sup ? 1u : 0u;
      s_sup[1][warp] = w_idx_sup ? 1u : 0u;
    }
    __syncthreads();
    const unsigned int kv_any = (IDX_FMT < 0)
        ? (s_sup[0][0] | s_sup[0][1])
        : (s_sup[0][0] | s_sup[0][1] | s_sup[0][2]);
    if (kv_any != 0u) {
      do_kv = false;
    }
    if constexpr (IDX_FMT >= 0) {
      if ((s_sup[1][0] | s_sup[1][1] | s_sup[1][2]) != 0u) {
        do_idx = false;
      }
    }
  }

  if (do_kv) {
    const unsigned long long kv_slot =
        static_cast<unsigned long long>(static_cast<unsigned int>(kv_slot_i));
    if (warp == 0u) {
      nc_dsa_store_kv_row<KV_FMT>(
          k + static_cast<size_t>(t) * static_cast<size_t>(k_row_stride),
          key_cache, k_scales, kv_slot, lane);
    } else if (warp == 1u) {
      nc_dsa_store_kv_row<KV_FMT>(
          v + static_cast<size_t>(t) * static_cast<size_t>(v_row_stride),
          value_cache, v_scales, kv_slot, lane);
    }
  }

  if constexpr (IDX_FMT >= 0) {
    if (do_idx && warp == 2u) {
      const unsigned long long idx_slot =
          static_cast<unsigned long long>(static_cast<unsigned int>(idx_slot_i));
      const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
          k_idx + static_cast<size_t>(t) * static_cast<size_t>(k_idx_row_stride) +
          lane * 4u));
      if constexpr (IDX_FMT == 2) {
        const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(bp[0]);
        const float2 f1 = __bfloat1622float2(bp[1]);
        unsigned int out_u32 = 0u;
        unsigned char e = 0u;
        nc_fp8_quant_128_warp(f0.x, f0.y, f1.x, f1.y, out_u32, e);
        *reinterpret_cast<unsigned int*>(
            reinterpret_cast<unsigned char*>(index_cache) + idx_slot * 128ull + lane * 4u) =
            out_u32;
        if (lane == 0u) {
          index_scales[idx_slot] = e;
        }
      } else {
        uint2 out_u2 = raw;
        if constexpr (IDX_FMT == 1) {
          const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&raw);
          const float2 f0 = __bfloat1622float2(bp[0]);
          const float2 f1 = __bfloat1622float2(bp[1]);
          const float4 rt = nc_fp8_roundtrip_128_warp(make_float4(f0.x, f0.y, f1.x, f1.y));
          out_u2.x = nc_pack_bf16x2(rt.x, rt.y);
          out_u2.y = nc_pack_bf16x2(rt.z, rt.w);
        }
        *reinterpret_cast<uint2*>(
            reinterpret_cast<nv_bfloat16*>(index_cache) + idx_slot * 128ull + lane * 4u) =
            out_u2;
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 3: Coalesced Half-Warp 128-bit Vectorized Indexer Scorer (SIMD/Decode)
//   16 half-warps/CTA x 2 steps = 32 keys/CTA; 16 lanes x 8 elems = 128!
//   IDX_FP8=true reads 8B E4M3FN/lane (128B/key) + 1B UE8M0 scale/key.
// Grid: (ceil(max_keys / 32), total_q, 1), Block: (256, 1, 1)
// ============================================================================
template <bool W_F32, bool HAS_OVERLAY, bool IDX_FP8>
__device__ __forceinline__ void nc_dsa_score_row_hw16(
    unsigned int r_local,
    unsigned int q,
    unsigned int s_base,
    const nv_bfloat16* __restrict__ q_idx,
    nv_bfloat16* __restrict__ sQ,
    float* __restrict__ sOut,
    const void* __restrict__ weights,
    const void* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const void* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int H_idx,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride,
    unsigned int fp8_round_q,
    int tid) {
  const int q_pos = __ldg(q_positions + q);
  if (q_pos < 0) {
    return;
  }
  const unsigned int num_keys =
      min(static_cast<unsigned int>(q_pos) + 1u, max_keys);
  if (num_keys <= topk || s_base >= num_keys) {
    return;
  }
  const int seq_id = (q_seq_ids != nullptr) ? __ldg(q_seq_ids + q) : 0;
  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const unsigned int hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const size_t q_row_base = static_cast<size_t>(q) * static_cast<size_t>(H_idx);
  const size_t w_row_base = static_cast<size_t>(q) * static_cast<size_t>(w_row_stride);
  const size_t score_row =
      static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);

  if (H_idx == 4u) {
    float2 rq0[4], rq1[4], rq2[4], rq3[4];
    float rwh[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 qu = __ldg(
          reinterpret_cast<const uint4*>(q_idx + (q_row_base + h) * 128u) + lane16);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      rq0[h] = __bfloat1622float2(qb[0]);
      rq1[h] = __bfloat1622float2(qb[1]);
      rq2[h] = __bfloat1622float2(qb[2]);
      rq3[h] = __bfloat1622float2(qb[3]);
      if (fp8_round_q != 0u) {
        nc_fp8_roundtrip_128_hw16(rq0[h], rq1[h], rq2[h], rq3[h], hw_mask);
      }
      rwh[h] = nc_dsa_read_weight<W_F32>(weights, w_row_base + h) * scale;
    }

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const unsigned int local_k = static_cast<unsigned int>(step * 16 + hw);
      const unsigned int k_pos = s_base + local_k;
      if (k_pos >= num_keys) {
        continue;
      }
      unsigned char k_scale_e = 0u;
      const void* kp = nc_dsa_idx_key_and_scale<HAS_OVERLAY, IDX_FP8>(
          k_pos, seq_id, index_cache, index_scales, overlay_index_keys,
          overlay_index_scales, block_tables, block_size, b_shift, b_mask,
          num_pages, max_blocks, num_seqs, base_len, overlay_len, k_scale_e);
      if (kp == nullptr) {
        if (lane16 == 0) {
          sOut[local_k] = 0.0f;
        }
        continue;
      }
      float2 k0, k1, k2, k3;
      float k_sc = 1.0f;
      if constexpr (IDX_FP8) {
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane16);
        k0 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x & 0xFFFFu));
        k1 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x >> 16u));
        k2 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y & 0xFFFFu));
        k3 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y >> 16u));
        k_sc = nc_decode_ue8m0_f32(k_scale_e);
      } else {
        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kp) + lane16);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        k0 = __bfloat1622float2(kb[0]);
        k1 = __bfloat1622float2(kb[1]);
        k2 = __bfloat1622float2(kb[2]);
        k3 = __bfloat1622float2(kb[3]);
      }

      float total = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float d = fmaf(rq0[h].x, k0.x, rq0[h].y * k0.y);
        d = fmaf(rq1[h].x, k1.x, fmaf(rq1[h].y, k1.y, d));
        d = fmaf(rq2[h].x, k2.x, fmaf(rq2[h].y, k2.y, d));
        d = fmaf(rq3[h].x, k3.x, fmaf(rq3[h].y, k3.y, d));
        d = nc_hw16_sum(d, hw_mask);
        if constexpr (IDX_FP8) {
          d *= k_sc;
        }
        total = fmaf(rwh[h], fmaxf(d, 0.0f), total);
      }
      if (lane16 == 0) {
        sOut[local_k] = total;
      }
    }
    __syncthreads();
    if (tid < 32) {
      const unsigned int k_pos = s_base + static_cast<unsigned int>(tid);
      if (k_pos < num_keys) {
        scores[score_row + k_pos] = sOut[tid];
      }
    }
    return;
  }

  const bool use_smem_q = (fp8_round_q != 0u) && (H_idx <= kNcDsaSharedQMaxRows);
  const bool inline_fp8 = (fp8_round_q != 0u) && !use_smem_q;
  if (use_smem_q) {
    nc_dsa_stage_q_fp8_smem(
        q_idx, sQ, q_row_base, H_idx, static_cast<unsigned int>(tid));
  }

#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const unsigned int local_k = static_cast<unsigned int>(step * 16 + hw);
    const unsigned int k_pos = s_base + local_k;
    if (k_pos >= num_keys) {
      continue;
    }
    unsigned char k_scale_e = 0u;
    const void* kp = nc_dsa_idx_key_and_scale<HAS_OVERLAY, IDX_FP8>(
        k_pos, seq_id, index_cache, index_scales, overlay_index_keys,
        overlay_index_scales, block_tables, block_size, b_shift, b_mask,
        num_pages, max_blocks, num_seqs, base_len, overlay_len, k_scale_e);
    if (kp == nullptr) {
      if (lane16 == 0) {
        sOut[local_k] = 0.0f;
      }
      continue;
    }
    float2 k0, k1, k2, k3;
    float k_sc = 1.0f;
    if constexpr (IDX_FP8) {
      const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane16);
      k0 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x & 0xFFFFu));
      k1 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x >> 16u));
      k2 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y & 0xFFFFu));
      k3 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y >> 16u));
      k_sc = nc_decode_ue8m0_f32(k_scale_e);
    } else {
      const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kp) + lane16);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
      k0 = __bfloat1622float2(kb[0]);
      k1 = __bfloat1622float2(kb[1]);
      k2 = __bfloat1622float2(kb[2]);
      k3 = __bfloat1622float2(kb[3]);
    }

    float total = 0.0f;
    for (unsigned int h = 0u; h < H_idx; ++h) {
      const uint4 qu = use_smem_q
          ? *(reinterpret_cast<const uint4*>(sQ + static_cast<size_t>(h) * 128u) + lane16)
          : __ldg(reinterpret_cast<const uint4*>(q_idx + (q_row_base + h) * 128u) + lane16);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      float2 q0 = __bfloat1622float2(qb[0]);
      float2 q1 = __bfloat1622float2(qb[1]);
      float2 q2 = __bfloat1622float2(qb[2]);
      float2 q3 = __bfloat1622float2(qb[3]);
      if (inline_fp8) {
        nc_fp8_roundtrip_128_hw16(q0, q1, q2, q3, hw_mask);
      }
      float d = fmaf(q0.x, k0.x, q0.y * k0.y);
      d = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, d));
      d = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, d));
      d = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, d));
      d = nc_hw16_sum(d, hw_mask);
      if constexpr (IDX_FP8) {
        d *= k_sc;
      }
      const float wh = nc_dsa_read_weight<W_F32>(weights, w_row_base + h) * scale;
      total = fmaf(wh, fmaxf(d, 0.0f), total);
    }
    if (lane16 == 0) {
      sOut[local_k] = total;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const unsigned int k_pos = s_base + static_cast<unsigned int>(tid);
    if (k_pos < num_keys) {
      scores[score_row + k_pos] = sOut[tid];
    }
  }
}

template <bool W_F32, bool HAS_OVERLAY, bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void nc_dsa_indexer_score_simd_cuda(
    const nv_bfloat16* __restrict__ q_idx,
    const void* __restrict__ weights,
    const void* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const void* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int H_idx,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride,
    unsigned int fp8_round_q) {
  __shared__ __align__(16) nv_bfloat16 sQ[kNcDsaSharedQMaxRows * 128u];
  __shared__ float sOut[32];
  const unsigned int r_local = blockIdx.y;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int q = q_offset + r_local;
  const unsigned int s_base = blockIdx.x * 32u;
  nc_dsa_score_row_hw16<W_F32, HAS_OVERLAY, IDX_FP8>(
      r_local, q, s_base, q_idx, sQ, sOut, weights, index_cache, index_scales,
      overlay_index_keys, overlay_index_scales, block_tables, q_seq_ids,
      q_positions, scores, H_idx, topk, max_keys, score_stride, block_size,
      num_pages, max_blocks, num_seqs, base_len, overlay_len, scale,
      w_row_stride, fp8_round_q, static_cast<int>(threadIdx.x));
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 4: Shared-K Multi-Query Decode/Verify Indexer Scorer (2 <= Q <= 24)
//   Partitions `total_q` into `q_group_size`-query groups along `blockIdx.y`
//   (up to 8 queries/group with 32-row sQ SMEM so K=5..6 and uniform multi-lane
//   verify never double-read `index_cache`). Inside each group, contiguous runs
//   sharing `seq_id` load each key vector ONCE, score all queries in the run,
//   and coalesce stores via `sOut[8 * 32]` (128-byte warp writes!).
// Grid: (ceil(max_keys / 32), ceil(total_q / q_group_size), 1), Block: (256, 1, 1)
// ============================================================================
template <bool W_F32, bool HAS_OVERLAY, bool IDX_FP8>
__device__ __forceinline__ void nc_dsa_score_run_sharedk_32(
    unsigned int r_local_start,
    unsigned int run_len,
    unsigned int q_offset,
    int seq_id,
    unsigned int s_base,
    unsigned int run_max_sparse_keys,
    const nv_bfloat16* __restrict__ q_idx,
    const nv_bfloat16* q_sq,
    unsigned int sq_r_local0,
    float* __restrict__ sOut,
    const void* __restrict__ weights,
    const void* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const void* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int H_idx,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int k_offset,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride,
    unsigned int fp8_round_q,
    int tid) {
  if (run_len == 0u || run_max_sparse_keys <= topk || s_base >= run_max_sparse_keys) {
    return;
  }
  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const unsigned int warp = static_cast<unsigned int>(tid >> 5);
  const unsigned int lane = static_cast<unsigned int>(tid & 31);
  const unsigned int hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const bool use_smem_q = (q_sq != nullptr);
  const bool inline_fp8 = (fp8_round_q != 0u) && !use_smem_q;

  for (unsigned int i0 = 0u; i0 < run_len; i0 += 8u) {
    const unsigned int chunk_len = min(8u, run_len - i0);
#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const unsigned int local_k = static_cast<unsigned int>(step * 16 + hw);
      const unsigned int k_pos = s_base + local_k;
      if (k_pos >= run_max_sparse_keys) {
        continue;
      }
      unsigned char k_scale_e = 0u;
      const void* kp = nc_dsa_idx_key_and_scale<HAS_OVERLAY, IDX_FP8>(
          k_pos, seq_id, index_cache, index_scales, overlay_index_keys,
          overlay_index_scales, block_tables, block_size, b_shift, b_mask,
          num_pages, max_blocks, num_seqs, base_len, overlay_len, k_scale_e);
      float2 k0 = make_float2(0.0f, 0.0f);
      float2 k1 = make_float2(0.0f, 0.0f);
      float2 k2 = make_float2(0.0f, 0.0f);
      float2 k3 = make_float2(0.0f, 0.0f);
      float k_sc = 1.0f;
      if (kp != nullptr) {
        if constexpr (IDX_FP8) {
          const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane16);
          k0 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x & 0xFFFFu));
          k1 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x >> 16u));
          k2 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y & 0xFFFFu));
          k3 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y >> 16u));
          k_sc = nc_decode_ue8m0_f32(k_scale_e);
        } else {
          const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kp) + lane16);
          const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
          k0 = __bfloat1622float2(kb[0]);
          k1 = __bfloat1622float2(kb[1]);
          k2 = __bfloat1622float2(kb[2]);
          k3 = __bfloat1622float2(kb[3]);
        }
      }
      for (unsigned int ci = 0u; ci < chunk_len; ++ci) {
        const unsigned int r_local = r_local_start + i0 + ci;
        const unsigned int q = q_offset + r_local;
        const int qp = __ldg(q_positions + q);
        if (qp < 0) {
          continue;
        }
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk <= topk || k_pos >= nk) {
          continue;
        }
        if (kp == nullptr) {
          if (lane16 == 0) {
            sOut[ci * 32u + local_k] = 0.0f;
          }
          continue;
        }
        const size_t q_row_base = static_cast<size_t>(q) * static_cast<size_t>(H_idx);
        const size_t sq_row_base =
            static_cast<size_t>(r_local - sq_r_local0) * static_cast<size_t>(H_idx);
        const size_t w_row_base = static_cast<size_t>(q) * static_cast<size_t>(w_row_stride);
        float total = 0.0f;
        for (unsigned int h = 0u; h < H_idx; ++h) {
          const uint4 qu = use_smem_q
              ? *(reinterpret_cast<const uint4*>(q_sq + (sq_row_base + h) * 128u) + lane16)
              : __ldg(reinterpret_cast<const uint4*>(q_idx + (q_row_base + h) * 128u) + lane16);
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
          float2 q0 = __bfloat1622float2(qb[0]);
          float2 q1 = __bfloat1622float2(qb[1]);
          float2 q2 = __bfloat1622float2(qb[2]);
          float2 q3 = __bfloat1622float2(qb[3]);
          if (inline_fp8) {
            nc_fp8_roundtrip_128_hw16(q0, q1, q2, q3, hw_mask);
          }
          float d = fmaf(q0.x, k0.x, q0.y * k0.y);
          d = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, d));
          d = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, d));
          d = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, d));
          d = nc_hw16_sum(d, hw_mask);
          if constexpr (IDX_FP8) {
            d *= k_sc;
          }
          const float wh = nc_dsa_read_weight<W_F32>(weights, w_row_base + h) * scale;
          total = fmaf(wh, fmaxf(d, 0.0f), total);
        }
        if (lane16 == 0) {
          sOut[ci * 32u + local_k] = total;
        }
      }
    }
    __syncthreads();
    if (warp < chunk_len) {
      const unsigned int r_local = r_local_start + i0 + warp;
      const unsigned int q = q_offset + r_local;
      const int qp = __ldg(q_positions + q);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        const unsigned int k_pos = s_base + lane;
        if (nk > topk && k_pos < nk && k_pos < run_max_sparse_keys) {
          scores[static_cast<size_t>(r_local) * static_cast<size_t>(score_stride) +
                 (k_pos - k_offset)] = sOut[warp * 32u + lane];
        }
      }
    }
    if (i0 + 8u < run_len) {
      __syncthreads();
    }
  }
}

template <bool W_F32, bool HAS_OVERLAY, bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void nc_dsa_indexer_score_decode_sharedk_cuda(
    const nv_bfloat16* __restrict__ q_idx,
    const void* __restrict__ weights,
    const void* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const void* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int q_group_size,
    unsigned int H_idx,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride,
    unsigned int fp8_round_q) {
  __shared__ __align__(16) nv_bfloat16 sQ[kNcDsaSharedQMaxRows * 128u];
  __shared__ float sOut[8 * 32];
  const unsigned int s_base = blockIdx.x * 32u;
  const unsigned int r_local0 = blockIdx.y * q_group_size;
  if (s_base >= max_keys || r_local0 >= total_q || q_group_size == 0u) {
    return;
  }
  const unsigned int n_rows = min(q_group_size, total_q - r_local0);
  const unsigned int q0 = q_offset + r_local0;
  const int tid = static_cast<int>(threadIdx.x);

  unsigned int group_max_k = 0u;
  for (unsigned int i = 0u; i < n_rows; ++i) {
    const int qp = __ldg(q_positions + q0 + i);
    if (qp >= 0) {
      const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
      if (nk > topk) {
        group_max_k = max(group_max_k, nk);
      }
    }
  }
  if (group_max_k <= topk || s_base >= group_max_k) {
    return;
  }

  const unsigned long long total_q_rows64 =
      static_cast<unsigned long long>(n_rows) * static_cast<unsigned long long>(H_idx);
  const nv_bfloat16* q_sq = nullptr;
  if (fp8_round_q != 0u &&
      total_q_rows64 <= static_cast<unsigned long long>(kNcDsaSharedQMaxRows)) {
    nc_dsa_stage_q_fp8_smem(
        q_idx, sQ,
        static_cast<size_t>(q0) * static_cast<size_t>(H_idx),
        static_cast<unsigned int>(total_q_rows64),
        static_cast<unsigned int>(tid));
    q_sq = sQ;
  }

  unsigned int r = 0u;
  while (r < n_rows) {
    const int run_seq = (q_seq_ids != nullptr) ? __ldg(q_seq_ids + q0 + r) : 0;
    unsigned int run_end = r + 1u;
    unsigned int run_max_k = 0u;
    {
      const int qp = __ldg(q_positions + q0 + r);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) {
          run_max_k = nk;
        }
      }
    }
    while (run_end < n_rows &&
           (q_seq_ids == nullptr || __ldg(q_seq_ids + q0 + run_end) == run_seq)) {
      const int qp = __ldg(q_positions + q0 + run_end);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) {
          run_max_k = max(run_max_k, nk);
        }
      }
      ++run_end;
    }
    nc_dsa_score_run_sharedk_32<W_F32, HAS_OVERLAY, IDX_FP8>(
        r_local0 + r, run_end - r, q_offset, run_seq, s_base, run_max_k,
        q_idx, q_sq, r_local0, sOut, weights, index_cache, index_scales,
        overlay_index_keys, overlay_index_scales, block_tables, q_positions,
        scores, H_idx, topk, max_keys, 0u, score_stride, block_size, num_pages,
        max_blocks, num_seqs, base_len, overlay_len, scale, w_row_stride,
        fp8_round_q, tid);
    if (run_end < n_rows) {
      __syncthreads();
    }
    r = run_end;
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 5: Tensor Core `m16n8k16` Pipelined Multi-Wave Indexer Scorer
//   Stages K[64, 128] ONCE (16 KiB SMEM) and reuses it across up to 4 waves
//   of 2-stage cp.async double-buffered Q[2][64, 128] (32 KiB SMEM -> 48 KiB
//   total, 2 CTAs/SM with 100% SMEM carveout).
//   At H_IDX=4: 4 queries x 4 heads = 16 rows per warp = 16 queries/wave,
//   up to 64 queries/CTA -> 64x K-cache reuse!
//   Reduces H_IDX heads purely in registers via warp-shuffle (zero SMEM!).
// Grid: (ceil(total_q / super_bq), ceil(max_keys / 64), 1), Block: (256, 1, 1)
// ============================================================================
template <bool W_F32, bool HAS_OVERLAY, int H_IDX>
__global__ __launch_bounds__(256, 2) void nc_dsa_indexer_score_tc_cuda(
    const nv_bfloat16* __restrict__ q_idx,
    const void* __restrict__ weights,
    const nv_bfloat16* __restrict__ index_cache,
    const nv_bfloat16* __restrict__ overlay_index_keys,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int super_bq,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int k_offset,
    unsigned int k_end,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride) {
  constexpr int Q_PER_WARP = 16 / H_IDX;
  constexpr int Q_PER_WAVE = 4 * Q_PER_WARP;
  constexpr int BN = 64;
  constexpr int ID = 128;

  // Keep static SMEM strictly <= 49,152 B (48 KiB): reuse sK for setup reduction
  // and for the rare mixed-seq fallback's sOut[8 * 32] buffer.
  __shared__ __align__(128) nv_bfloat16 sK[BN * ID];       // 16 KiB
  __shared__ __align__(128) nv_bfloat16 sQ[2][64 * ID];    // 32 KiB

  const unsigned int r_local0 = blockIdx.x * super_bq;
  const unsigned int s_local = blockIdx.y * BN;
  const unsigned int s_base = k_offset + s_local;
  if (r_local0 >= total_q || s_base >= k_end) {
    return;
  }
  const unsigned int n_rows = min(super_bq, total_q - r_local0);
  const unsigned int q0 = q_offset + r_local0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  // Parallelized n_rows setup across all 256 threads (warp + block reduction).
  const int seq0 = (q_seq_ids != nullptr) ? __ldg(q_seq_ids + q0) : 0;
  bool local_same = (seq0 >= 0 && static_cast<unsigned int>(seq0) < num_seqs);
  unsigned int local_max_k = 0u;
  for (unsigned int r = static_cast<unsigned int>(tid); r < n_rows; r += 256u) {
    if (q_seq_ids != nullptr && __ldg(q_seq_ids + q0 + r) != seq0) {
      local_same = false;
    }
    const int qp = __ldg(q_positions + q0 + r);
    if (qp >= 0) {
      const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
      if (nk > topk) {
        local_max_k = max(local_max_k, min(nk, k_end));
      }
    }
  }
  const unsigned int w_same = __all_sync(0xFFFFFFFFu, local_same) ? 1u : 0u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max_k = max(local_max_k, __shfl_xor_sync(0xFFFFFFFFu, local_max_k, off));
  }
  unsigned int* s_setup = reinterpret_cast<unsigned int*>(sK);
  if (lane == 0) {
    s_setup[warp] = local_max_k;
    s_setup[8 + warp] = w_same;
  }
  __syncthreads();

  unsigned int max_sparse_keys = 0u;
  unsigned int same_all = 1u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    max_sparse_keys = max(max_sparse_keys, s_setup[w]);
    same_all &= s_setup[8 + w];
  }
  const bool all_same_seq = (same_all != 0u);
  if (max_sparse_keys <= topk || s_base >= max_sparse_keys) {
    return;
  }

  // Barrier so all threads finish reading s_setup before overwriting sK.
  __syncthreads();

  if (!all_same_seq) {
    float* s_out_fb = reinterpret_cast<float*>(sK);
    unsigned int r = 0u;
    while (r < n_rows) {
      const int run_seq = __ldg(q_seq_ids + q0 + r);
      unsigned int run_end = r + 1u;
      unsigned int run_max_k = 0u;
      {
        const int qp = __ldg(q_positions + q0 + r);
        if (qp >= 0) {
          const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
          if (nk > topk) {
            run_max_k = min(nk, k_end);
          }
        }
      }
      while (run_end < n_rows && __ldg(q_seq_ids + q0 + run_end) == run_seq) {
        const int qp = __ldg(q_positions + q0 + run_end);
        if (qp >= 0) {
          const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
          if (nk > topk) {
            run_max_k = max(run_max_k, min(nk, k_end));
          }
        }
        ++run_end;
      }
      for (unsigned int half = 0u; half < 2u; ++half) {
        const unsigned int sb = s_base + half * 32u;
        if (sb < run_max_k) {
          nc_dsa_score_run_sharedk_32<W_F32, HAS_OVERLAY, false>(
              r_local0 + r, run_end - r, q_offset, run_seq, sb, run_max_k,
              q_idx, nullptr, 0u, s_out_fb, weights, index_cache, nullptr,
              overlay_index_keys, nullptr, block_tables, q_positions, scores,
              static_cast<unsigned int>(H_IDX), topk, max_keys, k_offset,
              score_stride, block_size, num_pages, max_blocks, num_seqs,
              base_len, overlay_len, scale, w_row_stride, 0u, tid);
          __syncthreads();
        }
      }
      r = run_end;
    }
    return;
  }

  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;
  const int c8 = tid & 15;
  const int r0 = tid >> 4;

  // Stage K[64, 128] ONCE for `seq0`.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + i * 16;
    const unsigned int key_idx = s_base + static_cast<unsigned int>(r);
    const nv_bfloat16* kp = (key_idx < max_sparse_keys)
        ? nc_dsa_idx_key_ptr<HAS_OVERLAY>(
              key_idx, seq0, index_cache, overlay_index_keys, block_tables,
              block_size, b_shift, b_mask, num_pages, max_blocks, num_seqs,
              base_len, overlay_len)
        : nullptr;
    const bool ok = (kp != nullptr);
    const nv_bfloat16* gp = ok ? (kp + c8 * 8) : index_cache;
    ptx_cp_async16_cg_zfill(&sK[nc_swiz128(r, c8)], gp, ok);
  }

  auto issue_q_wave = [&](unsigned int w_off, int buf) {
    const unsigned int w_rows = min(static_cast<unsigned int>(Q_PER_WAVE), n_rows - w_off);
    const unsigned int total_m = w_rows * static_cast<unsigned int>(H_IDX);
    const size_t q_row0 =
        static_cast<size_t>(q0 + w_off) * static_cast<size_t>(H_IDX);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 16;
      const bool ok = (static_cast<unsigned int>(r) < total_m);
      const nv_bfloat16* gp = ok ? (q_idx + (q_row0 + r) * ID + c8 * 8) : q_idx;
      ptx_cp_async16_cg_zfill(&sQ[buf][nc_swiz128(r, c8)], gp, ok);
    }
    ptx_cp_commit();
  };

  issue_q_wave(0u, 0);
  ptx_cp_wait<0>();
  __syncthreads();

  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int q_ld_r = warp_m * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int k_n_base = warp_n * 32;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const unsigned int col_local_base =
      s_local + static_cast<unsigned int>(k_n_base + 2 * tid_in_grp);

  const int row0_in_wave = warp_m * 16 + group_id;
  const int row1_in_wave = row0_in_wave + 8;
  const unsigned int q_in_w0 = static_cast<unsigned int>(row0_in_wave / H_IDX);
  const unsigned int h0 = static_cast<unsigned int>(row0_in_wave % H_IDX);
  const unsigned int q_in_w1 = static_cast<unsigned int>(row1_in_wave / H_IDX);
  const unsigned int h1 = static_cast<unsigned int>(row1_in_wave % H_IDX);

  const unsigned int n_waves =
      (n_rows + static_cast<unsigned int>(Q_PER_WAVE) - 1u) /
      static_cast<unsigned int>(Q_PER_WAVE);

  for (unsigned int w = 0u; w < n_waves; ++w) {
    const int cur_buf = static_cast<int>(w & 1u);
    const unsigned int w_off = w * static_cast<unsigned int>(Q_PER_WAVE);
    const unsigned int w_rows = min(static_cast<unsigned int>(Q_PER_WAVE), n_rows - w_off);
    const bool has_next = (w + 1u) < n_waves;
    if (has_next) {
      issue_q_wave((w + 1u) * static_cast<unsigned int>(Q_PER_WAVE), cur_buf ^ 1);
    }

    float acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      ptx_ldmatrix_x4(
          a0, a1, a2, a3,
          &sQ[cur_buf][nc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int kc8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[nc_swiz128(k_n_base + k_ld_r0, kc8)]);
      ptx_mma_m16n8k16_bf16_v(
          acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, a2, a3, b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, a2, a3, b2, b3);
      ptx_ldmatrix_x4(
          b0, b1, b2, b3, &sK[nc_swiz128(k_n_base + 16 + k_ld_r0, kc8)]);
      ptx_mma_m16n8k16_bf16_v(
          acc[2][0], acc[2][1], acc[2][2], acc[2][3], a0, a1, a2, a3, b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          acc[3][0], acc[3][1], acc[3][2], acc[3][3], a0, a1, a2, a3, b2, b3);
    }

    const unsigned int gq0 = q0 + w_off + q_in_w0;
    const unsigned int gq1 = q0 + w_off + q_in_w1;
    const bool ok_q0 = (q_in_w0 < w_rows);
    const bool ok_q1 = (q_in_w1 < w_rows);
    const float wt0 = ok_q0
        ? (nc_dsa_read_weight<W_F32>(
               weights, static_cast<size_t>(gq0) * static_cast<size_t>(w_row_stride) + h0) *
           scale)
        : 0.0f;
    const float wt1 = ok_q1
        ? (nc_dsa_read_weight<W_F32>(
               weights, static_cast<size_t>(gq1) * static_cast<size_t>(w_row_stride) + h1) *
           scale)
        : 0.0f;

    unsigned int nk0 = 0u;
    if (ok_q0) {
      const int qp = __ldg(q_positions + gq0);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) nk0 = min(nk, k_end);
      }
    }
    unsigned int nk1 = 0u;
    if (ok_q1) {
      const int qp = __ldg(q_positions + gq1);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) nk1 = min(nk, k_end);
      }
    }

    float* dst0 = scores +
        static_cast<size_t>(r_local0 + w_off + q_in_w0) *
            static_cast<size_t>(score_stride);
    float* dst1 = scores +
        static_cast<size_t>(r_local0 + w_off + q_in_w1) *
            static_cast<size_t>(score_stride);

    const bool is_leader = (group_id & (H_IDX - 1)) == 0;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float v00 = wt0 * fmaxf(acc[nt][0], 0.0f);
      float v01 = wt0 * fmaxf(acc[nt][1], 0.0f);
      float v10 = wt1 * fmaxf(acc[nt][2], 0.0f);
      float v11 = wt1 * fmaxf(acc[nt][3], 0.0f);
      if constexpr (H_IDX == 16) {
        v00 += v10;
        v01 += v11;
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 4);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 4);
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 8);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 8);
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
      } else {
        if constexpr (H_IDX >= 2) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 4);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 4);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 4);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 4);
        }
        if constexpr (H_IDX >= 4) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 8);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 8);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 8);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 8);
        }
        if constexpr (H_IDX >= 8) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 16);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 16);
        }
      }
      if (is_leader) {
        const unsigned int c_local = col_local_base + static_cast<unsigned int>(nt * 8);
        const unsigned int c_global = k_offset + c_local;
        if (nk0 > 0u) {
          if (c_global + 1u < nk0) {
            *reinterpret_cast<float2*>(dst0 + c_local) = make_float2(v00, v01);
          } else if (c_global < nk0) {
            dst0[c_local] = v00;
          }
        }
        if constexpr (H_IDX < 16) {
          if (nk1 > 0u) {
            if (c_global + 1u < nk1) {
              *reinterpret_cast<float2*>(dst1 + c_local) = make_float2(v10, v11);
            } else if (c_global < nk1) {
              dst1[c_local] = v10;
            }
          }
        }
      }
    }

    if (has_next) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 5b: Native FP8 Tensor Core `m16n8k32.e4m3` Pipelined Indexer Scorer
//   Stages K_fp8[128, 128] (16 KiB) + sKs[128] (512 B) ONCE and reuses across
//   up to 4 waves of double-buffered Q_fp8[2][64, 128] (16 KiB) + sQs[2][64]
//   (512 B) = ~33 KiB SMEM!
//   BN = 128 keys/CTA (2x Q reuse vs BF16 TC), K_STEPS = 4 (k = 32/MMA!).
//   Factors s_Q * s_K outside fmaxf(acc, 0.0f), preserving signed weights.
// Grid: (ceil(total_q / super_bq), ceil((k_end - k_offset) / 128), 1), Block: (256, 1, 1)
// ============================================================================
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    (!defined(__CUDACC_VER_MAJOR__) || __CUDACC_VER_MAJOR__ > 12 || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define NC_DSA_HAS_MMA_E4M3 1
__device__ __forceinline__ void nc_mma_m16n8k32_e4m3_v(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#else
#define NC_DSA_HAS_MMA_E4M3 0
#endif

template <bool W_F32, bool HAS_OVERLAY, int H_IDX>
__global__ __launch_bounds__(256, 2) void nc_dsa_indexer_score_tc_fp8_cuda(
    const unsigned char* __restrict__ q_fp8,
    const unsigned char* __restrict__ q_fp8_scales,
    const nv_bfloat16* __restrict__ q_bf16,
    const void* __restrict__ weights,
    const unsigned char* __restrict__ index_cache,
    const unsigned char* __restrict__ index_scales,
    const unsigned char* __restrict__ overlay_index_keys,
    const unsigned char* __restrict__ overlay_index_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    float* __restrict__ scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int super_bq,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int k_offset,
    unsigned int k_end,
    unsigned int score_stride,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int base_len,
    unsigned int overlay_len,
    float scale,
    unsigned long long w_row_stride) {
  constexpr int Q_PER_WARP = 16 / H_IDX;
  constexpr int Q_PER_WAVE = 4 * Q_PER_WARP;
  constexpr int BN = 128;
  constexpr int ID = 128;

  __shared__ __align__(128) unsigned char sK[BN * ID];       // 16 KiB
  __shared__ __align__(128) unsigned char sQ[2][64 * ID];    // 16 KiB
  __shared__ float sKs[BN];                                  // 512 B
  __shared__ float sQs[2][64];                               // 512 B

  const unsigned int r_local0 = blockIdx.x * super_bq;
  const unsigned int s_local = blockIdx.y * BN;
  const unsigned int s_base = k_offset + s_local;
  if (r_local0 >= total_q || s_base >= k_end) {
    return;
  }
  const unsigned int n_rows = min(super_bq, total_q - r_local0);
  const unsigned int q0 = q_offset + r_local0;
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int seq0 = (q_seq_ids != nullptr) ? __ldg(q_seq_ids + q0) : 0;
  bool local_same = (seq0 >= 0 && static_cast<unsigned int>(seq0) < num_seqs);
  unsigned int local_max_k = 0u;
  for (unsigned int r = static_cast<unsigned int>(tid); r < n_rows; r += 256u) {
    if (q_seq_ids != nullptr && __ldg(q_seq_ids + q0 + r) != seq0) {
      local_same = false;
    }
    const int qp = __ldg(q_positions + q0 + r);
    if (qp >= 0) {
      const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
      if (nk > topk) {
        local_max_k = max(local_max_k, min(nk, k_end));
      }
    }
  }
  const unsigned int w_same = __all_sync(0xFFFFFFFFu, local_same) ? 1u : 0u;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_max_k = max(local_max_k, __shfl_xor_sync(0xFFFFFFFFu, local_max_k, off));
  }
  unsigned int* s_setup = reinterpret_cast<unsigned int*>(sK);
  if (lane == 0) {
    s_setup[warp] = local_max_k;
    s_setup[8 + warp] = w_same;
  }
  __syncthreads();

  unsigned int max_sparse_keys = 0u;
  unsigned int same_all = 1u;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    max_sparse_keys = max(max_sparse_keys, s_setup[w]);
    same_all &= s_setup[8 + w];
  }
  const bool all_same_seq = (NC_DSA_HAS_MMA_E4M3 != 0) && (same_all != 0u);
  if (max_sparse_keys <= topk || s_base >= max_sparse_keys) {
    return;
  }
  __syncthreads();

  if (!all_same_seq) {
    float* s_out_fb = reinterpret_cast<float*>(sK);
    unsigned int r = 0u;
    while (r < n_rows) {
      const int run_seq = (q_seq_ids != nullptr) ? __ldg(q_seq_ids + q0 + r) : 0;
      unsigned int run_end = r + 1u;
      unsigned int run_max_k = 0u;
      {
        const int qp = __ldg(q_positions + q0 + r);
        if (qp >= 0) {
          const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
          if (nk > topk) {
            run_max_k = min(nk, k_end);
          }
        }
      }
      while (run_end < n_rows &&
             (q_seq_ids == nullptr || __ldg(q_seq_ids + q0 + run_end) == run_seq)) {
        const int qp = __ldg(q_positions + q0 + run_end);
        if (qp >= 0) {
          const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
          if (nk > topk) {
            run_max_k = max(run_max_k, min(nk, k_end));
          }
        }
        ++run_end;
      }
      for (unsigned int half = 0u; half < 4u; ++half) {
        const unsigned int sb = s_base + half * 32u;
        if (sb < run_max_k) {
          nc_dsa_score_run_sharedk_32<W_F32, HAS_OVERLAY, true>(
              r_local0 + r, run_end - r, q_offset, run_seq, sb, run_max_k,
              q_bf16, nullptr, 0u, s_out_fb, weights, index_cache, index_scales,
              overlay_index_keys, overlay_index_scales, block_tables,
              q_positions, scores, static_cast<unsigned int>(H_IDX), topk,
              max_keys, k_offset, score_stride, block_size, num_pages,
              max_blocks, num_seqs, base_len, overlay_len, scale, w_row_stride,
              1u, tid);
          __syncthreads();
        }
      }
      r = run_end;
    }
    return;
  }

#if NC_DSA_HAS_MMA_E4M3
  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;
  const int c16 = tid & 7;
  const int r0 = tid >> 3;

  // Stage K_fp8[128, 128] + sKs[128] ONCE for `seq0`.
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = r0 + i * 32;
    const unsigned int key_idx = s_base + static_cast<unsigned int>(r);
    unsigned char ke = 0u;
    const void* kp = (key_idx < max_sparse_keys)
        ? nc_dsa_idx_key_and_scale<HAS_OVERLAY, true>(
              key_idx, seq0, index_cache, index_scales, overlay_index_keys,
              overlay_index_scales, block_tables, block_size, b_shift, b_mask,
              num_pages, max_blocks, num_seqs, base_len, overlay_len, ke)
        : nullptr;
    const bool ok = (kp != nullptr);
    const unsigned char* gp =
        ok ? (reinterpret_cast<const unsigned char*>(kp) + c16 * 16) : index_cache;
    ptx_cp_async16_cg_zfill(&sK[nc_swiz128b(r, c16)], gp, ok);
    if (c16 == 0) {
      sKs[r] = ok ? nc_decode_ue8m0_f32(ke) : 0.0f;
    }
  }

  auto issue_q_wave = [&](unsigned int w_off, int buf) {
    const unsigned int w_rows = min(static_cast<unsigned int>(Q_PER_WAVE), n_rows - w_off);
    const unsigned int total_m = w_rows * static_cast<unsigned int>(H_IDX);
    const size_t q_row0 =
        static_cast<size_t>(q0 + w_off) * static_cast<size_t>(H_IDX);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int r = r0 + i * 32;
      const bool ok = (static_cast<unsigned int>(r) < total_m);
      const unsigned char* gp =
          ok ? (q_fp8 + (q_row0 + r) * ID + c16 * 16) : q_fp8;
      ptx_cp_async16_cg_zfill(&sQ[buf][nc_swiz128b(r, c16)], gp, ok);
    }
    if (tid < 64) {
      const bool ok = (static_cast<unsigned int>(tid) < total_m);
      sQs[buf][tid] = ok ? nc_decode_ue8m0_f32(__ldg(q_fp8_scales + q_row0 + tid)) : 0.0f;
    }
    ptx_cp_commit();
  };

  issue_q_wave(0u, 0);
  ptx_cp_wait<0>();
  __syncthreads();

  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;
  const int q_ld_r = warp_m * 16 + (lane & 15);
  const int q_ld_c16_base = (lane >> 4) & 1;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c16_base = (lane >> 3) & 1;
  const int k_n_base = warp_n * 64;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const unsigned int col_local_base =
      s_local + static_cast<unsigned int>(k_n_base + 2 * tid_in_grp);

  const int row0_in_wave = warp_m * 16 + group_id;
  const int row1_in_wave = row0_in_wave + 8;
  const unsigned int q_in_w0 = static_cast<unsigned int>(row0_in_wave / H_IDX);
  const unsigned int h0 = static_cast<unsigned int>(row0_in_wave % H_IDX);
  const unsigned int q_in_w1 = static_cast<unsigned int>(row1_in_wave / H_IDX);
  const unsigned int h1 = static_cast<unsigned int>(row1_in_wave % H_IDX);

  const unsigned int n_waves =
      (n_rows + static_cast<unsigned int>(Q_PER_WAVE) - 1u) /
      static_cast<unsigned int>(Q_PER_WAVE);

  for (unsigned int w = 0u; w < n_waves; ++w) {
    const int cur_buf = static_cast<int>(w & 1u);
    const unsigned int w_off = w * static_cast<unsigned int>(Q_PER_WAVE);
    const unsigned int w_rows = min(static_cast<unsigned int>(Q_PER_WAVE), n_rows - w_off);
    const bool has_next = (w + 1u) < n_waves;
    if (has_next) {
      issue_q_wave((w + 1u) * static_cast<unsigned int>(Q_PER_WAVE), cur_buf ^ 1);
    }

    float acc[8][4] = {};
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      unsigned int a0, a1, a2, a3;
      ptx_ldmatrix_x4(
          a0, a1, a2, a3,
          &sQ[cur_buf][nc_swiz128b(q_ld_r, q_ld_c16_base + kt * 2)]);
      const int kc16 = k_ld_c16_base + kt * 2;
#pragma unroll
      for (int kb = 0; kb < 4; ++kb) {
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4(
            b0, b1, b2, b3,
            &sK[nc_swiz128b(k_n_base + kb * 16 + k_ld_r0, kc16)]);
        nc_mma_m16n8k32_e4m3_v(
            acc[kb * 2][0], acc[kb * 2][1], acc[kb * 2][2], acc[kb * 2][3],
            a0, a1, a2, a3, b0, b1);
        nc_mma_m16n8k32_e4m3_v(
            acc[kb * 2 + 1][0], acc[kb * 2 + 1][1], acc[kb * 2 + 1][2], acc[kb * 2 + 1][3],
            a0, a1, a2, a3, b2, b3);
      }
    }

    const unsigned int gq0 = q0 + w_off + q_in_w0;
    const unsigned int gq1 = q0 + w_off + q_in_w1;
    const bool ok_q0 = (q_in_w0 < w_rows);
    const bool ok_q1 = (q_in_w1 < w_rows);
    const float wt0 = ok_q0
        ? (nc_dsa_read_weight<W_F32>(
               weights, static_cast<size_t>(gq0) * static_cast<size_t>(w_row_stride) + h0) *
           scale)
        : 0.0f;
    const float wt1 = ok_q1
        ? (nc_dsa_read_weight<W_F32>(
               weights, static_cast<size_t>(gq1) * static_cast<size_t>(w_row_stride) + h1) *
           scale)
        : 0.0f;
    const float sq0 = sQs[cur_buf][row0_in_wave];
    const float sq1 = sQs[cur_buf][row1_in_wave];

    unsigned int nk0 = 0u;
    if (ok_q0) {
      const int qp = __ldg(q_positions + gq0);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) nk0 = min(nk, k_end);
      }
    }
    unsigned int nk1 = 0u;
    if (ok_q1) {
      const int qp = __ldg(q_positions + gq1);
      if (qp >= 0) {
        const unsigned int nk = min(static_cast<unsigned int>(qp) + 1u, max_keys);
        if (nk > topk) nk1 = min(nk, k_end);
      }
    }

    float* dst0 = scores +
        static_cast<size_t>(r_local0 + w_off + q_in_w0) *
            static_cast<size_t>(score_stride);
    float* dst1 = scores +
        static_cast<size_t>(r_local0 + w_off + q_in_w1) *
            static_cast<size_t>(score_stride);

    const bool is_leader = (group_id & (H_IDX - 1)) == 0;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const int k_col0 = k_n_base + nt * 8 + 2 * tid_in_grp;
      const float sk0 = sKs[k_col0];
      const float sk1 = sKs[k_col0 + 1];
      float v00 = wt0 * (fmaxf(acc[nt][0], 0.0f) * sq0 * sk0);
      float v01 = wt0 * (fmaxf(acc[nt][1], 0.0f) * sq0 * sk1);
      float v10 = wt1 * (fmaxf(acc[nt][2], 0.0f) * sq1 * sk0);
      float v11 = wt1 * (fmaxf(acc[nt][3], 0.0f) * sq1 * sk1);
      if constexpr (H_IDX == 16) {
        v00 += v10;
        v01 += v11;
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 4);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 4);
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 8);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 8);
        v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
        v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
      } else {
        if constexpr (H_IDX >= 2) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 4);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 4);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 4);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 4);
        }
        if constexpr (H_IDX >= 4) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 8);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 8);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 8);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 8);
        }
        if constexpr (H_IDX >= 8) {
          v00 += __shfl_xor_sync(0xFFFFFFFFu, v00, 16);
          v01 += __shfl_xor_sync(0xFFFFFFFFu, v01, 16);
          v10 += __shfl_xor_sync(0xFFFFFFFFu, v10, 16);
          v11 += __shfl_xor_sync(0xFFFFFFFFu, v11, 16);
        }
      }
      if (is_leader) {
        const unsigned int c_local = col_local_base + static_cast<unsigned int>(nt * 8);
        const unsigned int c_global = k_offset + c_local;
        if (nk0 > 0u) {
          if (c_global + 1u < nk0) {
            *reinterpret_cast<float2*>(dst0 + c_local) = make_float2(v00, v01);
          } else if (c_global < nk0) {
            dst0[c_local] = v00;
          }
        }
        if constexpr (H_IDX < 16) {
          if (nk1 > 0u) {
            if (c_global + 1u < nk1) {
              *reinterpret_cast<float2*>(dst1 + c_local) = make_float2(v10, v11);
            } else if (c_global < nk1) {
              dst1[c_local] = v10;
            }
          }
        }
      }
    }

    if (has_next) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }
#else
  (void)q_fp8;
  (void)q_fp8_scales;
  (void)sQ;
  (void)sKs;
  (void)sQs;
  (void)Q_PER_WARP;
  (void)Q_PER_WAVE;
#endif
}
)cuda"
R"cuda(
// ============================================================================
// Kernels 6 & 7: Signed-Float 3-Pass 11-Bit Radix GPU Top-K (1-Stage & Stage 1)
//   Exact order-preserving IEEE-754 bijection (11 + 11 + 10 bits):
//     NaN -> 0, -0.0f -> +0.0f, earliest key ID wins ties,
//     output strictly ascending by key index, padded with -1 when nb < topk.
// ============================================================================
constexpr unsigned int kNcRadixBits = 11u;
constexpr unsigned int kNcRadixBins = 1u << kNcRadixBits;                      // 2048
constexpr unsigned int kNcRadixCandidates = 5888u;
constexpr unsigned int kNcRadixSharedWords = kNcRadixBins + kNcRadixCandidates;// 7936 (31 KiB)
constexpr unsigned int kNcScatterTgMaxWords = kNcRadixSharedWords / 2u;        // 3968 (126,976 keys)
constexpr unsigned int kNcPass1RegCacheElems = 20u;

__device__ __forceinline__ unsigned int nc_float_to_ordered_u32(float v) {
  if (isnan(v)) {
    return 0u;
  }
  if (v == 0.0f) {
    return 0x80000000u;
  }
  const unsigned int u = __float_as_uint(v);
  const unsigned int mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

__device__ __forceinline__ unsigned int nc_warp_incl_sum_u32(
    unsigned int x, unsigned int lane) {
#pragma unroll
  for (unsigned int d = 1u; d < 32u; d <<= 1u) {
    const unsigned int up = __shfl_up_sync(0xFFFFFFFFu, x, d);
    if (lane >= d) x += up;
  }
  return x;
}

__device__ __forceinline__ void nc_radix11_hist_add_warp(
    unsigned int* hist, bool active, unsigned int bin, unsigned int lane) {
  unsigned int rem = __ballot_sync(0xFFFFFFFFu, active);
#pragma unroll
  for (int peel = 0; peel < 5 && rem != 0u; ++peel) {
    const unsigned int leader = static_cast<unsigned int>(__ffs(static_cast<int>(rem)) - 1);
    const unsigned int leader_bin = __shfl_sync(0xFFFFFFFFu, bin, static_cast<int>(leader));
    const bool hit = active && (bin == leader_bin);
    const unsigned int h_mask = __ballot_sync(0xFFFFFFFFu, hit);
    if (lane == leader) {
      atomicAdd(&hist[leader_bin], static_cast<unsigned int>(__popc(h_mask)));
    }
    if (hit) {
      active = false;
    }
    rem &= ~h_mask;
  }
  if (active) {
    atomicAdd(&hist[bin], 1u);
  }
}

struct NcRadix11Shared {
  unsigned int scratch[kNcRadixSharedWords];
  unsigned int cand_count;
  unsigned int total_active;
  unsigned int warp_counts_a[32];
  unsigned int warp_counts_b[32];
  unsigned int thresh_meta[3];
};

__device__ __forceinline__ bool nc_dsa_is_res(
    unsigned int k,
    const unsigned int* __restrict__ res_bits,
    unsigned int res_words,
    unsigned int b_shift) {
  const unsigned int blk = k >> b_shift;
  const unsigned int w = blk >> 5u;
  return (w < res_words) &&
         (((__ldg(res_bits + w) >> (blk & 31u)) & 1u) != 0u);
}

template <int MODE>
__device__ __forceinline__ unsigned int nc_load_ordered_score_mode(
    const float* __restrict__ s,
    unsigned int b,
    unsigned int global_id,
    float delta,
    const unsigned int* __restrict__ res_bits,
    unsigned int res_words,
    unsigned int b_shift) {
  float v = __ldg(s + b);
  if constexpr (MODE == 2) {
    if (delta > 0.0f && isfinite(v) &&
        nc_dsa_is_res(global_id, res_bits, res_words, b_shift)) {
      v += delta;
    }
  }
  return nc_float_to_ordered_u32(v);
}

// MODE: 0 = standard all-tokens, 1 = resident-only filter, 2 = residency bonus (+delta).
template <bool EMIT_SCORES, bool CACHE_PASS1, int MODE>
__device__ __forceinline__ void nc_radix11_select_contiguous_mode_impl(
    const float* __restrict__ s,
    unsigned int nb,
    unsigned int base_id,
    unsigned int topk,
    unsigned int tg_threads,
    int* __restrict__ out_ids,
    unsigned int* __restrict__ out_sc,
    const unsigned int* __restrict__ res_bits,
    unsigned int res_words,
    unsigned int b_shift,
    float delta,
    NcRadix11Shared& sh,
    unsigned int tid,
    unsigned int lane,
    unsigned int warp) {
  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (nb + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  const unsigned int w0 = min(warp * per, num_words);
  const unsigned int w1 = min(w0 + per, num_words);
  const unsigned int n_words = w1 - w0;

  unsigned int* hist = &sh.scratch[0];
  unsigned int* candidates = &sh.scratch[kNcRadixBins];

  unsigned int prefix = 0u;
  unsigned int prefix_mask = 0u;
  unsigned int wanted = topk;
  bool all = false;
  bool gathered = false;
  [[maybe_unused]] unsigned int pass1_keys[CACHE_PASS1 ? kNcPass1RegCacheElems : 1u];
  [[maybe_unused]] unsigned int pass1_valid_mask = 0u;

  for (int high = 31; high >= 0 && !all; high -= static_cast<int>(kNcRadixBits)) {
    const unsigned int width = min(kNcRadixBits, static_cast<unsigned int>(high) + 1u);
    const unsigned int shift = static_cast<unsigned int>(high) + 1u - width;
    const unsigned int bins = 1u << width;
    const unsigned int bin_mask = bins - 1u;

    for (unsigned int i = tid; i < bins; i += tg_threads) {
      hist[i] = 0u;
    }
    __syncthreads();

    if (gathered) {
      const unsigned int count = sh.cand_count;
      for (unsigned int base = 0u; base < count; base += tg_threads) {
        const unsigned int idx = base + tid;
        const bool in_range = idx < count;
        const unsigned int v = in_range ? candidates[idx] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else if constexpr (CACHE_PASS1) {
      if (high == 31) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const unsigned int b = ((w0 + wi) << 5u) + lane;
          bool in_range = b < nb;
          if constexpr (MODE == 1) {
            in_range = in_range && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
            if (in_range) {
              pass1_valid_mask |= (1u << wi);
            }
          }
          const unsigned int v = in_range
              ? nc_load_ordered_score_mode<MODE>(
                    s, b, base_id + b, delta, res_bits, res_words, b_shift)
              : 0u;
          pass1_keys[wi] = v;
          nc_radix11_hist_add_warp(hist, in_range, (v >> shift) & bin_mask, lane);
        }
      } else {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const unsigned int b = ((w0 + wi) << 5u) + lane;
          const bool in_range = (MODE == 1)
              ? (((pass1_valid_mask >> wi) & 1u) != 0u)
              : (b < nb);
          const unsigned int v = in_range ? pass1_keys[wi] : 0u;
          const bool active = in_range && ((v & prefix_mask) == prefix);
          nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
        }
      }
    } else {
      for (unsigned int wi = 0u; wi < n_words; ++wi) {
        const unsigned int b = ((w0 + wi) << 5u) + lane;
        bool in_range = b < nb;
        if constexpr (MODE == 1) {
          in_range = in_range && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
        }
        const unsigned int v = in_range
            ? nc_load_ordered_score_mode<MODE>(
                  s, b, base_id + b, delta, res_bits, res_words, b_shift)
            : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    __syncthreads();

    const unsigned int run_len = (bins + tg_threads - 1u) / tg_threads;
    unsigned int local = 0u;
    for (unsigned int j = 0u; j < run_len; ++j) {
      const unsigned int below = tid * run_len + j;
      if (below < bins) {
        local += hist[bins - 1u - below];
      }
    }
    const unsigned int inclusive = nc_warp_incl_sum_u32(local, lane);
    if (lane == 31u) {
      sh.warp_counts_a[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0u) {
      const unsigned int c = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
      const unsigned int incl_w = nc_warp_incl_sum_u32(c, lane);
      if (lane < num_warps) {
        sh.warp_counts_a[lane] = incl_w - c;
      }
      if constexpr (MODE == 1) {
        if (high == 31 && lane == num_warps - 1u) {
          sh.total_active = incl_w;
        }
      }
    }
    __syncthreads();

    if constexpr (MODE == 1) {
      if (high == 31 && sh.total_active <= topk) {
        const unsigned int total_res = sh.total_active;
        unsigned int w_cnt = 0u;
        if constexpr (CACHE_PASS1) {
#pragma unroll
          for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
            if (wi >= n_words) break;
            const bool valid = ((pass1_valid_mask >> wi) & 1u) != 0u;
            w_cnt += static_cast<unsigned int>(__popc(__ballot_sync(0xFFFFFFFFu, valid)));
          }
        } else {
          for (unsigned int wi = 0u; wi < n_words; ++wi) {
            const unsigned int b = ((w0 + wi) << 5u) + lane;
            const bool valid =
                (b < nb) && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
            w_cnt += static_cast<unsigned int>(__popc(__ballot_sync(0xFFFFFFFFu, valid)));
          }
        }
        if (lane == 0u) {
          sh.warp_counts_a[warp] = w_cnt;
        }
        __syncthreads();
        if (warp == 0u) {
          const unsigned int c = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
          const unsigned int exc = nc_warp_incl_sum_u32(c, lane) - c;
          if (lane < num_warps) {
            sh.warp_counts_a[lane] = exc;
          }
        }
        __syncthreads();
        unsigned int out_pos = sh.warp_counts_a[warp];
        if constexpr (CACHE_PASS1) {
#pragma unroll
          for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
            if (wi >= n_words) break;
            const unsigned int b = ((w0 + wi) << 5u) + lane;
            const bool valid = ((pass1_valid_mask >> wi) & 1u) != 0u;
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
              const unsigned int dst_idx =
                  out_pos + static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
              if (dst_idx < topk) {
                out_ids[dst_idx] = static_cast<int>(base_id + b);
                if constexpr (EMIT_SCORES) {
                  out_sc[dst_idx] = pass1_keys[wi];
                }
              }
            }
            out_pos += static_cast<unsigned int>(__popc(mask));
          }
        } else {
          for (unsigned int wi = 0u; wi < n_words; ++wi) {
            const unsigned int b = ((w0 + wi) << 5u) + lane;
            const bool valid =
                (b < nb) && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
            const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
            if (valid) {
              const unsigned int dst_idx =
                  out_pos + static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
              if (dst_idx < topk) {
                out_ids[dst_idx] = static_cast<int>(base_id + b);
                if constexpr (EMIT_SCORES) {
                  out_sc[dst_idx] = nc_float_to_ordered_u32(__ldg(s + b));
                }
              }
            }
            out_pos += static_cast<unsigned int>(__popc(mask));
          }
        }
        for (unsigned int i = total_res + tid; i < topk; i += tg_threads) {
          out_ids[i] = -1;
          if constexpr (EMIT_SCORES) {
            out_sc[i] = 0u;
          }
        }
        return;
      }
    }
)cuda"
R"cuda(
    unsigned int above = (inclusive - local) + sh.warp_counts_a[warp];
    if (above < wanted && above + local >= wanted) {
      for (unsigned int j = 0u; j < run_len; ++j) {
        const unsigned int below = tid * run_len + j;
        if (below < bins) {
          const unsigned int c = hist[bins - 1u - below];
          if (above + c >= wanted) {
            sh.thresh_meta[0] = bins - 1u - below;
            sh.thresh_meta[1] = wanted - above;
            sh.thresh_meta[2] = (c == wanted - above) ? 1u : 0u;
            break;
          }
          above += c;
        }
      }
    }
    __syncthreads();

    const unsigned int t_bin = sh.thresh_meta[0];
    prefix |= t_bin << shift;
    prefix_mask |= bin_mask << shift;
    wanted = sh.thresh_meta[1];
    all = sh.thresh_meta[2] != 0u;

    if (!gathered && !all && shift > 0u && hist[t_bin] <= kNcRadixCandidates) {
      if (tid == 0u) {
        sh.cand_count = 0u;
      }
      __syncthreads();
      if constexpr (CACHE_PASS1) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const unsigned int b = ((w0 + wi) << 5u) + lane;
          const bool in_range = (MODE == 1)
              ? (((pass1_valid_mask >> wi) & 1u) != 0u)
              : (b < nb);
          const unsigned int v = in_range ? pass1_keys[wi] : 0u;
          const bool match = in_range && ((v & prefix_mask) == prefix);
          const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
          if (m_mask != 0u) {
            const unsigned int leader =
                static_cast<unsigned int>(__ffs(static_cast<int>(m_mask)) - 1);
            unsigned int w_pos = 0u;
            if (lane == leader) {
              w_pos = atomicAdd(&sh.cand_count, static_cast<unsigned int>(__popc(m_mask)));
            }
            w_pos = __shfl_sync(0xFFFFFFFFu, w_pos, static_cast<int>(leader));
            if (match) {
              const unsigned int pos =
                  w_pos + static_cast<unsigned int>(__popc(m_mask & ((1u << lane) - 1u)));
              if (pos < kNcRadixCandidates) {
                candidates[pos] = v;
              }
            }
          }
        }
      } else {
        for (unsigned int wi = 0u; wi < n_words; ++wi) {
          const unsigned int b = ((w0 + wi) << 5u) + lane;
          bool in_range = b < nb;
          if constexpr (MODE == 1) {
            in_range = in_range && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
          }
          const unsigned int v = in_range
              ? nc_load_ordered_score_mode<MODE>(
                    s, b, base_id + b, delta, res_bits, res_words, b_shift)
              : 0u;
          const bool match = in_range && ((v & prefix_mask) == prefix);
          const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
          if (m_mask != 0u) {
            const unsigned int leader =
                static_cast<unsigned int>(__ffs(static_cast<int>(m_mask)) - 1);
            unsigned int w_pos = 0u;
            if (lane == leader) {
              w_pos = atomicAdd(&sh.cand_count, static_cast<unsigned int>(__popc(m_mask)));
            }
            w_pos = __shfl_sync(0xFFFFFFFFu, w_pos, static_cast<int>(leader));
            if (match) {
              const unsigned int pos =
                  w_pos + static_cast<unsigned int>(__popc(m_mask & ((1u << lane) - 1u)));
              if (pos < kNcRadixCandidates) {
                candidates[pos] = v;
              }
            }
          }
        }
      }
      gathered = true;
    }
    __syncthreads();
  }
)cuda"
R"cuda(
  // Phase 2: Ascending scatter.
  unsigned int* tg_gt_masks = &sh.scratch[0];
  unsigned int* tg_eq_masks = &sh.scratch[kNcScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kNcScatterTgMaxWords);

  unsigned int w_gt = 0u;
  unsigned int w_eq = 0u;
  if constexpr (CACHE_PASS1) {
#pragma unroll
    for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
      if (wi >= n_words) break;
      const unsigned int b = ((w0 + wi) << 5u) + lane;
      const bool valid = (MODE == 1)
          ? (((pass1_valid_mask >> wi) & 1u) != 0u)
          : (b < nb);
      const unsigned int raw_v = valid ? pass1_keys[wi] : 0u;
      const unsigned int v = raw_v & prefix_mask;
      const bool is_gt = valid && (v > prefix);
      const bool is_eq = valid && (v == prefix);
      const unsigned int g_m = __ballot_sync(0xFFFFFFFFu, is_gt);
      const unsigned int e_m = __ballot_sync(0xFFFFFFFFu, is_eq);
      w_gt += static_cast<unsigned int>(__popc(g_m));
      w_eq += static_cast<unsigned int>(__popc(e_m));
      if (cache_scatter && lane == 0u) {
        tg_gt_masks[w0 + wi] = g_m;
        tg_eq_masks[w0 + wi] = e_m;
      }
    }
  } else {
    for (unsigned int wi = 0u; wi < n_words; ++wi) {
      const unsigned int b = ((w0 + wi) << 5u) + lane;
      bool valid = b < nb;
      if constexpr (MODE == 1) {
        valid = valid && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
      }
      const unsigned int raw_v = valid
          ? nc_load_ordered_score_mode<MODE>(
                s, b, base_id + b, delta, res_bits, res_words, b_shift)
          : 0u;
      const unsigned int v = raw_v & prefix_mask;
      const bool is_gt = valid && (v > prefix);
      const bool is_eq = valid && (v == prefix);
      const unsigned int g_m = __ballot_sync(0xFFFFFFFFu, is_gt);
      const unsigned int e_m = __ballot_sync(0xFFFFFFFFu, is_eq);
      w_gt += static_cast<unsigned int>(__popc(g_m));
      w_eq += static_cast<unsigned int>(__popc(e_m));
      if (cache_scatter && lane == 0u) {
        tg_gt_masks[w0 + wi] = g_m;
        tg_eq_masks[w0 + wi] = e_m;
      }
    }
  }
  if (lane == 0u) {
    sh.warp_counts_a[warp] = w_gt;
    sh.warp_counts_b[warp] = w_eq;
  }
  __syncthreads();
  if (warp == 0u) {
    const unsigned int ca = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
    const unsigned int cb = (lane < num_warps) ? sh.warp_counts_b[lane] : 0u;
    const unsigned int exc_a = nc_warp_incl_sum_u32(ca, lane) - ca;
    const unsigned int exc_b = nc_warp_incl_sum_u32(cb, lane) - cb;
    if (lane < num_warps) {
      sh.warp_counts_a[lane] = exc_a;
      sh.warp_counts_b[lane] = exc_b;
    }
  }
  __syncthreads();

  const unsigned int gt_before = sh.warp_counts_a[warp];
  const unsigned int eq_before = sh.warp_counts_b[warp];
  const unsigned int eq_taken_before = all ? eq_before : min(eq_before, wanted);
  unsigned int out_pos = gt_before + eq_taken_before;
  unsigned int eq_seen = eq_before;

  if constexpr (EMIT_SCORES && CACHE_PASS1) {
#pragma unroll
    for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
      if (wi >= n_words) break;
      const unsigned int b = ((w0 + wi) << 5u) + lane;
      const unsigned int g_m = tg_gt_masks[w0 + wi];
      const unsigned int eq_mask = tg_eq_masks[w0 + wi];
      const bool is_gt = ((g_m >> lane) & 1u) != 0u;
      const bool is_eq = ((eq_mask >> lane) & 1u) != 0u;
      const unsigned int eq_rank =
          static_cast<unsigned int>(__popc(eq_mask & ((1u << lane) - 1u)));
      const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
      const unsigned int take_mask = __ballot_sync(0xFFFFFFFFu, take);
      if (take) {
        const unsigned int dst_idx =
            out_pos + static_cast<unsigned int>(__popc(take_mask & ((1u << lane) - 1u)));
        if (dst_idx < topk) {
          out_ids[dst_idx] = static_cast<int>(base_id + b);
          out_sc[dst_idx] = pass1_keys[wi];
        }
      }
      out_pos += static_cast<unsigned int>(__popc(take_mask));
      eq_seen += static_cast<unsigned int>(__popc(eq_mask));
    }
  } else {
    for (unsigned int wi = 0u; wi < n_words; ++wi) {
      const unsigned int b = ((w0 + wi) << 5u) + lane;
      bool is_gt;
      bool is_eq;
      unsigned int eq_mask;
      unsigned int cached_ord = 0u;
      if (cache_scatter) {
        const unsigned int g_m = tg_gt_masks[w0 + wi];
        eq_mask = tg_eq_masks[w0 + wi];
        is_gt = ((g_m >> lane) & 1u) != 0u;
        is_eq = ((eq_mask >> lane) & 1u) != 0u;
      } else {
        bool valid = b < nb;
        if constexpr (MODE == 1) {
          valid = valid && nc_dsa_is_res(base_id + b, res_bits, res_words, b_shift);
        }
        cached_ord = valid
            ? nc_load_ordered_score_mode<MODE>(
                  s, b, base_id + b, delta, res_bits, res_words, b_shift)
            : 0u;
        const unsigned int v = cached_ord & prefix_mask;
        is_gt = valid && (v > prefix);
        is_eq = valid && (v == prefix);
        eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
      }
      const unsigned int eq_rank =
          static_cast<unsigned int>(__popc(eq_mask & ((1u << lane) - 1u)));
      const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
      const unsigned int take_mask = __ballot_sync(0xFFFFFFFFu, take);
      if (take) {
        const unsigned int dst_idx =
            out_pos + static_cast<unsigned int>(__popc(take_mask & ((1u << lane) - 1u)));
        if (dst_idx < topk) {
          out_ids[dst_idx] = static_cast<int>(base_id + b);
          if constexpr (EMIT_SCORES) {
            out_sc[dst_idx] = cache_scatter
                ? nc_load_ordered_score_mode<MODE>(
                      s, b, base_id + b, delta, res_bits, res_words, b_shift)
                : cached_ord;
          }
        }
      }
      out_pos += static_cast<unsigned int>(__popc(take_mask));
      eq_seen += static_cast<unsigned int>(__popc(eq_mask));
    }
  }
}

template <bool EMIT_SCORES, int MODE>
__device__ __forceinline__ void nc_radix11_select_contiguous_mode(
    const float* __restrict__ s,
    unsigned int nb,
    unsigned int base_id,
    unsigned int topk,
    unsigned int tg_threads,
    int* __restrict__ out_ids,
    unsigned int* __restrict__ out_sc,
    const unsigned int* __restrict__ res_bits,
    unsigned int res_words,
    unsigned int b_shift,
    float delta,
    NcRadix11Shared& sh,
    unsigned int tid,
    unsigned int lane,
    unsigned int warp) {
  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (nb + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  if (per <= kNcPass1RegCacheElems) {
    nc_radix11_select_contiguous_mode_impl<EMIT_SCORES, true, MODE>(
        s, nb, base_id, topk, tg_threads, out_ids, out_sc, res_bits, res_words,
        b_shift, delta, sh, tid, lane, warp);
  } else {
    nc_radix11_select_contiguous_mode_impl<EMIT_SCORES, false, MODE>(
        s, nb, base_id, topk, tg_threads, out_ids, out_sc, res_bits, res_words,
        b_shift, delta, sh, tid, lane, warp);
  }
}

template <bool EMIT_SCORES>
__device__ __forceinline__ void nc_radix11_select_contiguous(
    const float* __restrict__ s,
    unsigned int nb,
    unsigned int base_id,
    unsigned int topk,
    unsigned int tg_threads,
    int* __restrict__ out_ids,
    unsigned int* __restrict__ out_sc,
    NcRadix11Shared& sh,
    unsigned int tid,
    unsigned int lane,
    unsigned int warp) {
  nc_radix11_select_contiguous_mode<EMIT_SCORES, 0>(
      s, nb, base_id, topk, tg_threads, out_ids, out_sc, nullptr, 0u, 0u, 0.0f,
      sh, tid, lane, warp);
}

)cuda"
R"cuda(
__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    int* __restrict__ out_topk,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  int* out_row = out_topk + static_cast<size_t>(q) * static_cast<size_t>(topk);

  if (nb <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? static_cast<int>(i) : -1;
    }
    return;
  }
  const float* s = scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);
  nc_radix11_select_contiguous<false>(
      s, nb, 0u, topk, tg_threads, out_row, nullptr, sh, tid, tid & 31u, tid >> 5u);
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_part_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    int* __restrict__ cand_ids,
    unsigned int* __restrict__ cand_scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int num_parts,
    unsigned int fixed_part_idx,
    unsigned int fixed_k_lo,
    unsigned int fixed_k_hi) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  const bool fixed_mode = (fixed_part_idx != 0xFFFFFFFFu);
  const unsigned int part = fixed_mode ? fixed_part_idx : blockIdx.y;
  if (r_local >= total_q || part >= num_parts) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  if (nb <= topk) {
    return;
  }

  unsigned int lo = 0u;
  unsigned int hi = 0u;
  const float* s_row =
      scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);
  if (fixed_mode) {
    lo = min(fixed_k_lo, nb);
    hi = min(fixed_k_hi, nb);
  } else {
    const unsigned int chunk = (nb + num_parts - 1u) / num_parts;
    lo = min(part * chunk, nb);
    hi = min(lo + chunk, nb);
    s_row += lo;
  }
  const unsigned int chunk_len = hi - lo;

  const size_t out_base =
      (static_cast<size_t>(r_local) * static_cast<size_t>(num_parts) +
       static_cast<size_t>(part)) *
      static_cast<size_t>(topk);
  int* out_ids = cand_ids + out_base;
  unsigned int* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len) {
        out_ids[i] = static_cast<int>(lo + i);
        out_sc[i] = nc_float_to_ordered_u32(__ldg(s_row + i));
      } else {
        out_ids[i] = -1;
        out_sc[i] = 0u;
      }
    }
    return;
  }

  nc_radix11_select_contiguous<true>(
      s_row, chunk_len, lo, topk, tg_threads, out_ids, out_sc, sh,
      tid, tid & 31u, tid >> 5u);
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 8: Stage-2 Merge Signed-Float 11-Bit Radix Top-K
//   Reads pre-ordered uint32_t scores directly from `cand_scores` with strict
//   `cand_ids >= 0` gating across all passes, compaction, and scatter
//   -> 100% bit-exact parity with 1-stage `nc_dsa_indexer_select_radix11_cuda`.
// Grid: (total_q, 1, 1), Block: (tg_threads, 1, 1)
// ============================================================================
template <bool CACHE_PASS1>
__device__ __forceinline__ void nc_radix11_merge_impl(
    const int* __restrict__ cand_ids_row,
    const unsigned int* __restrict__ cand_scores_row,
    int* __restrict__ out_row,
    unsigned int total_cands,
    unsigned int topk,
    unsigned int tg_threads,
    NcRadix11Shared& sh,
    unsigned int tid,
    unsigned int lane,
    unsigned int warp) {
  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (total_cands + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  const unsigned int w0 = min(warp * per, num_words);
  const unsigned int w1 = min(w0 + per, num_words);
  const unsigned int n_words = w1 - w0;

  unsigned int* hist = &sh.scratch[0];
  unsigned int* candidates = &sh.scratch[kNcRadixBins];

  unsigned int prefix = 0u;
  unsigned int prefix_mask = 0u;
  unsigned int wanted = topk;
  bool all = false;
  bool gathered = false;
  [[maybe_unused]] unsigned int pass1_keys[CACHE_PASS1 ? kNcPass1RegCacheElems : 1u];
  [[maybe_unused]] unsigned int pass1_valid_mask = 0u;

  for (int high = 31; high >= 0 && !all; high -= static_cast<int>(kNcRadixBits)) {
    const unsigned int width = min(kNcRadixBits, static_cast<unsigned int>(high) + 1u);
    const unsigned int shift = static_cast<unsigned int>(high) + 1u - width;
    const unsigned int bins = 1u << width;
    const unsigned int bin_mask = bins - 1u;

    for (unsigned int i = tid; i < bins; i += tg_threads) {
      hist[i] = 0u;
    }
    __syncthreads();

    if (gathered) {
      const unsigned int count = sh.cand_count;
      for (unsigned int base = 0u; base < count; base += tg_threads) {
        const unsigned int idx = base + tid;
        const bool in_range = idx < count;
        const unsigned int v = in_range ? candidates[idx] : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
      }
    } else if constexpr (CACHE_PASS1) {
      if (high == 31) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const unsigned int idx = ((w0 + wi) << 5u) + lane;
          const bool in_range = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
          const unsigned int v = in_range ? __ldg(cand_scores_row + idx) : 0u;
          pass1_keys[wi] = v;
          if (in_range) {
            pass1_valid_mask |= (1u << wi);
          }
          nc_radix11_hist_add_warp(hist, in_range, (v >> shift) & bin_mask, lane);
        }
      } else {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
          const unsigned int v = in_range ? pass1_keys[wi] : 0u;
          const bool active = in_range && ((v & prefix_mask) == prefix);
          nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
        }
      }
    } else {
      for (unsigned int wi = 0u; wi < n_words; ++wi) {
        const unsigned int idx = ((w0 + wi) << 5u) + lane;
        const bool in_range = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
        const unsigned int v = in_range ? __ldg(cand_scores_row + idx) : 0u;
        const bool active = in_range && ((v & prefix_mask) == prefix);
        nc_radix11_hist_add_warp(hist, active, (v >> shift) & bin_mask, lane);
      }
    }
    __syncthreads();

    const unsigned int run_len = (bins + tg_threads - 1u) / tg_threads;
    unsigned int local = 0u;
    for (unsigned int j = 0u; j < run_len; ++j) {
      const unsigned int below = tid * run_len + j;
      if (below < bins) {
        local += hist[bins - 1u - below];
      }
    }
    const unsigned int inclusive = nc_warp_incl_sum_u32(local, lane);
    if (lane == 31u) {
      sh.warp_counts_a[warp] = inclusive;
    }
    __syncthreads();
    if (warp == 0u) {
      const unsigned int c = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
      const unsigned int incl_w = nc_warp_incl_sum_u32(c, lane);
      if (lane < num_warps) {
        sh.warp_counts_a[lane] = incl_w - c;
      }
      if (high == 31 && lane == num_warps - 1u) {
        sh.total_active = incl_w;
      }
    }
    __syncthreads();

    if (high == 31 && sh.total_active <= topk) {
      const unsigned int total_valid = sh.total_active;
      unsigned int w_cnt = 0u;
      if constexpr (CACHE_PASS1) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const bool valid = ((pass1_valid_mask >> wi) & 1u) != 0u;
          w_cnt += static_cast<unsigned int>(__popc(__ballot_sync(0xFFFFFFFFu, valid)));
        }
      } else {
        for (unsigned int wi = 0u; wi < n_words; ++wi) {
          const unsigned int idx = ((w0 + wi) << 5u) + lane;
          const bool valid = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
          w_cnt += static_cast<unsigned int>(__popc(__ballot_sync(0xFFFFFFFFu, valid)));
        }
      }
      if (lane == 0u) {
        sh.warp_counts_a[warp] = w_cnt;
      }
      __syncthreads();
      if (warp == 0u) {
        const unsigned int c = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
        const unsigned int exc = nc_warp_incl_sum_u32(c, lane) - c;
        if (lane < num_warps) {
          sh.warp_counts_a[lane] = exc;
        }
      }
      __syncthreads();
      unsigned int out_pos = sh.warp_counts_a[warp];
      if constexpr (CACHE_PASS1) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const unsigned int idx = ((w0 + wi) << 5u) + lane;
          const bool valid = ((pass1_valid_mask >> wi) & 1u) != 0u;
          const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
          if (valid) {
            const unsigned int dst_idx =
                out_pos + static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
            if (dst_idx < topk) {
              out_row[dst_idx] = __ldg(cand_ids_row + idx);
            }
          }
          out_pos += static_cast<unsigned int>(__popc(mask));
        }
      } else {
        for (unsigned int wi = 0u; wi < n_words; ++wi) {
          const unsigned int idx = ((w0 + wi) << 5u) + lane;
          const bool valid = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
          const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
          if (valid) {
            const unsigned int dst_idx =
                out_pos + static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
            if (dst_idx < topk) {
              out_row[dst_idx] = __ldg(cand_ids_row + idx);
            }
          }
          out_pos += static_cast<unsigned int>(__popc(mask));
        }
      }
      for (unsigned int i = total_valid + tid; i < topk; i += tg_threads) {
        out_row[i] = -1;
      }
      return;
    }

    unsigned int above = (inclusive - local) + sh.warp_counts_a[warp];
    if (above < wanted && above + local >= wanted) {
      for (unsigned int j = 0u; j < run_len; ++j) {
        const unsigned int below = tid * run_len + j;
        if (below < bins) {
          const unsigned int c = hist[bins - 1u - below];
          if (above + c >= wanted) {
            sh.thresh_meta[0] = bins - 1u - below;
            sh.thresh_meta[1] = wanted - above;
            sh.thresh_meta[2] = (c == wanted - above) ? 1u : 0u;
            break;
          }
          above += c;
        }
      }
    }
    __syncthreads();

    const unsigned int t_bin = sh.thresh_meta[0];
    prefix |= t_bin << shift;
    prefix_mask |= bin_mask << shift;
    wanted = sh.thresh_meta[1];
    all = sh.thresh_meta[2] != 0u;

    if (!gathered && !all && shift > 0u && hist[t_bin] <= kNcRadixCandidates) {
      if (tid == 0u) {
        sh.cand_count = 0u;
      }
      __syncthreads();
      if constexpr (CACHE_PASS1) {
#pragma unroll
        for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
          if (wi >= n_words) break;
          const bool in_range = ((pass1_valid_mask >> wi) & 1u) != 0u;
          const unsigned int v = in_range ? pass1_keys[wi] : 0u;
          const bool match = in_range && ((v & prefix_mask) == prefix);
          const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
          if (m_mask != 0u) {
            const unsigned int leader =
                static_cast<unsigned int>(__ffs(static_cast<int>(m_mask)) - 1);
            unsigned int w_pos = 0u;
            if (lane == leader) {
              w_pos = atomicAdd(&sh.cand_count, static_cast<unsigned int>(__popc(m_mask)));
            }
            w_pos = __shfl_sync(0xFFFFFFFFu, w_pos, static_cast<int>(leader));
            if (match) {
              const unsigned int pos =
                  w_pos + static_cast<unsigned int>(__popc(m_mask & ((1u << lane) - 1u)));
              if (pos < kNcRadixCandidates) {
                candidates[pos] = v;
              }
            }
          }
        }
      } else {
        for (unsigned int wi = 0u; wi < n_words; ++wi) {
          const unsigned int idx = ((w0 + wi) << 5u) + lane;
          const bool in_range = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
          const unsigned int v = in_range ? __ldg(cand_scores_row + idx) : 0u;
          const bool match = in_range && ((v & prefix_mask) == prefix);
          const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
          if (m_mask != 0u) {
            const unsigned int leader =
                static_cast<unsigned int>(__ffs(static_cast<int>(m_mask)) - 1);
            unsigned int w_pos = 0u;
            if (lane == leader) {
              w_pos = atomicAdd(&sh.cand_count, static_cast<unsigned int>(__popc(m_mask)));
            }
            w_pos = __shfl_sync(0xFFFFFFFFu, w_pos, static_cast<int>(leader));
            if (match) {
              const unsigned int pos =
                  w_pos + static_cast<unsigned int>(__popc(m_mask & ((1u << lane) - 1u)));
              if (pos < kNcRadixCandidates) {
                candidates[pos] = v;
              }
            }
          }
        }
      }
      gathered = true;
    }
    __syncthreads();
  }

  // Phase 2: Ascending scatter over [0..total_cands).
)cuda"
R"cuda(
  unsigned int* tg_gt_masks = &sh.scratch[0];
  unsigned int* tg_eq_masks = &sh.scratch[kNcScatterTgMaxWords];
  const bool cache_scatter = (num_words <= kNcScatterTgMaxWords);

  unsigned int w_gt = 0u;
  unsigned int w_eq = 0u;
  if constexpr (CACHE_PASS1) {
#pragma unroll
    for (unsigned int wi = 0u; wi < kNcPass1RegCacheElems; ++wi) {
      if (wi >= n_words) break;
      const bool valid = ((pass1_valid_mask >> wi) & 1u) != 0u;
      const unsigned int raw_v = valid ? pass1_keys[wi] : 0u;
      const unsigned int v = raw_v & prefix_mask;
      const bool is_gt = valid && (v > prefix);
      const bool is_eq = valid && (v == prefix);
      const unsigned int g_m = __ballot_sync(0xFFFFFFFFu, is_gt);
      const unsigned int e_m = __ballot_sync(0xFFFFFFFFu, is_eq);
      w_gt += static_cast<unsigned int>(__popc(g_m));
      w_eq += static_cast<unsigned int>(__popc(e_m));
      if (cache_scatter && lane == 0u) {
        tg_gt_masks[w0 + wi] = g_m;
        tg_eq_masks[w0 + wi] = e_m;
      }
    }
  } else {
    for (unsigned int wi = 0u; wi < n_words; ++wi) {
      const unsigned int idx = ((w0 + wi) << 5u) + lane;
      const bool valid = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
      const unsigned int raw_v = valid ? __ldg(cand_scores_row + idx) : 0u;
      const unsigned int v = raw_v & prefix_mask;
      const bool is_gt = valid && (v > prefix);
      const bool is_eq = valid && (v == prefix);
      const unsigned int g_m = __ballot_sync(0xFFFFFFFFu, is_gt);
      const unsigned int e_m = __ballot_sync(0xFFFFFFFFu, is_eq);
      w_gt += static_cast<unsigned int>(__popc(g_m));
      w_eq += static_cast<unsigned int>(__popc(e_m));
      if (cache_scatter && lane == 0u) {
        tg_gt_masks[w0 + wi] = g_m;
        tg_eq_masks[w0 + wi] = e_m;
      }
    }
  }
  if (lane == 0u) {
    sh.warp_counts_a[warp] = w_gt;
    sh.warp_counts_b[warp] = w_eq;
  }
  __syncthreads();
  if (warp == 0u) {
    const unsigned int ca = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
    const unsigned int cb = (lane < num_warps) ? sh.warp_counts_b[lane] : 0u;
    const unsigned int exc_a = nc_warp_incl_sum_u32(ca, lane) - ca;
    const unsigned int exc_b = nc_warp_incl_sum_u32(cb, lane) - cb;
    if (lane < num_warps) {
      sh.warp_counts_a[lane] = exc_a;
      sh.warp_counts_b[lane] = exc_b;
    }
  }
  __syncthreads();

  const unsigned int gt_before = sh.warp_counts_a[warp];
  const unsigned int eq_before = sh.warp_counts_b[warp];
  const unsigned int eq_taken_before = all ? eq_before : min(eq_before, wanted);
  unsigned int out_pos = gt_before + eq_taken_before;
  unsigned int eq_seen = eq_before;

  for (unsigned int wi = 0u; wi < n_words; ++wi) {
    const unsigned int idx = ((w0 + wi) << 5u) + lane;
    bool is_gt;
    bool is_eq;
    unsigned int eq_mask;
    if (cache_scatter) {
      const unsigned int g_m = tg_gt_masks[w0 + wi];
      eq_mask = tg_eq_masks[w0 + wi];
      is_gt = ((g_m >> lane) & 1u) != 0u;
      is_eq = ((eq_mask >> lane) & 1u) != 0u;
    } else {
      const bool valid = (idx < total_cands) && (__ldg(cand_ids_row + idx) >= 0);
      const unsigned int v = valid
          ? (__ldg(cand_scores_row + idx) & prefix_mask)
          : 0u;
      is_gt = valid && (v > prefix);
      is_eq = valid && (v == prefix);
      eq_mask = __ballot_sync(0xFFFFFFFFu, is_eq);
    }
    const unsigned int eq_rank =
        static_cast<unsigned int>(__popc(eq_mask & ((1u << lane) - 1u)));
    const bool take = is_gt || (is_eq && (all || (eq_seen + eq_rank < wanted)));
    const unsigned int take_mask = __ballot_sync(0xFFFFFFFFu, take);
    if (take) {
      const unsigned int dst_idx =
          out_pos + static_cast<unsigned int>(__popc(take_mask & ((1u << lane) - 1u)));
      if (dst_idx < topk) {
        out_row[dst_idx] = __ldg(cand_ids_row + idx);
      }
    }
    out_pos += static_cast<unsigned int>(__popc(take_mask));
    eq_seen += static_cast<unsigned int>(__popc(eq_mask));
  }
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_merge_cuda(
    const int* __restrict__ cand_ids,
    const unsigned int* __restrict__ cand_scores,
    const int* __restrict__ q_positions,
    int* __restrict__ out_topk,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int num_parts) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  int* out_row = out_topk + static_cast<size_t>(q) * static_cast<size_t>(topk);

  if (nb <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? static_cast<int>(i) : -1;
    }
    return;
  }

  const unsigned int total_cands = num_parts * topk;
  const size_t cand_base = static_cast<size_t>(r_local) * static_cast<size_t>(total_cands);
  const int* cand_ids_row = cand_ids + cand_base;
  const unsigned int* cand_scores_row = cand_scores + cand_base;

  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (total_cands + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  if (per <= kNcPass1RegCacheElems) {
    nc_radix11_merge_impl<true>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  } else {
    nc_radix11_merge_impl<false>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernels 6b-8b: SSD-KV Dual-Mode Radix11 Top-K + Deterministic FP64 Score Mean
//   - nc_dsa_score_mean_cuda: exact FP64 mean -> row_delta[q] = bonus * max(mean, 0.1f)
//   - nc_dsa_indexer_select_radix11_res_cuda / _part_res_cuda / _merge_res_cuda:
//       Pass A unbiased resident-only top-K (handles total_active <= topk cleanly)
//   - nc_dsa_indexer_select_radix11_bonus_cuda / _part_bonus_cuda:
//       Pass B all-tokens top-K with MFlashKV residency bonus (+delta on resident tokens)
// ============================================================================
__device__ __forceinline__ void nc_emit_all_resident_range(
    unsigned int nb,
    unsigned int topk,
    const unsigned int* __restrict__ res_bits,
    unsigned int res_words,
    unsigned int b_shift,
    int* __restrict__ out_row,
    NcRadix11Shared& sh,
    unsigned int tg_threads,
    unsigned int tid,
    unsigned int lane,
    unsigned int warp) {
  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (nb + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  const unsigned int w0 = min(warp * per, num_words);
  const unsigned int w1 = min(w0 + per, num_words);
  const unsigned int n_words = w1 - w0;

  unsigned int w_cnt = 0u;
  for (unsigned int wi = 0u; wi < n_words; ++wi) {
    const unsigned int b = ((w0 + wi) << 5u) + lane;
    const bool valid =
        (b < nb) && nc_dsa_is_res(b, res_bits, res_words, b_shift);
    w_cnt += static_cast<unsigned int>(__popc(__ballot_sync(0xFFFFFFFFu, valid)));
  }
  if (lane == 0u) {
    sh.warp_counts_a[warp] = w_cnt;
  }
  __syncthreads();
  if (warp == 0u) {
    const unsigned int c = (lane < num_warps) ? sh.warp_counts_a[lane] : 0u;
    const unsigned int incl = nc_warp_incl_sum_u32(c, lane);
    if (lane < num_warps) {
      sh.warp_counts_a[lane] = incl - c;
    }
    if (lane == num_warps - 1u) {
      sh.total_active = incl;
    }
  }
  __syncthreads();

  unsigned int out_pos = sh.warp_counts_a[warp];
  const unsigned int total_res = sh.total_active;
  for (unsigned int wi = 0u; wi < n_words; ++wi) {
    const unsigned int b = ((w0 + wi) << 5u) + lane;
    const bool valid =
        (b < nb) && nc_dsa_is_res(b, res_bits, res_words, b_shift);
    const unsigned int mask = __ballot_sync(0xFFFFFFFFu, valid);
    if (valid) {
      const unsigned int dst_idx =
          out_pos + static_cast<unsigned int>(__popc(mask & ((1u << lane) - 1u)));
      if (dst_idx < topk) {
        out_row[dst_idx] = static_cast<int>(b);
      }
    }
    out_pos += static_cast<unsigned int>(__popc(mask));
  }
  for (unsigned int i = total_res + tid; i < topk; i += tg_threads) {
    out_row[i] = -1;
  }
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_score_mean_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    float* __restrict__ row_delta,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    float residency_bonus) {
  __shared__ double s_warp[32];
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);

  if (nb <= topk || !(residency_bonus > 0.0f)) {
    if (tid == 0u) {
      row_delta[r_local] = 0.0f;
    }
    return;
  }

  const float* s = scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);
  double local_sum = 0.0;
  for (unsigned int k = tid; k < nb; k += 1024u) {
    const float v = __ldg(s + k);
    if (isfinite(v)) {
      local_sum += static_cast<double>(v);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    local_sum += __shfl_down_sync(0xFFFFFFFFu, local_sum, off);
  }
  if (lane == 0u) {
    s_warp[warp] = local_sum;
  }
  __syncthreads();
  if (warp == 0u) {
    double v = s_warp[lane];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    if (lane == 0u) {
      const float mean = static_cast<float>(v / static_cast<double>(nb));
      const float d = residency_bonus * fmaxf(mean, 0.1f);
      row_delta[r_local] = isfinite(d) ? d : 0.0f;
    }
  }
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_res_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    const unsigned int* __restrict__ res_bits,
    int* __restrict__ out_topk,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int res_words,
    unsigned int b_shift) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  int* out_row = out_topk + static_cast<size_t>(q) * static_cast<size_t>(topk);

  if (nb <= topk) {
    nc_emit_all_resident_range(
        nb, topk, res_bits, res_words, b_shift, out_row, sh, tg_threads, tid, lane, warp);
    return;
  }
  const float* s = scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);
  nc_radix11_select_contiguous_mode<false, 1>(
      s, nb, 0u, topk, tg_threads, out_row, nullptr, res_bits, res_words, b_shift, 0.0f,
      sh, tid, lane, warp);
}
)cuda"
R"cuda(
__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_part_res_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    const unsigned int* __restrict__ res_bits,
    int* __restrict__ cand_ids,
    unsigned int* __restrict__ cand_scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int num_parts,
    unsigned int res_words,
    unsigned int b_shift) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  const unsigned int part = blockIdx.y;
  if (r_local >= total_q || part >= num_parts) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  if (nb <= topk) {
    return;
  }

  const unsigned int chunk = (nb + num_parts - 1u) / num_parts;
  const unsigned int lo = min(part * chunk, nb);
  const unsigned int hi = min(lo + chunk, nb);
  const unsigned int chunk_len = hi - lo;
  const float* s_row =
      scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride) + lo;

  const size_t out_base =
      (static_cast<size_t>(r_local) * static_cast<size_t>(num_parts) +
       static_cast<size_t>(part)) *
      static_cast<size_t>(topk);
  int* out_ids = cand_ids + out_base;
  unsigned int* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len && nc_dsa_is_res(lo + i, res_bits, res_words, b_shift)) {
        out_ids[i] = static_cast<int>(lo + i);
        out_sc[i] = nc_float_to_ordered_u32(__ldg(s_row + i));
      } else {
        out_ids[i] = -1;
        out_sc[i] = 0u;
      }
    }
    return;
  }

  nc_radix11_select_contiguous_mode<true, 1>(
      s_row, chunk_len, lo, topk, tg_threads, out_ids, out_sc, res_bits, res_words, b_shift, 0.0f,
      sh, tid, lane, warp);
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_merge_res_cuda(
    const int* __restrict__ cand_ids,
    const unsigned int* __restrict__ cand_scores,
    const int* __restrict__ q_positions,
    const unsigned int* __restrict__ res_bits,
    int* __restrict__ out_topk,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int num_parts,
    unsigned int res_words,
    unsigned int b_shift) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  int* out_row = out_topk + static_cast<size_t>(q) * static_cast<size_t>(topk);

  if (nb <= topk) {
    nc_emit_all_resident_range(
        nb, topk, res_bits, res_words, b_shift, out_row, sh, tg_threads, tid, lane, warp);
    return;
  }

  const unsigned int total_cands = num_parts * topk;
  const size_t cand_base = static_cast<size_t>(r_local) * static_cast<size_t>(total_cands);
  const int* cand_ids_row = cand_ids + cand_base;
  const unsigned int* cand_scores_row = cand_scores + cand_base;

  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (total_cands + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  if (per <= kNcPass1RegCacheElems) {
    nc_radix11_merge_impl<true>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  } else {
    nc_radix11_merge_impl<false>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  }
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_bonus_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    const unsigned int* __restrict__ res_bits,
    const float* __restrict__ row_delta,
    int* __restrict__ out_topk,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int res_words,
    unsigned int b_shift) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  if (r_local >= total_q) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  int* out_row = out_topk + static_cast<size_t>(q) * static_cast<size_t>(topk);

  if (nb <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? static_cast<int>(i) : -1;
    }
    return;
  }
  const float delta = (row_delta != nullptr) ? __ldg(row_delta + r_local) : 0.0f;
  const float* s = scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride);
  nc_radix11_select_contiguous_mode<false, 2>(
      s, nb, 0u, topk, tg_threads, out_row, nullptr, res_bits, res_words, b_shift, delta,
      sh, tid, lane, warp);
}

__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_part_bonus_cuda(
    const float* __restrict__ scores,
    const int* __restrict__ q_positions,
    const unsigned int* __restrict__ res_bits,
    const float* __restrict__ row_delta,
    int* __restrict__ cand_ids,
    unsigned int* __restrict__ cand_scores,
    unsigned int total_q,
    unsigned int q_offset,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int num_parts,
    unsigned int res_words,
    unsigned int b_shift) {
  __shared__ NcRadix11Shared sh;
  const unsigned int r_local = blockIdx.x;
  const unsigned int part = blockIdx.y;
  if (r_local >= total_q || part >= num_parts) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int q = q_offset + r_local;
  const int q_pos = __ldg(q_positions + q);
  const unsigned int nb_raw = (q_pos >= 0) ? (static_cast<unsigned int>(q_pos) + 1u) : 0u;
  const unsigned int nb = min(nb_raw, max_keys);
  if (nb <= topk) {
    return;
  }

  const float delta = (row_delta != nullptr) ? __ldg(row_delta + r_local) : 0.0f;
  const unsigned int chunk = (nb + num_parts - 1u) / num_parts;
  const unsigned int lo = min(part * chunk, nb);
  const unsigned int hi = min(lo + chunk, nb);
  const unsigned int chunk_len = hi - lo;
  const float* s_row =
      scores + static_cast<size_t>(r_local) * static_cast<size_t>(score_stride) + lo;

  const size_t out_base =
      (static_cast<size_t>(r_local) * static_cast<size_t>(num_parts) +
       static_cast<size_t>(part)) *
      static_cast<size_t>(topk);
  int* out_ids = cand_ids + out_base;
  unsigned int* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len) {
        out_ids[i] = static_cast<int>(lo + i);
        out_sc[i] = nc_load_ordered_score_mode<2>(
            s_row, i, lo + i, delta, res_bits, res_words, b_shift);
      } else {
        out_ids[i] = -1;
        out_sc[i] = 0u;
      }
    }
    return;
  }

  nc_radix11_select_contiguous_mode<true, 2>(
      s_row, chunk_len, lo, topk, tg_threads, out_ids, out_sc, res_bits, res_words, b_shift, delta,
      sh, tid, lane, warp);
}
)cuda"
R"cuda(
// ============================================================================
// Kernels 9, 10, 11: Split-K Paged MQA, Flat+Overlay MQA, and Reduce
//   H_kv = 1, D = 256, BF16 / Int8 / FP8_UE8M0, 2 Q-heads/CTA, vectorized loads!
// ============================================================================
template <int KV_FMT>
__device__ __forceinline__ void nc_dsa_load_kv8(
    const void* __restrict__ pool,
    const void* __restrict__ scales,
    unsigned long long slot,
    unsigned int lane,
    float (&reg)[8]) {
  const unsigned long long elem_off = slot * 256ull + static_cast<unsigned long long>(lane * 8u);
  if constexpr (KV_FMT == 1) {
    const float sc = __ldg(reinterpret_cast<const float*>(scales) + slot);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
        reinterpret_cast<const signed char*>(pool) + elem_off));
    const char4 c0 = *reinterpret_cast<const char4*>(&raw.x);
    const char4 c1 = *reinterpret_cast<const char4*>(&raw.y);
    auto dq = [&](signed char c) -> float {
      return __bfloat162float(__float2bfloat16_rn(static_cast<float>(c) * sc));
    };
    reg[0] = dq(c0.x); reg[1] = dq(c0.y); reg[2] = dq(c0.z); reg[3] = dq(c0.w);
    reg[4] = dq(c1.x); reg[5] = dq(c1.y); reg[6] = dq(c1.z); reg[7] = dq(c1.w);
  } else if constexpr (KV_FMT == 2) {
    const unsigned int half = lane >> 4u;
    const unsigned char e = __ldg(
        reinterpret_cast<const unsigned char*>(scales) + slot * 2ull + half);
    const unsigned int sc_bf2 = nc_decode_ue8m0_bf16x2(static_cast<unsigned int>(e));
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
        reinterpret_cast<const unsigned char*>(pool) + elem_off));
    auto dq2 = [&](unsigned short p16, float& r0, float& r1) {
      const unsigned int bf2 = nc_e4m3x2_to_bf16x2_scaled(p16, sc_bf2);
      const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
      r0 = f.x;
      r1 = f.y;
    };
    dq2(static_cast<unsigned short>(raw.x & 0xFFFFu), reg[0], reg[1]);
    dq2(static_cast<unsigned short>(raw.x >> 16u),    reg[2], reg[3]);
    dq2(static_cast<unsigned short>(raw.y & 0xFFFFu), reg[4], reg[5]);
    dq2(static_cast<unsigned short>(raw.y >> 16u),    reg[6], reg[7]);
  } else {
    const uint4 u = __ldg(reinterpret_cast<const uint4*>(
        reinterpret_cast<const nv_bfloat16*>(pool) + elem_off));
    const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 f0 = __bfloat1622float2(bp[0]);
    const float2 f1 = __bfloat1622float2(bp[1]);
    const float2 f2 = __bfloat1622float2(bp[2]);
    const float2 f3 = __bfloat1622float2(bp[3]);
    reg[0] = f0.x; reg[1] = f0.y; reg[2] = f1.x; reg[3] = f1.y;
    reg[4] = f2.x; reg[5] = f2.y; reg[6] = f3.x; reg[7] = f3.y;
  }
}

template <int KV_FMT>
__device__ __forceinline__ void nc_dsa_mqa_accum_key_2h(
    unsigned long long slot,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    float sm_scale,
    unsigned int n_heads,
    const float (&q)[2][8],
    float (&kvreg)[8],
    float (&o)[2][8],
    float (&max_score)[2],
    float (&sum_exp)[2],
    unsigned int lane) {
  nc_dsa_load_kv8<KV_FMT>(key_cache, k_scales, slot, lane, kvreg);
  float scores[2];
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      float dot_v = q[h][0] * kvreg[0];
      dot_v = fmaf(q[h][1], kvreg[1], dot_v);
      dot_v = fmaf(q[h][2], kvreg[2], dot_v);
      dot_v = fmaf(q[h][3], kvreg[3], dot_v);
      dot_v = fmaf(q[h][4], kvreg[4], dot_v);
      dot_v = fmaf(q[h][5], kvreg[5], dot_v);
      dot_v = fmaf(q[h][6], kvreg[6], dot_v);
      dot_v = fmaf(q[h][7], kvreg[7], dot_v);
      scores[h] = nc_warp_sum(dot_v) * sm_scale;
    }
  }
  nc_dsa_load_kv8<KV_FMT>(value_cache, v_scales, slot, lane, kvreg);
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float sc = scores[h];
      const float new_max = fmaxf(max_score[h], sc);
      const float factor = (sum_exp[h] > 0.0f) ? expf(max_score[h] - new_max) : 0.0f;
      const float exp_sc = expf(sc - new_max);
      max_score[h] = new_max;
      sum_exp[h] = fmaf(sum_exp[h], factor, exp_sc);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[h][j] = fmaf(o[h][j], factor, exp_sc * kvreg[j]);
      }
    }
  }
}

template <int KV_FMT, bool USE_SPARSE>
__global__ __launch_bounds__(256, 2) void nc_dsa_paged_mqa_splitk_cuda(
    const nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    const int* __restrict__ topk_indices,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int Q,
    unsigned int H_q,
    unsigned int head_groups,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int topk,
    unsigned int k_splits,
    unsigned int max_keys,
    float sm_scale,
    unsigned long long q_row_stride) {
  __shared__ float tg_o[8 * kNcDsaHeadDim];
  __shared__ float tg_max[8];
  __shared__ float tg_sum[8];

  const unsigned int q_idx = blockIdx.x;
  const unsigned int head_group = blockIdx.y;
  const unsigned int split_idx = blockIdx.z;
  if (q_idx >= Q || head_group >= head_groups || split_idx >= k_splits) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const unsigned int h_base = head_group * 2u;
  const unsigned int n_heads = min(2u, H_q - h_base);
  const int seq_id = __ldg(q_seq_ids + q_idx);
  const int q_pos = __ldg(q_positions + q_idx);

  float q_reg[2][8];
  float o_acc[2][8];
  float max_sc[2];
  float sum_ex[2];
  float kvreg[8];

#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const size_t q_off =
          static_cast<size_t>(q_idx) * static_cast<size_t>(q_row_stride) +
          static_cast<size_t>(h_base + h) * 256u +
          static_cast<size_t>(lane * 8u);
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q_in + q_off));
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      const float2 f0 = __bfloat1622float2(qb[0]);
      const float2 f1 = __bfloat1622float2(qb[1]);
      const float2 f2 = __bfloat1622float2(qb[2]);
      const float2 f3 = __bfloat1622float2(qb[3]);
      q_reg[h][0] = f0.x; q_reg[h][1] = f0.y;
      q_reg[h][2] = f1.x; q_reg[h][3] = f1.y;
      q_reg[h][4] = f2.x; q_reg[h][5] = f2.y;
      q_reg[h][6] = f3.x; q_reg[h][7] = f3.y;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) q_reg[h][j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[h][j] = 0.0f;
    max_sc[h] = -INFINITY;
    sum_ex[h] = 0.0f;
  }

  if (q_pos >= 0 && seq_id >= 0 && static_cast<unsigned int>(seq_id) < num_seqs) {
    const int b_shift = nc_dsa_pow2_shift(block_size);
    const unsigned int b_mask = block_size - 1u;
    if constexpr (USE_SPARSE) {
      const unsigned int chunk = (topk + k_splits - 1u) / k_splits;
      const unsigned int s_begin = min(split_idx * chunk, topk);
      const unsigned int s_end = min(s_begin + chunk, topk);
      const int* tk_row =
          topk_indices + static_cast<size_t>(q_idx) * static_cast<size_t>(topk);
      for (unsigned int idx = s_begin + warp; idx < s_end; idx += 8u) {
        const int key_pos = __ldg(tk_row + idx);
        if (key_pos < 0 || key_pos > q_pos) {
          continue;
        }
        const long long slot = nc_dsa_resolve_kv_slot(
            key_pos, seq_id, block_tables, block_size, b_shift, b_mask,
            num_pages, max_blocks, num_seqs);
        if (slot >= 0LL) {
          nc_dsa_mqa_accum_key_2h<KV_FMT>(
              static_cast<unsigned long long>(slot), key_cache, value_cache,
              k_scales, v_scales, sm_scale, n_heads, q_reg, kvreg,
              o_acc, max_sc, sum_ex, lane);
        }
      }
    } else {
      const unsigned int num_keys =
          min(static_cast<unsigned int>(q_pos) + 1u, max_keys);
      const unsigned int chunk = (num_keys + k_splits - 1u) / k_splits;
      const unsigned int k_begin = min(split_idx * chunk, num_keys);
      const unsigned int k_end = min(k_begin + chunk, num_keys);
      for (unsigned int key_pos = k_begin + warp; key_pos < k_end; key_pos += 8u) {
        const long long slot = nc_dsa_resolve_kv_slot(
            static_cast<int>(key_pos), seq_id, block_tables,
            block_size, b_shift, b_mask, num_pages, max_blocks, num_seqs);
        if (slot >= 0LL) {
          nc_dsa_mqa_accum_key_2h<KV_FMT>(
              static_cast<unsigned long long>(slot), key_cache, value_cache,
              k_scales, v_scales, sm_scale, n_heads, q_reg, kvreg,
              o_acc, max_sc, sum_ex, lane);
        }
      }
    }
  }

  for (unsigned int h = 0u; h < n_heads; ++h) {
    if (lane == 0u) {
      tg_max[warp] = max_sc[h];
      tg_sum[warp] = sum_ex[h];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      tg_o[warp * kNcDsaHeadDim + lane * 8u + j] = o_acc[h][j];
    }
    __syncthreads();

    float g_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_max = fmaxf(g_max, tg_max[s]);
      }
    }
    float total_sum = 0.0f;
    float total_o = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        const float f = expf(tg_max[s] - g_max);
        total_sum = fmaf(tg_sum[s], f, total_sum);
        total_o = fmaf(tg_o[s * kNcDsaHeadDim + tid], f, total_o);
      }
    }

    const unsigned int head = h_base + h;
    if (k_splits == 1u) {
      const float val = (total_sum > 0.0f) ? (total_o / total_sum) : 0.0f;
      const size_t base_qh =
          static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
          static_cast<size_t>(head);
      if (partial_o != nullptr) {
        partial_o[base_qh * 256u + tid] = val;
      } else {
        out[base_qh * 256u + tid] = __float2bfloat16_rn(val);
      }
      if (partial_m != nullptr && partial_l != nullptr && tid == 0u) {
        partial_m[base_qh] = g_max;
        partial_l[base_qh] = total_sum;
      }
    } else {
      const size_t p_slot =
          (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
           static_cast<size_t>(head)) *
              static_cast<size_t>(k_splits) +
          static_cast<size_t>(split_idx);
      partial_o[p_slot * 256u + tid] = total_o;
      if (tid == 0u) {
        partial_m[p_slot] = g_max;
        partial_l[p_slot] = total_sum;
      }
    }
    if (h + 1u < n_heads) {
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
__device__ __forceinline__ void nc_dsa_flat_overlay_accum_key_2h(
    unsigned int key_pos,
    const nv_bfloat16* __restrict__ k_base,
    const nv_bfloat16* __restrict__ v_base,
    const nv_bfloat16* __restrict__ k_ov,
    const nv_bfloat16* __restrict__ v_ov,
    unsigned int base_len,
    float sm_scale,
    unsigned int n_heads,
    const float (&q)[2][8],
    float (&o)[2][8],
    float (&max_score)[2],
    float (&sum_exp)[2],
    unsigned int lane) {
  const bool in_base = key_pos < base_len;
  const size_t row = static_cast<size_t>(in_base ? key_pos : (key_pos - base_len));
  const size_t off = row * 256u + static_cast<size_t>(lane * 8u);
  const uint4 ku = __ldg(reinterpret_cast<const uint4*>((in_base ? k_base : k_ov) + off));
  const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
  const float2 k0 = __bfloat1622float2(kb[0]);
  const float2 k1 = __bfloat1622float2(kb[1]);
  const float2 k2 = __bfloat1622float2(kb[2]);
  const float2 k3 = __bfloat1622float2(kb[3]);

  float scores[2];
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      float d = q[h][0] * k0.x;
      d = fmaf(q[h][1], k0.y, d);
      d = fmaf(q[h][2], k1.x, d);
      d = fmaf(q[h][3], k1.y, d);
      d = fmaf(q[h][4], k2.x, d);
      d = fmaf(q[h][5], k2.y, d);
      d = fmaf(q[h][6], k3.x, d);
      d = fmaf(q[h][7], k3.y, d);
      scores[h] = nc_warp_sum(d) * sm_scale;
    }
  }

  const uint4 vu = __ldg(reinterpret_cast<const uint4*>((in_base ? v_base : v_ov) + off));
  const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
  const float2 v0 = __bfloat1622float2(vb[0]);
  const float2 v1 = __bfloat1622float2(vb[1]);
  const float2 v2 = __bfloat1622float2(vb[2]);
  const float2 v3 = __bfloat1622float2(vb[3]);
  const float vreg[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float sc = scores[h];
      const float new_max = fmaxf(max_score[h], sc);
      const float factor = (sum_exp[h] > 0.0f) ? expf(max_score[h] - new_max) : 0.0f;
      const float exp_sc = expf(sc - new_max);
      max_score[h] = new_max;
      sum_exp[h] = fmaf(sum_exp[h], factor, exp_sc);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[h][j] = fmaf(o[h][j], factor, exp_sc * vreg[j]);
      }
    }
  }
}

template <bool USE_SPARSE>
__global__ __launch_bounds__(256, 2) void nc_dsa_flat_overlay_mqa_splitk_cuda(
    const nv_bfloat16* __restrict__ q_in,
    const nv_bfloat16* __restrict__ k_base,
    const nv_bfloat16* __restrict__ v_base,
    const nv_bfloat16* __restrict__ k_ov,
    const nv_bfloat16* __restrict__ v_ov,
    const int* __restrict__ topk_indices,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int Q,
    unsigned int H_q,
    unsigned int head_groups,
    unsigned int base_len,
    unsigned int ov_len,
    unsigned int topk,
    unsigned int k_splits,
    unsigned int start_pos,
    float sm_scale,
    unsigned long long q_row_stride) {
  __shared__ float tg_o[8 * kNcDsaHeadDim];
  __shared__ float tg_max[8];
  __shared__ float tg_sum[8];

  const unsigned int q_idx = blockIdx.x;
  const unsigned int head_group = blockIdx.y;
  const unsigned int split_idx = blockIdx.z;
  if (q_idx >= Q || head_group >= head_groups || split_idx >= k_splits) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const unsigned int h_base = head_group * 2u;
  const unsigned int n_heads = min(2u, H_q - h_base);
  const unsigned int total_len = base_len + ov_len;
  const unsigned int q_pos = start_pos + q_idx;

  float q_reg[2][8];
  float o_acc[2][8];
  float max_sc[2];
  float sum_ex[2];

#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const size_t q_off =
          static_cast<size_t>(q_idx) * static_cast<size_t>(q_row_stride) +
          static_cast<size_t>(h_base + h) * 256u +
          static_cast<size_t>(lane * 8u);
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q_in + q_off));
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      const float2 f0 = __bfloat1622float2(qb[0]);
      const float2 f1 = __bfloat1622float2(qb[1]);
      const float2 f2 = __bfloat1622float2(qb[2]);
      const float2 f3 = __bfloat1622float2(qb[3]);
      q_reg[h][0] = f0.x; q_reg[h][1] = f0.y;
      q_reg[h][2] = f1.x; q_reg[h][3] = f1.y;
      q_reg[h][4] = f2.x; q_reg[h][5] = f2.y;
      q_reg[h][6] = f3.x; q_reg[h][7] = f3.y;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) q_reg[h][j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[h][j] = 0.0f;
    max_sc[h] = -INFINITY;
    sum_ex[h] = 0.0f;
  }

  if (total_len > 0u) {
    if constexpr (USE_SPARSE) {
      const unsigned int chunk = (topk + k_splits - 1u) / k_splits;
      const unsigned int s_begin = min(split_idx * chunk, topk);
      const unsigned int s_end = min(s_begin + chunk, topk);
      const int* tk_row =
          topk_indices + static_cast<size_t>(q_idx) * static_cast<size_t>(topk);
      for (unsigned int idx = s_begin + warp; idx < s_end; idx += 8u) {
        const int kp_i = __ldg(tk_row + idx);
        if (kp_i < 0) {
          continue;
        }
        const unsigned int kp = static_cast<unsigned int>(kp_i);
        if (kp > q_pos || kp >= total_len) {
          continue;
        }
        nc_dsa_flat_overlay_accum_key_2h(
            kp, k_base, v_base, k_ov, v_ov, base_len, sm_scale,
            n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
      }
    } else {
      const unsigned int num_keys = min(q_pos + 1u, total_len);
      const unsigned int chunk = (num_keys + k_splits - 1u) / k_splits;
      const unsigned int k_begin = min(split_idx * chunk, num_keys);
      const unsigned int k_end = min(k_begin + chunk, num_keys);
      for (unsigned int kp = k_begin + warp; kp < k_end; kp += 8u) {
        nc_dsa_flat_overlay_accum_key_2h(
            kp, k_base, v_base, k_ov, v_ov, base_len, sm_scale,
            n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
      }
    }
  }

  for (unsigned int h = 0u; h < n_heads; ++h) {
    if (lane == 0u) {
      tg_max[warp] = max_sc[h];
      tg_sum[warp] = sum_ex[h];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      tg_o[warp * kNcDsaHeadDim + lane * 8u + j] = o_acc[h][j];
    }
    __syncthreads();

    float g_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_max = fmaxf(g_max, tg_max[s]);
      }
    }
    float total_sum = 0.0f;
    float total_o = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        const float f = expf(tg_max[s] - g_max);
        total_sum = fmaf(tg_sum[s], f, total_sum);
        total_o = fmaf(tg_o[s * kNcDsaHeadDim + tid], f, total_o);
      }
    }

    const unsigned int head = h_base + h;
    if (k_splits == 1u) {
      const float val = (total_sum > 0.0f) ? (total_o / total_sum) : 0.0f;
      const size_t base_qh =
          static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
          static_cast<size_t>(head);
      if (partial_o != nullptr) {
        partial_o[base_qh * 256u + tid] = val;
      } else {
        out[base_qh * 256u + tid] = __float2bfloat16_rn(val);
      }
      if (partial_m != nullptr && partial_l != nullptr && tid == 0u) {
        partial_m[base_qh] = g_max;
        partial_l[base_qh] = total_sum;
      }
    } else {
      const size_t p_slot =
          (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
           static_cast<size_t>(head)) *
              static_cast<size_t>(k_splits) +
          static_cast<size_t>(split_idx);
      partial_o[p_slot * 256u + tid] = total_o;
      if (tid == 0u) {
        partial_m[p_slot] = g_max;
        partial_l[p_slot] = total_sum;
      }
    }
    if (h + 1u < n_heads) {
      __syncthreads();
    }
  }
}

__global__ __launch_bounds__(256, 4) void nc_dsa_mqa_reduce_cuda(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    nv_bfloat16* __restrict__ out,
    unsigned int Q,
    unsigned int H_q,
    unsigned int k_splits) {
  __shared__ float s_w[64];
  __shared__ float s_inv_l;

  const unsigned int q_idx = blockIdx.x;
  const unsigned int head = blockIdx.y;
  const unsigned int tid = threadIdx.x;
  if (q_idx >= Q || head >= H_q || tid >= kNcDsaHeadDim) {
    return;
  }
  const size_t base_qh =
      static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + static_cast<size_t>(head);
  const size_t ml_base = base_qh * static_cast<size_t>(k_splits);

  if (k_splits <= 64u) {
    if (tid < 32u) {
      float local_max = -INFINITY;
      for (unsigned int sp = tid; sp < k_splits; sp += 32u) {
        if (__ldg(partial_l + ml_base + sp) > 0.0f) {
          local_max = fmaxf(local_max, __ldg(partial_m + ml_base + sp));
        }
      }
      const float g_max = nc_warp_max(local_max);

      float local_l = 0.0f;
      for (unsigned int sp = tid; sp < k_splits; sp += 32u) {
        const float l = __ldg(partial_l + ml_base + sp);
        float w = 0.0f;
        if (l > 0.0f) {
          w = expf(__ldg(partial_m + ml_base + sp) - g_max);
          local_l = fmaf(l, w, local_l);
        }
        s_w[sp] = w;
      }
      const float total_l = nc_warp_sum(local_l);
      if (tid == 0u) {
        s_inv_l = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
      }
    }
    __syncthreads();

    const float inv_l = s_inv_l;
    float total_o = 0.0f;
    if (inv_l > 0.0f) {
      for (unsigned int sp = 0u; sp < k_splits; ++sp) {
        const float w = s_w[sp];
        if (w > 0.0f) {
          total_o = fmaf(__ldg(partial_o + (ml_base + sp) * 256u + tid), w, total_o);
        }
      }
    }
    out[base_qh * 256u + tid] = __float2bfloat16_rn(total_o * inv_l);
    return;
  }

  float g_max = -INFINITY;
  for (unsigned int sp = 0u; sp < k_splits; ++sp) {
    if (__ldg(partial_l + ml_base + sp) > 0.0f) {
      g_max = fmaxf(g_max, __ldg(partial_m + ml_base + sp));
    }
  }
  float total_l = 0.0f;
  float total_o = 0.0f;
  for (unsigned int sp = 0u; sp < k_splits; ++sp) {
    const float l = __ldg(partial_l + ml_base + sp);
    if (l > 0.0f) {
      const float f = expf(__ldg(partial_m + ml_base + sp) - g_max);
      total_l = fmaf(l, f, total_l);
      total_o = fmaf(__ldg(partial_o + (ml_base + sp) * 256u + tid), f, total_o);
    }
  }
  const float val = (total_l > 0.0f) ? (total_o / total_l) : 0.0f;
  out[base_qh * 256u + tid] = __float2bfloat16_rn(val);
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 12: Prefill Sparse Top-K Tensor Core MQA (`m16n8k16`, BF16/Int8/FP8)
//   2-stage cp.async double-buffered sK[32,256] + sV[32,256] + sQ[16,256]
//   (43.5 KiB SMEM -> 2 CTAs/SM with 100% SMEM carveout).
//   Handles arbitrary H_q >= 1 via 16-head slices (optimal 1 CTA/query for H_q=16).
//   4 warps split D=256 (64 cols/warp -> 32 accO regs/thread, 0 spills!).
// Grid: (Q, ceil(H_q / 16), k_splits), Block: (128, 1, 1)
// ============================================================================
// Async cp.async issue for 32 x 256 KV tile (BF16: 16 KiB direct swizzled;
// Int8 & FP8: 8 KiB staged into upper half `dst + 8192 B` to overlap with MMA!).
template <int KV_FMT>
__device__ __forceinline__ void nc_dsa_tc_gather_kv_128t_issue(
    nv_bfloat16* dst,
    const long long* slots,
    const void* __restrict__ pool,
    int tid) {
  if constexpr (KV_FMT == 0) {
    const int r0 = tid >> 5;
    const int c8 = tid & 31;
    const nv_bfloat16* p_bf = reinterpret_cast<const nv_bfloat16*>(pool);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int r = r0 + i * 4;
      const long long slot = slots[r];
      const bool ok = (slot >= 0LL);
      const nv_bfloat16* gp = ok ? (p_bf + slot * 256LL + c8 * 8) : p_bf;
      ptx_cp_async16_cg_zfill(&dst[nc_swiz256(r, c8)], gp, ok);
    }
    ptx_cp_commit();
  } else {
    // 32 rows x 256 B = 8,192 B = 512 x 16 B -> 4 cp.async16 per thread (128t).
    const int r0 = tid >> 4;
    const int c16 = tid & 15;
    const signed char* p_b = reinterpret_cast<const signed char*>(pool);
    signed char* s_b = reinterpret_cast<signed char*>(dst) + 8192;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 8;
      const long long slot = slots[r];
      const bool ok = (slot >= 0LL);
      const signed char* gp = ok ? (p_b + slot * 256LL + c16 * 16) : p_b;
      ptx_cp_async16_cg_zfill(s_b + r * 256 + c16 * 16, gp, ok);
    }
    ptx_cp_commit();
  }
}

// Wait for staged KV tile; for Int8/FP8, preload scales once per tile and
// unpack upper-half SMEM -> swizzled BF16 without aliasing corruption.
template <int KV_FMT>
__device__ __forceinline__ void nc_dsa_tc_finish_kv_128t(
    nv_bfloat16* dst,
    const long long* slots,
    const void* __restrict__ scales,
    int tid) {
  if constexpr (KV_FMT == 0) {
    ptx_cp_wait<0>();
    __syncthreads();
  } else if constexpr (KV_FMT == 1) {
    __shared__ float sScale[32];
    if (tid < 32) {
      const long long slot = slots[tid];
      sScale[tid] = (slot >= 0LL)
          ? __ldg(reinterpret_cast<const float*>(scales) + slot)
          : 0.0f;
    }
    ptx_cp_wait<0>();
    __syncthreads();

    const int r0 = tid >> 5;
    const int c8 = tid & 31;
    const signed char* s_i8 = reinterpret_cast<const signed char*>(dst) + 8192;
    auto unpack_u4 = [](uint2 raw, float sc) -> uint4 {
      const char4 c0 = *reinterpret_cast<const char4*>(&raw.x);
      const char4 c1 = *reinterpret_cast<const char4*>(&raw.y);
      uint4 u;
      u.x = nc_pack_bf16x2(static_cast<float>(c0.x) * sc, static_cast<float>(c0.y) * sc);
      u.y = nc_pack_bf16x2(static_cast<float>(c0.z) * sc, static_cast<float>(c0.w) * sc);
      u.z = nc_pack_bf16x2(static_cast<float>(c1.x) * sc, static_cast<float>(c1.y) * sc);
      u.w = nc_pack_bf16x2(static_cast<float>(c1.z) * sc, static_cast<float>(c1.w) * sc);
      return u;
    };
    // Phase 1: unpack rows 0..15 into lower half [0..8191 B] (disjoint from s_i8).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 4;
      const float sc = sScale[r];
      const uint2 raw = *reinterpret_cast<const uint2*>(s_i8 + r * 256 + c8 * 8);
      *reinterpret_cast<uint4*>(&dst[nc_swiz256(r, c8)]) = unpack_u4(raw, sc);
    }
    // Phase 2: buffer rows 16..31 from s_i8 into 8 regs before overwriting upper half.
    uint2 hi_raw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 + r0 + i * 4;
      hi_raw[i] = *reinterpret_cast<const uint2*>(s_i8 + r * 256 + c8 * 8);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 + r0 + i * 4;
      const float sc = sScale[r];
      *reinterpret_cast<uint4*>(&dst[nc_swiz256(r, c8)]) = unpack_u4(hi_raw[i], sc);
    }
    __syncthreads();
  } else {
    __shared__ unsigned int sScaleBf2[32][2];
    if (tid < 32) {
      const long long slot = slots[tid];
      if (slot >= 0LL) {
        const unsigned short e01 = __ldg(reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(scales) + slot * 2LL));
        sScaleBf2[tid][0] = nc_decode_ue8m0_bf16x2(static_cast<unsigned int>(e01 & 0xFFu));
        sScaleBf2[tid][1] = nc_decode_ue8m0_bf16x2(static_cast<unsigned int>(e01 >> 8u));
      } else {
        sScaleBf2[tid][0] = 0u;
        sScaleBf2[tid][1] = 0u;
      }
    }
    ptx_cp_wait<0>();
    __syncthreads();

    const int r0 = tid >> 5;
    const int c8 = tid & 31;
    const int half = c8 >> 4;
    const unsigned char* s_fp8 = reinterpret_cast<const unsigned char*>(dst) + 8192;
    auto unpack_fp8_u4 = [](uint2 raw, unsigned int sc_bf2) -> uint4 {
      uint4 u;
      u.x = nc_e4m3x2_to_bf16x2_scaled(static_cast<unsigned short>(raw.x & 0xFFFFu), sc_bf2);
      u.y = nc_e4m3x2_to_bf16x2_scaled(static_cast<unsigned short>(raw.x >> 16u),    sc_bf2);
      u.z = nc_e4m3x2_to_bf16x2_scaled(static_cast<unsigned short>(raw.y & 0xFFFFu), sc_bf2);
      u.w = nc_e4m3x2_to_bf16x2_scaled(static_cast<unsigned short>(raw.y >> 16u),    sc_bf2);
      return u;
    };
    // Phase 1: unpack rows 0..15 into lower half [0..8191 B] (disjoint from s_fp8).
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 4;
      const unsigned int sc_bf2 = sScaleBf2[r][half];
      const uint2 raw = *reinterpret_cast<const uint2*>(s_fp8 + r * 256 + c8 * 8);
      *reinterpret_cast<uint4*>(&dst[nc_swiz256(r, c8)]) = unpack_fp8_u4(raw, sc_bf2);
    }
    // Phase 2: buffer rows 16..31 from s_fp8 into 8 regs before overwriting upper half.
    uint2 hi_raw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 + r0 + i * 4;
      hi_raw[i] = *reinterpret_cast<const uint2*>(s_fp8 + r * 256 + c8 * 8);
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = 16 + r0 + i * 4;
      const unsigned int sc_bf2 = sScaleBf2[r][half];
      *reinterpret_cast<uint4*>(&dst[nc_swiz256(r, c8)]) = unpack_fp8_u4(hi_raw[i], sc_bf2);
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
template <int KV_FMT, bool USE_SPARSE>
__global__ __launch_bounds__(128, 2) void nc_dsa_paged_mqa_prefill_sparse_tc_cuda(
    const nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    const int* __restrict__ topk_indices,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int Q,
    unsigned int H_q,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int topk,
    unsigned int k_splits,
    unsigned int max_keys,
    float sm_scale,
    unsigned long long q_row_stride) {
  const unsigned int q_idx = blockIdx.x;
  const unsigned int h_base = blockIdx.y * 16u;
  const unsigned int split_idx = blockIdx.z;
  if (q_idx >= Q || h_base >= H_q || split_idx >= k_splits) {
    return;
  }
  const unsigned int n_h = min(16u, H_q - h_base);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;

  const int seq_id = __ldg(q_seq_ids + q_idx);
  const int q_pos = __ldg(q_positions + q_idx);
  const bool valid_q =
      (q_pos >= 0 && seq_id >= 0 && static_cast<unsigned int>(seq_id) < num_seqs);
  const unsigned int total_work = valid_q
      ? (USE_SPARSE ? topk : min(static_cast<unsigned int>(q_pos) + 1u, max_keys))
      : 0u;
  unsigned int s_begin = 0u;
  unsigned int s_end = total_work;
  if (k_splits > 1u && total_work > 0u) {
    const unsigned int num_tiles_total = (total_work + 31u) / 32u;
    const unsigned int tiles_per_split = (num_tiles_total + k_splits - 1u) / k_splits;
    const unsigned int chunk = tiles_per_split * 32u;
    s_begin = min(split_idx * chunk, total_work);
    s_end = min(s_begin + chunk, total_work);
  }

  if (s_begin >= s_end) {
    if (k_splits == 1u) {
      const size_t base_off =
          (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + h_base) * 256u;
      const unsigned int total_elems = n_h * 256u;
      if (partial_o != nullptr) {
        float* po_base = partial_o + base_off;
        for (unsigned int i = static_cast<unsigned int>(tid); i < total_elems; i += 128u) {
          po_base[i] = 0.0f;
        }
      } else {
        nv_bfloat16* o_base = out + base_off;
        for (unsigned int i = static_cast<unsigned int>(tid); i < total_elems; i += 128u) {
          o_base[i] = __float2bfloat16_rn(0.0f);
        }
      }
      if (partial_m != nullptr && partial_l != nullptr &&
          tid < static_cast<int>(n_h)) {
        const size_t ml_slot =
            static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
            static_cast<size_t>(h_base + static_cast<unsigned int>(tid));
        partial_m[ml_slot] = -INFINITY;
        partial_l[ml_slot] = 0.0f;
      }
    } else {
      for (unsigned int hl = 0u; hl < n_h; ++hl) {
        const size_t p_slot =
            (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
             static_cast<size_t>(h_base + hl)) *
                static_cast<size_t>(k_splits) +
            static_cast<size_t>(split_idx);
        float* po = partial_o + p_slot * 256u;
        po[tid] = 0.0f;
        po[tid + 128] = 0.0f;
        if (tid == 0) {
          partial_m[p_slot] = -INFINITY;
          partial_l[p_slot] = 0.0f;
        }
      }
    }
    return;
  }

  __shared__ __align__(128) nv_bfloat16 sQ[16 * 256];      //  8,192 B
  __shared__ __align__(128) nv_bfloat16 sK[32 * 256];      // 16,384 B
  __shared__ __align__(128) nv_bfloat16 sV[32 * 256];      // 16,384 B
  __shared__ __align__(16) float sScores[16 * 32];         //  2,048 B
  __shared__ __align__(16) nv_bfloat16 sP[16 * 32];        //  1,024 B
  __shared__ __align__(16) long long sSlots[2][32];        //    512 B
  __shared__ float sRowMax[16];
  __shared__ float sRowSum[16];
  __shared__ float sPrevScale[16];
  __shared__ unsigned int sAnyValid[2];

  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;

  // Stage Q[h_base .. h_base+15, 0..255] ONCE into sQ.
  const nv_bfloat16* q_base_ptr =
      q_in + static_cast<size_t>(q_idx) * static_cast<size_t>(q_row_stride) +
      static_cast<size_t>(h_base) * 256u;
  {
    const int r0 = tid >> 5;
    const int c8 = tid & 31;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = r0 + i * 4;
      const bool ok = (static_cast<unsigned int>(r) < n_h);
      const nv_bfloat16* gp = ok ? (q_base_ptr + static_cast<size_t>(r) * 256u + c8 * 8) : q_base_ptr;
      ptx_cp_async16_cg_zfill(&sQ[nc_swiz256(r, c8)], gp, ok);
    }
    ptx_cp_commit();
  }
  if (tid < 16) {
    sRowMax[tid] = -INFINITY;
    sRowSum[tid] = 0.0f;
  }

  const int* tk_row = USE_SPARSE
      ? (topk_indices + static_cast<size_t>(q_idx) * static_cast<size_t>(topk))
      : nullptr;

  auto resolve_tile_slots = [&](unsigned int kb, int buf) {
    if (tid < 32) {
      long long slot = -1LL;
      const unsigned int idx = kb + static_cast<unsigned int>(tid);
      if (idx < s_end) {
        if constexpr (USE_SPARSE) {
          const int kp = __ldg(tk_row + idx);
          if (kp >= 0 && kp <= q_pos) {
            slot = nc_dsa_resolve_kv_slot(
                kp, seq_id, block_tables, block_size, b_shift, b_mask,
                num_pages, max_blocks, num_seqs);
          }
        } else {
          slot = nc_dsa_resolve_kv_slot(
              static_cast<int>(idx), seq_id, block_tables, block_size, b_shift, b_mask,
              num_pages, max_blocks, num_seqs);
        }
      }
      sSlots[buf][tid] = slot;
      const unsigned int vm = __ballot_sync(0xFFFFFFFFu, slot >= 0LL);
      if (tid == 0) {
        sAnyValid[buf] = (vm != 0u) ? 1u : 0u;
      }
    }
  };

  // Find first valid tile in [s_begin, s_end).
  unsigned int k_base = s_begin;
  int cur = 0;
  while (k_base < s_end) {
    resolve_tile_slots(k_base, cur);
    __syncthreads();
    if (sAnyValid[cur] != 0u) {
      break;
    }
    k_base += 32u;
    __syncthreads();
  }
  ptx_cp_wait<0>();
  __syncthreads();

  float accO[8][4];
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    accO[t][0] = 0.0f; accO[t][1] = 0.0f; accO[t][2] = 0.0f; accO[t][3] = 0.0f;
  }

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int q_ld_r = lane & 15;
  const int q_ld_c8_base = (lane >> 4) & 1;
  const int k_ld_r0 = warp * 8 + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;
  const int sm_row = tid >> 3;
  const int sm_t = tid & 7;
  const int sm_col0 = sm_t * 4;

  if (k_base < s_end) {
    nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sK, sSlots[cur], key_cache, tid);
  }

  while (k_base < s_end) {
    nc_dsa_tc_finish_kv_128t<KV_FMT>(sK, sSlots[cur], k_scales, tid);

    // Start V gather into sV (overlapped with QK MMA + Softmax).
    nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sV, sSlots[cur], value_cache, tid);

    // QK MMA: warp w computes 16 x 8 slice [0..15, w*8 .. w*8+7].
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
    for (int kt = 0; kt < 16; ++kt) {
      unsigned int a0, a1, a2, a3;
      ptx_ldmatrix_x4(a0, a1, a2, a3, &sQ[nc_swiz256(q_ld_r, q_ld_c8_base + kt * 2)]);
      unsigned int b0, b1;
      ptx_ldmatrix_x2(b0, b1, &sK[nc_swiz256(k_ld_r0, k_ld_c8_base + kt * 2)]);
      ptx_mma_m16n8k16_bf16_v(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1);
    }
    const int n_col = warp * 8 + 2 * tid_in_grp;
    sScores[group_id * 32 + n_col] = s0;
    sScores[group_id * 32 + n_col + 1] = s1;
    sScores[(group_id + 8) * 32 + n_col] = s2;
    sScores[(group_id + 8) * 32 + n_col + 1] = s3;
    __syncthreads();

    // Online FP32 Softmax (8 consecutive lanes per row) + prefetch next tile's slots.
    const int nxt = cur ^ 1;
    unsigned int next_kb = k_base + 32u;
    if (next_kb < s_end) {
      resolve_tile_slots(next_kb, nxt);
    } else if (tid == 0) {
      sAnyValid[nxt] = 0u;
    }

    unsigned int allowed = 0u;
    float sc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = sm_col0 + j;
      if (sSlots[cur][c] >= 0LL) {
        allowed |= (1u << j);
        sc[j] = sScores[sm_row * 32 + c] * sm_scale;
      } else {
        sc[j] = -INFINITY;
      }
    }
    float local_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 1));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 2));
    local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, 4));

    const float prev_max = sRowMax[sm_row];
    const float next_max = fmaxf(prev_max, local_max);

    float prob[4];
    float local_sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      prob[j] = (((allowed >> j) & 1u) && next_max > -INFINITY)
          ? expf(sc[j] - next_max)
          : 0.0f;
      local_sum += prob[j];
    }
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 1);
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 2);
    local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, 4);

    if (sm_t == 0) {
      const float rsc =
          (next_max == -INFINITY || prev_max == -INFINITY || next_max == prev_max)
              ? 1.0f
              : expf(prev_max - next_max);
      sPrevScale[sm_row] = rsc;
      sRowSum[sm_row] = fmaf(sRowSum[sm_row], rsc, local_sum);
      sRowMax[sm_row] = next_max;
    }
    const int p_c8 = sm_col0 >> 3;
    const int p_off = sm_col0 & 7;
    const int p_idx = nc_swiz32(sm_row, p_c8) + p_off;
    uint2 p_u2;
    p_u2.x = nc_pack_bf16x2(prob[0], prob[1]);
    p_u2.y = nc_pack_bf16x2(prob[2], prob[3]);
    *reinterpret_cast<uint2*>(&sP[p_idx]) = p_u2;

    nc_dsa_tc_finish_kv_128t<KV_FMT>(sV, sSlots[cur], v_scales, tid);

    // Rare hole-skip loop if next tile had no valid slots.
    while (next_kb < s_end && sAnyValid[nxt] == 0u) {
      __syncthreads();
      next_kb += 32u;
      if (next_kb < s_end) {
        resolve_tile_slots(next_kb, nxt);
        __syncthreads();
      }
    }

    // Start next K gather into sK (overlapped with PV MMA!).
    if (next_kb < s_end) {
      nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sK, sSlots[nxt], key_cache, tid);
    }

    // Rescale accO and compute PV MMA: warp w computes 16 x 64 cols [w*64 .. w*64+63].
    const float alpha0 = sPrevScale[group_id];
    const float alpha1 = sPrevScale[group_id + 8];
    if (alpha0 != 1.0f) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
      }
    }
    if (alpha1 != 1.0f) {
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned int p0, p1, p2, p3;
      ptx_ldmatrix_x4(p0, p1, p2, p3, &sP[nc_swiz32(q_ld_r, q_ld_c8_base + ks * 2)]);
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        const int c8 = warp * 8 + dt * 2 + v_ld_c8_base;
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[nc_swiz256(vr, c8)]);
        const int t0 = dt * 2;
        const int t1 = dt * 2 + 1;
        ptx_mma_m16n8k16_bf16_v(
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
            p0, p1, p2, p3, b0, b1);
        ptx_mma_m16n8k16_bf16_v(
            accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
            p0, p1, p2, p3, b2, b3);
      }
    }

    k_base = next_kb;
    cur = nxt;
  }

  // Write final BF16 output (k_splits == 1) or FP32 split-K partials (k_splits > 1).
  const unsigned int h0 = h_base + static_cast<unsigned int>(group_id);
  const unsigned int h1 = h_base + static_cast<unsigned int>(group_id + 8);
  const int d_base = warp * 64 + 2 * tid_in_grp;

  if (k_splits == 1u) {
    const float inv0 = (sRowSum[group_id] > 0.0f) ? (1.0f / sRowSum[group_id]) : 0.0f;
    const float inv1 = (sRowSum[group_id + 8] > 0.0f) ? (1.0f / sRowSum[group_id + 8]) : 0.0f;

    if (h0 < H_q) {
      const size_t ml_slot0 =
          static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
          static_cast<size_t>(h0);
      if (partial_o != nullptr) {
        float* po0 = partial_o + ml_slot0 * 256u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          *reinterpret_cast<float2*>(po0 + d_base + t * 8) =
              make_float2(accO[t][0] * inv0, accO[t][1] * inv0);
        }
      } else {
        nv_bfloat16* dst0 = out + ml_slot0 * 256u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          *reinterpret_cast<unsigned int*>(dst0 + d_base + t * 8) =
              nc_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
        }
      }
      if (partial_m != nullptr && partial_l != nullptr &&
          warp == 0 && tid_in_grp == 0) {
        partial_m[ml_slot0] = sRowMax[group_id];
        partial_l[ml_slot0] = sRowSum[group_id];
      }
    }
    if (h1 < H_q) {
      const size_t ml_slot1 =
          static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
          static_cast<size_t>(h1);
      if (partial_o != nullptr) {
        float* po1 = partial_o + ml_slot1 * 256u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          *reinterpret_cast<float2*>(po1 + d_base + t * 8) =
              make_float2(accO[t][2] * inv1, accO[t][3] * inv1);
        }
      } else {
        nv_bfloat16* dst1 = out + ml_slot1 * 256u;
#pragma unroll
        for (int t = 0; t < 8; ++t) {
          *reinterpret_cast<unsigned int*>(dst1 + d_base + t * 8) =
              nc_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
        }
      }
      if (partial_m != nullptr && partial_l != nullptr &&
          warp == 0 && tid_in_grp == 0) {
        partial_m[ml_slot1] = sRowMax[group_id + 8];
        partial_l[ml_slot1] = sRowSum[group_id + 8];
      }
    }
  } else {
    if (h0 < H_q) {
      const size_t p_slot0 =
          (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + h0) *
              static_cast<size_t>(k_splits) +
          static_cast<size_t>(split_idx);
      float* po0 = partial_o + p_slot0 * 256u;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        *reinterpret_cast<float2*>(po0 + d_base + t * 8) =
            make_float2(accO[t][0], accO[t][1]);
      }
      if (warp == 0 && tid_in_grp == 0) {
        partial_m[p_slot0] = sRowMax[group_id];
        partial_l[p_slot0] = sRowSum[group_id];
      }
    }
    if (h1 < H_q) {
      const size_t p_slot1 =
          (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + h1) *
              static_cast<size_t>(k_splits) +
          static_cast<size_t>(split_idx);
      float* po1 = partial_o + p_slot1 * 256u;
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        *reinterpret_cast<float2*>(po1 + d_base + t * 8) =
            make_float2(accO[t][2], accO[t][3]);
      }
      if (warp == 0 && tid_in_grp == 0) {
        partial_m[p_slot1] = sRowMax[group_id + 8];
        partial_l[p_slot1] = sRowSum[group_id + 8];
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernel 13: Prefill Dense Causal Tensor Core MQA (`m16n8k16`, BF16/Int8/FP8)
//   BR = 64 (4 query tokens x 16-head slice), BC = 32, D = 256, 4 warps (128t).
//   2-stage cp.async double-buffered sK + sV + sQ_hi + sSlots[2][32]
//   (49,664 B dynamic SMEM -> 2 CTAs/SM on Ampere/Ada/Blackwell with 100% carveout).
//   Each warp owns 1 query token (16 heads) -> uniform q_pos across the warp!
//   Handles arbitrary H_q >= 1, arbitrary block_size >= 1, and mixed-seq fallback.
// Grid: (ceil(Q / 4), ceil(H_q / 16), 1), Block: (128, 1, 1)
// ============================================================================
template <int KV_FMT>
__global__ __launch_bounds__(128, 2) void nc_dsa_paged_mqa_prefill_dense_tc_cuda(
    const nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ key_cache,
    const void* __restrict__ value_cache,
    const void* __restrict__ k_scales,
    const void* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ q_seq_ids,
    const int* __restrict__ q_positions,
    nv_bfloat16* __restrict__ out,
    unsigned int Q,
    unsigned int H_q,
    unsigned int block_size,
    unsigned int num_pages,
    unsigned int max_blocks,
    unsigned int num_seqs,
    unsigned int max_keys,
    float sm_scale,
    unsigned long long q_row_stride) {
  extern __shared__ char smem_raw[];
  nv_bfloat16* sQ_hi = reinterpret_cast<nv_bfloat16*>(smem_raw);               // 16,384 B
  nv_bfloat16* sK = reinterpret_cast<nv_bfloat16*>(smem_raw + 16384);          // 16,384 B
  nv_bfloat16* sV = reinterpret_cast<nv_bfloat16*>(smem_raw + 32768);          // 16,384 B
  long long* sSlots0 = reinterpret_cast<long long*>(smem_raw + 49152);         //    256 B
  long long* sSlots1 = reinterpret_cast<long long*>(smem_raw + 49408);         //    256 B

  const unsigned int tile_q0 = (gridDim.x - 1u - blockIdx.x) * 4u;
  const unsigned int h_base = blockIdx.y * 16u;
  if (tile_q0 >= Q || h_base >= H_q) {
    return;
  }
  const unsigned int active_rows = min(4u, Q - tile_q0);
  const unsigned int n_h = min(16u, H_q - h_base);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int b_shift = nc_dsa_pow2_shift(block_size);
  const unsigned int b_mask = block_size - 1u;

  const int seq0 = __ldg(q_seq_ids + tile_q0);
  bool same_seq = (seq0 >= 0 && static_cast<unsigned int>(seq0) < num_seqs);
  int q_pos_local[4] = {-1, -1, -1, -1};
  unsigned int max_num_keys = 0u;
  for (unsigned int r = 0u; r < active_rows; ++r) {
    if (__ldg(q_seq_ids + tile_q0 + r) != seq0) {
      same_seq = false;
    }
    const int qp = __ldg(q_positions + tile_q0 + r);
    q_pos_local[r] = qp;
    if (qp >= 0) {
      max_num_keys = max(max_num_keys, min(static_cast<unsigned int>(qp) + 1u, max_keys));
    }
  }

  // Mixed-sequence packed batch or invalid seq0 fallback: warp w handles token w!
  if (!same_seq) {
    if (static_cast<unsigned int>(warp) >= active_rows) {
      return;
    }
    const unsigned int q_idx = tile_q0 + static_cast<unsigned int>(warp);
    const int sid = __ldg(q_seq_ids + q_idx);
    const int qp = q_pos_local[warp];
    const unsigned int nk =
        (qp >= 0 && sid >= 0 && static_cast<unsigned int>(sid) < num_seqs)
            ? min(static_cast<unsigned int>(qp) + 1u, max_keys)
            : 0u;
    for (unsigned int hl = 0u; hl < n_h; hl += 2u) {
      const unsigned int nh2 = min(2u, n_h - hl);
      float q_reg[2][8];
      float o_acc[2][8];
      float max_sc[2] = {-INFINITY, -INFINITY};
      float sum_ex[2] = {0.0f, 0.0f};
      float kvreg[8];
#pragma unroll
      for (unsigned int h = 0u; h < 2u; ++h) {
        if (h < nh2) {
          const size_t q_off =
              static_cast<size_t>(q_idx) * static_cast<size_t>(q_row_stride) +
              static_cast<size_t>(h_base + hl + h) * 256u +
              static_cast<size_t>(lane * 8);
          const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q_in + q_off));
          const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
          const float2 f0 = __bfloat1622float2(qb[0]);
          const float2 f1 = __bfloat1622float2(qb[1]);
          const float2 f2 = __bfloat1622float2(qb[2]);
          const float2 f3 = __bfloat1622float2(qb[3]);
          q_reg[h][0] = f0.x; q_reg[h][1] = f0.y;
          q_reg[h][2] = f1.x; q_reg[h][3] = f1.y;
          q_reg[h][4] = f2.x; q_reg[h][5] = f2.y;
          q_reg[h][6] = f3.x; q_reg[h][7] = f3.y;
        } else {
#pragma unroll
          for (int j = 0; j < 8; ++j) q_reg[h][j] = 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) o_acc[h][j] = 0.0f;
      }
      for (unsigned int kp = 0u; kp < nk; ++kp) {
        const long long slot = nc_dsa_resolve_kv_slot(
            static_cast<int>(kp), sid, block_tables,
            block_size, b_shift, b_mask, num_pages, max_blocks, num_seqs);
        if (slot >= 0LL) {
          nc_dsa_mqa_accum_key_2h<KV_FMT>(
              static_cast<unsigned long long>(slot), key_cache, value_cache,
              k_scales, v_scales, sm_scale, nh2, q_reg, kvreg,
              o_acc, max_sc, sum_ex, static_cast<unsigned int>(lane));
        }
      }
#pragma unroll
      for (unsigned int h = 0u; h < 2u; ++h) {
        if (h < nh2) {
          const float inv = (sum_ex[h] > 0.0f) ? (1.0f / sum_ex[h]) : 0.0f;
          const size_t o_off =
              (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) +
               static_cast<size_t>(h_base + hl + h)) *
                  256u +
              static_cast<size_t>(lane * 8);
          uint4 out_u4;
          out_u4.x = nc_pack_bf16x2(o_acc[h][0] * inv, o_acc[h][1] * inv);
          out_u4.y = nc_pack_bf16x2(o_acc[h][2] * inv, o_acc[h][3] * inv);
          out_u4.z = nc_pack_bf16x2(o_acc[h][4] * inv, o_acc[h][5] * inv);
          out_u4.w = nc_pack_bf16x2(o_acc[h][6] * inv, o_acc[h][7] * inv);
          *reinterpret_cast<uint4*>(out + o_off) = out_u4;
        }
      }
    }
    return;
  }

  if (max_num_keys == 0u) {
    for (unsigned int r = 0u; r < active_rows; ++r) {
      nv_bfloat16* o_base =
          out + (static_cast<size_t>(tile_q0 + r) * static_cast<size_t>(H_q) + h_base) * 256u;
      const unsigned int total_elems = n_h * 256u;
      for (unsigned int i = static_cast<unsigned int>(tid); i < total_elems; i += 128u) {
        o_base[i] = __float2bfloat16_rn(0.0f);
      }
    }
    return;
  }

  // Stage Q_lo[64, 128] temporarily into sK and Q_hi[64, 128] into sQ_hi.
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int idx = tid + i * 128;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const unsigned int lq = static_cast<unsigned int>(r >> 4);
    const unsigned int lh = static_cast<unsigned int>(r & 15);
    const bool ok = (lq < active_rows) && (lh < n_h);
    const nv_bfloat16* row_ptr = ok
        ? (q_in + static_cast<size_t>(tile_q0 + lq) * static_cast<size_t>(q_row_stride) +
           static_cast<size_t>(h_base + lh) * 256u)
        : q_in;
    ptx_cp_async16_cg_zfill(&sK[nc_swiz128(r, c8)], row_ptr + c8 * 8, ok);
    ptx_cp_async16_cg_zfill(&sQ_hi[nc_swiz128(r, c8)], row_ptr + (c8 + 16) * 8, ok);
  }
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  unsigned int q_lo[8][4];
  const int q_ld_r = warp * 16 + (lane & 15);
  const int q_ld_c8_base = (lane >> 4) & 1;
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
    ptx_ldmatrix_x4(
        q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3],
        &sK[nc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
  }
  __syncthreads();

  auto resolve_dense_slots = [&](unsigned int k_base, long long* s_dst) {
    if (tid < 32) {
      const unsigned int kp = k_base + static_cast<unsigned int>(tid);
      long long slot = -1LL;
      if (kp < max_num_keys) {
        slot = nc_dsa_resolve_kv_slot(
            static_cast<int>(kp), seq0, block_tables,
            block_size, b_shift, b_mask, num_pages, max_blocks, num_seqs);
      }
      s_dst[tid] = slot;
    }
  };

)cuda"
R"cuda(
  const unsigned int num_tiles = (max_num_keys + 31u) / 32u;
  resolve_dense_slots(0u, sSlots0);
  __syncthreads();
  nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sK, sSlots0, key_cache, tid);

  float accO[32][4];
#pragma unroll
  for (int t = 0; t < 32; ++t) {
    accO[t][0] = 0.0f; accO[t][1] = 0.0f; accO[t][2] = 0.0f; accO[t][3] = 0.0f;
  }
  float m_row0 = -INFINITY;
  float m_row1 = -INFINITY;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int q_pos_w = (static_cast<unsigned int>(warp) < active_rows) ? q_pos_local[warp] : -1;
  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = (lane >> 4) & 1;

  for (unsigned int tile = 0u; tile < num_tiles; ++tile) {
    const unsigned int k_start = tile * 32u;
    long long* s_cur = ((tile & 1u) == 0u) ? sSlots0 : sSlots1;
    long long* s_nxt = ((tile & 1u) == 0u) ? sSlots1 : sSlots0;

    nc_dsa_tc_finish_kv_128t<KV_FMT>(sK, s_cur, k_scales, tid);

    // Start V gather into sV (overlapped with QK MMA + Softmax).
    nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sV, s_cur, value_cache, tid);

    // Pre-resolve next tile's slots into s_nxt (published by V wait __syncthreads!).
    if (tile + 1u < num_tiles) {
      resolve_dense_slots(k_start + 32u, s_nxt);
    }

    float s_acc[4][4] = {};
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int c8 = k_ld_c8_base + kt * 2;
      unsigned int b0, b1, b2, b3;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[nc_swiz256(k_ld_r0, c8)]);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b2, b3);
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[nc_swiz256(k_ld_r0 + 16, c8)]);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3],
          q_lo[kt][0], q_lo[kt][1], q_lo[kt][2], q_lo[kt][3], b2, b3);
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      unsigned int a0, a1, a2, a3;
      ptx_ldmatrix_x4(
          a0, a1, a2, a3, &sQ_hi[nc_swiz128(q_ld_r, q_ld_c8_base + kt * 2)]);
      const int c8 = k_ld_c8_base + 16 + kt * 2;
      unsigned int b0, b1, b2, b3;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[nc_swiz256(k_ld_r0, c8)]);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3], a0, a1, a2, a3, b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3], a0, a1, a2, a3, b2, b3);
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[nc_swiz256(k_ld_r0 + 16, c8)]);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[2][0], s_acc[2][1], s_acc[2][2], s_acc[2][3], a0, a1, a2, a3, b0, b1);
      ptx_mma_m16n8k16_bf16_v(
          s_acc[3][0], s_acc[3][1], s_acc[3][2], s_acc[3][3], a0, a1, a2, a3, b2, b3);
    }

    float local_max0 = -INFINITY;
    float local_max1 = -INFINITY;
    unsigned int valid_bits = 0u;
    const unsigned int q_lim =
        (q_pos_w >= 0) ? min(static_cast<unsigned int>(q_pos_w) + 1u, max_keys) : 0u;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int lc0 = nt * 8 + 2 * tid_in_grp;
      const int lc1 = lc0 + 1;
      const bool ok0 = (k_start + static_cast<unsigned int>(lc0) < q_lim) && (s_cur[lc0] >= 0LL);
      const bool ok1 = (k_start + static_cast<unsigned int>(lc1) < q_lim) && (s_cur[lc1] >= 0LL);
      if (ok0) valid_bits |= (1u << (nt * 2));
      if (ok1) valid_bits |= (1u << (nt * 2 + 1));
      s_acc[nt][0] = ok0 ? (s_acc[nt][0] * sm_scale) : -INFINITY;
      s_acc[nt][1] = ok1 ? (s_acc[nt][1] * sm_scale) : -INFINITY;
      s_acc[nt][2] = ok0 ? (s_acc[nt][2] * sm_scale) : -INFINITY;
      s_acc[nt][3] = ok1 ? (s_acc[nt][3] * sm_scale) : -INFINITY;
      local_max0 = fmaxf(local_max0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
      local_max1 = fmaxf(local_max1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
    }
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
    local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
    local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

    const float new_m0 = fmaxf(m_row0, local_max0);
    const float new_m1 = fmaxf(m_row1, local_max1);
    const float alpha0 = (m_row0 > -INFINITY && new_m0 > -INFINITY)
        ? ((new_m0 == m_row0) ? 1.0f : expf(m_row0 - new_m0))
        : 0.0f;
    const float alpha1 = (m_row1 > -INFINITY && new_m1 > -INFINITY)
        ? ((new_m1 == m_row1) ? 1.0f : expf(m_row1 - new_m1))
        : 0.0f;

    float local_sum0 = 0.0f;
    float local_sum1 = 0.0f;
    unsigned int p_frag[2][4];
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int nt0 = ks * 2;
      const int nt1 = ks * 2 + 1;
      const bool v0 = ((valid_bits >> (nt0 * 2)) & 1u) != 0u;
      const bool v1 = ((valid_bits >> (nt0 * 2 + 1)) & 1u) != 0u;
      const bool v2 = ((valid_bits >> (nt1 * 2)) & 1u) != 0u;
      const bool v3 = ((valid_bits >> (nt1 * 2 + 1)) & 1u) != 0u;
      const float p00 = (v0 && new_m0 > -INFINITY) ? expf(s_acc[nt0][0] - new_m0) : 0.0f;
      const float p01 = (v1 && new_m0 > -INFINITY) ? expf(s_acc[nt0][1] - new_m0) : 0.0f;
      const float p10 = (v0 && new_m1 > -INFINITY) ? expf(s_acc[nt0][2] - new_m1) : 0.0f;
      const float p11 = (v1 && new_m1 > -INFINITY) ? expf(s_acc[nt0][3] - new_m1) : 0.0f;
      const float p02 = (v2 && new_m0 > -INFINITY) ? expf(s_acc[nt1][0] - new_m0) : 0.0f;
      const float p03 = (v3 && new_m0 > -INFINITY) ? expf(s_acc[nt1][1] - new_m0) : 0.0f;
      const float p12 = (v2 && new_m1 > -INFINITY) ? expf(s_acc[nt1][2] - new_m1) : 0.0f;
      const float p13 = (v3 && new_m1 > -INFINITY) ? expf(s_acc[nt1][3] - new_m1) : 0.0f;
      local_sum0 += (p00 + p01) + (p02 + p03);
      local_sum1 += (p10 + p11) + (p12 + p13);
      p_frag[ks][0] = nc_pack_bf16x2(p00, p01);
      p_frag[ks][1] = nc_pack_bf16x2(p10, p11);
      p_frag[ks][2] = nc_pack_bf16x2(p02, p03);
      p_frag[ks][3] = nc_pack_bf16x2(p12, p13);
    }
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
    local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
    local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

    if (alpha0 != 1.0f) {
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        accO[t][0] *= alpha0;
        accO[t][1] *= alpha0;
      }
    }
    if (alpha1 != 1.0f) {
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        accO[t][2] *= alpha1;
        accO[t][3] *= alpha1;
      }
    }
    l_row0 = fmaf(l_row0, alpha0, local_sum0);
    l_row1 = fmaf(l_row1, alpha1, local_sum1);
    m_row0 = new_m0;
    m_row1 = new_m1;

    nc_dsa_tc_finish_kv_128t<KV_FMT>(sV, s_cur, v_scales, tid);

    // Start next K gather into sK (overlapped with PV MMA!).
    if (tile + 1u < num_tiles) {
      nc_dsa_tc_gather_kv_128t_issue<KV_FMT>(sK, s_nxt, key_cache, tid);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int vr = ks * 16 + v_ld_r0;
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) {
        const int c8 = v_ld_c8_base + dt * 2;
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[nc_swiz256(vr, c8)]);
        const int t0 = dt * 2;
        const int t1 = dt * 2 + 1;
        ptx_mma_m16n8k16_bf16_v(
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b0, b1);
        ptx_mma_m16n8k16_bf16_v(
            accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
            p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3], b2, b3);
      }
    }
  }

  if (static_cast<unsigned int>(warp) < active_rows) {
    const unsigned int q_idx = tile_q0 + static_cast<unsigned int>(warp);
    const unsigned int h0 = h_base + static_cast<unsigned int>(group_id);
    const unsigned int h1 = h_base + static_cast<unsigned int>(group_id + 8);
    const float inv0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : 0.0f;
    const float inv1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : 0.0f;
    if (h0 < H_q) {
      nv_bfloat16* dst0 =
          out + (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + h0) * 256u;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(dst0 + t * 8 + 2 * tid_in_grp) =
            nc_pack_bf16x2(accO[t][0] * inv0, accO[t][1] * inv0);
      }
    }
    if (h1 < H_q) {
      nv_bfloat16* dst1 =
          out + (static_cast<size_t>(q_idx) * static_cast<size_t>(H_q) + h1) * 256u;
#pragma unroll
      for (int t = 0; t < 32; ++t) {
        *reinterpret_cast<unsigned int*>(dst1 + t * 8 + 2 * tid_in_grp) =
            nc_pack_bf16x2(accO[t][2] * inv1, accO[t][3] * inv1);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Kernels 14, 15, 16: Multi-Lane Flat+Overlay DSA Indexer & MQA (MTP Draft)
//   Batched up to 8 lanes per launch via DsaPtrArray8 / DsaU32Array8:
//   ZERO overlay concats, ZERO per-lane Q slices, ZERO final concatenate_many.
// ============================================================================
struct DsaPtrArray8 {
  unsigned long long p[8];
};

struct DsaU32Array8 {
  unsigned int v[8];
};

// Kernel 14: Multi-Lane Flat+Overlay Indexer Scorer (half-warp 16-lane)
//   Grid: (ceil(max_sparse_keys / 32), L, 1), Block: (256, 1, 1)
template <bool W_F32, bool IDX_FP8>
__global__ __launch_bounds__(256, 2) void nc_dsa_flat_overlay_indexer_score_lanes_cuda(
    const nv_bfloat16* __restrict__ q_idx,
    const void* __restrict__ weights,
    DsaPtrArray8 k_base_ptrs,
    DsaPtrArray8 ks_base_ptrs,
    DsaPtrArray8 ov_k_ptrs,
    DsaPtrArray8 ov_ks_ptrs,
    DsaU32Array8 base_lens_chunk,
    float* __restrict__ scores,
    unsigned int L,
    unsigned int b0,
    unsigned int ov_len,
    unsigned int H_idx,
    unsigned int topk,
    unsigned int score_stride,
    float scale,
    unsigned int fp8_round_q) {
  __shared__ __align__(16) nv_bfloat16 sQ[kNcDsaSharedQMaxRows * 128u];
  __shared__ float sOut[32];

  const unsigned int local_b = blockIdx.y;
  if (local_b >= L) {
    return;
  }
  const unsigned int global_b = b0 + local_b;
  const unsigned int base_len = base_lens_chunk.v[local_b];
  const unsigned int num_keys = base_len + ov_len;
  const unsigned int s_base = blockIdx.x * 32u;
  if (num_keys <= topk || s_base >= num_keys) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int hw = tid >> 4;
  const int lane16 = tid & 15;
  const unsigned int hw_mask = (hw & 1) ? 0xFFFF0000u : 0x0000FFFFu;
  const size_t q_row_base = static_cast<size_t>(global_b) * static_cast<size_t>(H_idx);
  const size_t w_row_base = static_cast<size_t>(global_b) * static_cast<size_t>(H_idx);
  const size_t score_row =
      static_cast<size_t>(global_b) * static_cast<size_t>(score_stride);

  const unsigned char* kb_u8 =
      reinterpret_cast<const unsigned char*>(k_base_ptrs.p[local_b]);
  const nv_bfloat16* kb_bf =
      reinterpret_cast<const nv_bfloat16*>(k_base_ptrs.p[local_b]);
  const unsigned char* ksb_u8 =
      reinterpret_cast<const unsigned char*>(ks_base_ptrs.p[local_b]);

  auto load_key_ptr = [&](unsigned int k_pos, unsigned char& out_scale) -> const void* {
    out_scale = 0u;
    if (k_pos < base_len) {
      if constexpr (IDX_FP8) {
        out_scale = __ldg(ksb_u8 + k_pos);
        return kb_u8 + static_cast<size_t>(k_pos) * 128u;
      } else {
        return kb_bf + static_cast<size_t>(k_pos) * 128u;
      }
    }
    const unsigned int ov_idx = k_pos - base_len;
    if (ov_idx < ov_len) {
      if constexpr (IDX_FP8) {
        out_scale = __ldg(
            reinterpret_cast<const unsigned char*>(ov_ks_ptrs.p[ov_idx]) + global_b);
        return reinterpret_cast<const unsigned char*>(ov_k_ptrs.p[ov_idx]) +
               static_cast<size_t>(global_b) * 128u;
      } else {
        return reinterpret_cast<const nv_bfloat16*>(ov_k_ptrs.p[ov_idx]) +
               static_cast<size_t>(global_b) * 128u;
      }
    }
    return nullptr;
  };

  if (H_idx == 4u) {
    float2 rq0[4], rq1[4], rq2[4], rq3[4];
    float rwh[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      const uint4 qu = __ldg(
          reinterpret_cast<const uint4*>(q_idx + (q_row_base + h) * 128u) + lane16);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      rq0[h] = __bfloat1622float2(qb[0]);
      rq1[h] = __bfloat1622float2(qb[1]);
      rq2[h] = __bfloat1622float2(qb[2]);
      rq3[h] = __bfloat1622float2(qb[3]);
      if (fp8_round_q != 0u) {
        nc_fp8_roundtrip_128_hw16(rq0[h], rq1[h], rq2[h], rq3[h], hw_mask);
      }
      rwh[h] = nc_dsa_read_weight<W_F32>(weights, w_row_base + h) * scale;
    }

#pragma unroll
    for (int step = 0; step < 2; ++step) {
      const unsigned int local_k = static_cast<unsigned int>(step * 16 + hw);
      const unsigned int k_pos = s_base + local_k;
      if (k_pos >= num_keys) {
        continue;
      }
      unsigned char k_scale_e = 0u;
      const void* kp = load_key_ptr(k_pos, k_scale_e);
      if (kp == nullptr) {
        if (lane16 == 0) {
          sOut[local_k] = 0.0f;
        }
        continue;
      }
      float2 k0, k1, k2, k3;
      float k_sc = 1.0f;
      if constexpr (IDX_FP8) {
        const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane16);
        k0 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x & 0xFFFFu));
        k1 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x >> 16u));
        k2 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y & 0xFFFFu));
        k3 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y >> 16u));
        k_sc = nc_decode_ue8m0_f32(k_scale_e);
      } else {
        const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kp) + lane16);
        const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
        k0 = __bfloat1622float2(kb[0]);
        k1 = __bfloat1622float2(kb[1]);
        k2 = __bfloat1622float2(kb[2]);
        k3 = __bfloat1622float2(kb[3]);
      }

      float total = 0.0f;
#pragma unroll
      for (int h = 0; h < 4; ++h) {
        float d = fmaf(rq0[h].x, k0.x, rq0[h].y * k0.y);
        d = fmaf(rq1[h].x, k1.x, fmaf(rq1[h].y, k1.y, d));
        d = fmaf(rq2[h].x, k2.x, fmaf(rq2[h].y, k2.y, d));
        d = fmaf(rq3[h].x, k3.x, fmaf(rq3[h].y, k3.y, d));
        d = nc_hw16_sum(d, hw_mask);
        if constexpr (IDX_FP8) {
          d *= k_sc;
        }
        total = fmaf(rwh[h], fmaxf(d, 0.0f), total);
      }
      if (lane16 == 0) {
        sOut[local_k] = total;
      }
    }
    __syncthreads();
    if (tid < 32) {
      const unsigned int k_pos = s_base + static_cast<unsigned int>(tid);
      if (k_pos < num_keys) {
        scores[score_row + k_pos] = sOut[tid];
      }
    }
    return;
  }

  const bool use_smem_q = (fp8_round_q != 0u) && (H_idx <= kNcDsaSharedQMaxRows);
  const bool inline_fp8 = (fp8_round_q != 0u) && !use_smem_q;
  if (use_smem_q) {
    nc_dsa_stage_q_fp8_smem(
        q_idx, sQ, q_row_base, H_idx, static_cast<unsigned int>(tid));
  }

#pragma unroll
  for (int step = 0; step < 2; ++step) {
    const unsigned int local_k = static_cast<unsigned int>(step * 16 + hw);
    const unsigned int k_pos = s_base + local_k;
    if (k_pos >= num_keys) {
      continue;
    }
    unsigned char k_scale_e = 0u;
    const void* kp = load_key_ptr(k_pos, k_scale_e);
    if (kp == nullptr) {
      if (lane16 == 0) {
        sOut[local_k] = 0.0f;
      }
      continue;
    }
    float2 k0, k1, k2, k3;
    float k_sc = 1.0f;
    if constexpr (IDX_FP8) {
      const uint2 ku = __ldg(reinterpret_cast<const uint2*>(kp) + lane16);
      k0 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x & 0xFFFFu));
      k1 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.x >> 16u));
      k2 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y & 0xFFFFu));
      k3 = nc_e4m3x2_to_f2(static_cast<unsigned short>(ku.y >> 16u));
      k_sc = nc_decode_ue8m0_f32(k_scale_e);
    } else {
      const uint4 ku = __ldg(reinterpret_cast<const uint4*>(kp) + lane16);
      const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
      k0 = __bfloat1622float2(kb[0]);
      k1 = __bfloat1622float2(kb[1]);
      k2 = __bfloat1622float2(kb[2]);
      k3 = __bfloat1622float2(kb[3]);
    }

    float total = 0.0f;
    for (unsigned int h = 0u; h < H_idx; ++h) {
      const uint4 qu = use_smem_q
          ? *(reinterpret_cast<const uint4*>(sQ + static_cast<size_t>(h) * 128u) + lane16)
          : __ldg(reinterpret_cast<const uint4*>(q_idx + (q_row_base + h) * 128u) + lane16);
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      float2 q0 = __bfloat1622float2(qb[0]);
      float2 q1 = __bfloat1622float2(qb[1]);
      float2 q2 = __bfloat1622float2(qb[2]);
      float2 q3 = __bfloat1622float2(qb[3]);
      if (inline_fp8) {
        nc_fp8_roundtrip_128_hw16(q0, q1, q2, q3, hw_mask);
      }
      float d = fmaf(q0.x, k0.x, q0.y * k0.y);
      d = fmaf(q1.x, k1.x, fmaf(q1.y, k1.y, d));
      d = fmaf(q2.x, k2.x, fmaf(q2.y, k2.y, d));
      d = fmaf(q3.x, k3.x, fmaf(q3.y, k3.y, d));
      d = nc_hw16_sum(d, hw_mask);
      if constexpr (IDX_FP8) {
        d *= k_sc;
      }
      const float wh = nc_dsa_read_weight<W_F32>(weights, w_row_base + h) * scale;
      total = fmaf(wh, fmaxf(d, 0.0f), total);
    }
    if (lane16 == 0) {
      sOut[local_k] = total;
    }
  }
  __syncthreads();
  if (tid < 32) {
    const unsigned int k_pos = s_base + static_cast<unsigned int>(tid);
    if (k_pos < num_keys) {
      scores[score_row + k_pos] = sOut[tid];
    }
  }
}

// Kernel 15: Multi-Lane Batched Radix-11 Top-K Selector (handles mixed dense & sparse lanes)
//   Grid: (L, 1, 1), Block: (tg_threads, 1, 1)
__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_lanes_cuda(
    const float* __restrict__ scores,
    int* __restrict__ out_topk,
    DsaU32Array8 total_lens_chunk,
    unsigned int L,
    unsigned int b0,
    unsigned int topk,
    unsigned int score_stride) {
  __shared__ NcRadix11Shared sh;
  const unsigned int local_b = blockIdx.x;
  if (local_b >= L) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int global_b = b0 + local_b;
  const unsigned int nb = total_lens_chunk.v[local_b];
  int* out_row = out_topk + static_cast<size_t>(global_b) * static_cast<size_t>(topk);

  if (nb <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? static_cast<int>(i) : -1;
    }
    return;
  }
  const float* s =
      scores + static_cast<size_t>(global_b) * static_cast<size_t>(score_stride);
  nc_radix11_select_contiguous<false>(
      s, nb, 0u, topk, tg_threads, out_row, nullptr, sh, tid, tid & 31u, tid >> 5u);
}
)cuda"
R"cuda(
// Kernel 15b: Multi-Lane Stage-1 Partitioned Radix-11 Top-K
//   Grid: (L, num_parts, 1), Block: (tg_part, 1, 1)
__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_part_lanes_cuda(
    const float* __restrict__ scores,
    int* __restrict__ cand_ids,
    unsigned int* __restrict__ cand_scores,
    DsaU32Array8 total_lens_chunk,
    unsigned int L,
    unsigned int b0,
    unsigned int topk,
    unsigned int max_keys,
    unsigned int score_stride,
    unsigned int num_parts) {
  __shared__ NcRadix11Shared sh;
  const unsigned int local_b = blockIdx.x;
  const unsigned int part = blockIdx.y;
  if (local_b >= L || part >= num_parts) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int global_b = b0 + local_b;
  const unsigned int nb = min(total_lens_chunk.v[local_b], max_keys);
  if (nb <= topk) {
    return;
  }

  const unsigned int chunk = (nb + num_parts - 1u) / num_parts;
  const unsigned int lo = min(part * chunk, nb);
  const unsigned int hi = min(lo + chunk, nb);
  const unsigned int chunk_len = hi - lo;
  const float* s_row =
      scores + static_cast<size_t>(global_b) * static_cast<size_t>(score_stride) + lo;

  const size_t out_base =
      (static_cast<size_t>(local_b) * static_cast<size_t>(num_parts) +
       static_cast<size_t>(part)) *
      static_cast<size_t>(topk);
  int* out_ids = cand_ids + out_base;
  unsigned int* out_sc = cand_scores + out_base;

  if (chunk_len <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      if (i < chunk_len) {
        out_ids[i] = static_cast<int>(lo + i);
        out_sc[i] = nc_float_to_ordered_u32(__ldg(s_row + i));
      } else {
        out_ids[i] = -1;
        out_sc[i] = 0u;
      }
    }
    return;
  }

  nc_radix11_select_contiguous<true>(
      s_row, chunk_len, lo, topk, tg_threads, out_ids, out_sc, sh,
      tid, tid & 31u, tid >> 5u);
}

// Kernel 15c: Multi-Lane Stage-2 Merge Radix-11 Top-K (handles mixed dense & sparse lanes)
//   Grid: (L, 1, 1), Block: (tg_merge, 1, 1)
__global__ __launch_bounds__(1024, 1) void nc_dsa_indexer_select_radix11_merge_lanes_cuda(
    const int* __restrict__ cand_ids,
    const unsigned int* __restrict__ cand_scores,
    int* __restrict__ out_topk,
    DsaU32Array8 total_lens_chunk,
    unsigned int L,
    unsigned int b0,
    unsigned int topk,
    unsigned int num_parts) {
  __shared__ NcRadix11Shared sh;
  const unsigned int local_b = blockIdx.x;
  if (local_b >= L) {
    return;
  }
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int tg_threads = blockDim.x;
  const unsigned int global_b = b0 + local_b;
  const unsigned int nb = total_lens_chunk.v[local_b];
  int* out_row =
      out_topk + static_cast<size_t>(global_b) * static_cast<size_t>(topk);

  if (nb <= topk) {
    for (unsigned int i = tid; i < topk; i += tg_threads) {
      out_row[i] = (i < nb) ? static_cast<int>(i) : -1;
    }
    return;
  }

  const unsigned int total_cands = num_parts * topk;
  const size_t cand_base =
      static_cast<size_t>(local_b) * static_cast<size_t>(total_cands);
  const int* cand_ids_row = cand_ids + cand_base;
  const unsigned int* cand_scores_row = cand_scores + cand_base;

  const unsigned int num_warps = tg_threads >> 5u;
  const unsigned int num_words = (total_cands + 31u) >> 5u;
  const unsigned int per = (num_words + num_warps - 1u) / num_warps;
  if (per <= kNcPass1RegCacheElems) {
    nc_radix11_merge_impl<true>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  } else {
    nc_radix11_merge_impl<false>(
        cand_ids_row, cand_scores_row, out_row, total_cands, topk, tg_threads,
        sh, tid, lane, warp);
  }
}
)cuda"
R"cuda(
// Kernel 16: Multi-Lane Flat+Overlay Split-K MQA (BF16, handles mixed dense/sparse & base_len == 0)
//   Grid: (L, head_groups, k_splits), Block: (256, 1, 1)
__device__ __forceinline__ void nc_dsa_flat_overlay_lanes_accum_key_2h(
    unsigned int key_pos,
    unsigned int global_b,
    const nv_bfloat16* __restrict__ k_base,
    const nv_bfloat16* __restrict__ v_base,
    const DsaPtrArray8& ov_k_ptrs,
    const DsaPtrArray8& ov_v_ptrs,
    unsigned int base_len,
    float sm_scale,
    unsigned int n_heads,
    const float (&q)[2][8],
    float (&o)[2][8],
    float (&max_score)[2],
    float (&sum_exp)[2],
    unsigned int lane) {
  const bool in_base = key_pos < base_len;
  const nv_bfloat16* k_ptr;
  const nv_bfloat16* v_ptr;
  if (in_base) {
    const size_t off = static_cast<size_t>(key_pos) * 256u + static_cast<size_t>(lane * 8u);
    k_ptr = k_base + off;
    v_ptr = v_base + off;
  } else {
    const unsigned int ov_idx = key_pos - base_len;
    const size_t off = static_cast<size_t>(global_b) * 256u + static_cast<size_t>(lane * 8u);
    k_ptr = reinterpret_cast<const nv_bfloat16*>(ov_k_ptrs.p[ov_idx]) + off;
    v_ptr = reinterpret_cast<const nv_bfloat16*>(ov_v_ptrs.p[ov_idx]) + off;
  }
  const uint4 ku = __ldg(reinterpret_cast<const uint4*>(k_ptr));
  const __nv_bfloat162* kb = reinterpret_cast<const __nv_bfloat162*>(&ku);
  const float2 k0 = __bfloat1622float2(kb[0]);
  const float2 k1 = __bfloat1622float2(kb[1]);
  const float2 k2 = __bfloat1622float2(kb[2]);
  const float2 k3 = __bfloat1622float2(kb[3]);

  float scores[2];
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      float d = q[h][0] * k0.x;
      d = fmaf(q[h][1], k0.y, d);
      d = fmaf(q[h][2], k1.x, d);
      d = fmaf(q[h][3], k1.y, d);
      d = fmaf(q[h][4], k2.x, d);
      d = fmaf(q[h][5], k2.y, d);
      d = fmaf(q[h][6], k3.x, d);
      d = fmaf(q[h][7], k3.y, d);
      scores[h] = nc_warp_sum(d) * sm_scale;
    }
  }

  const uint4 vu = __ldg(reinterpret_cast<const uint4*>(v_ptr));
  const __nv_bfloat162* vb = reinterpret_cast<const __nv_bfloat162*>(&vu);
  const float2 v0 = __bfloat1622float2(vb[0]);
  const float2 v1 = __bfloat1622float2(vb[1]);
  const float2 v2 = __bfloat1622float2(vb[2]);
  const float2 v3 = __bfloat1622float2(vb[3]);
  const float vreg[8] = {v0.x, v0.y, v1.x, v1.y, v2.x, v2.y, v3.x, v3.y};
#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const float sc = scores[h];
      const float new_max = fmaxf(max_score[h], sc);
      const float factor = (sum_exp[h] > 0.0f) ? expf(max_score[h] - new_max) : 0.0f;
      const float exp_sc = expf(sc - new_max);
      max_score[h] = new_max;
      sum_exp[h] = fmaf(sum_exp[h], factor, exp_sc);
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        o[h][j] = fmaf(o[h][j], factor, exp_sc * vreg[j]);
      }
    }
  }
}

template <bool USE_SPARSE>
__global__ __launch_bounds__(256, 2) void nc_dsa_flat_overlay_mqa_lanes_splitk_cuda(
    const nv_bfloat16* __restrict__ q_in,
    DsaPtrArray8 k_base_ptrs,
    DsaPtrArray8 v_base_ptrs,
    DsaPtrArray8 ov_k_ptrs,
    DsaPtrArray8 ov_v_ptrs,
    const int* __restrict__ topk_indices,
    DsaU32Array8 base_lens_chunk,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    unsigned int L,
    unsigned int b0,
    unsigned int H_q,
    unsigned int head_groups,
    unsigned int ov_len,
    unsigned int topk,
    unsigned int k_splits,
    float sm_scale,
    unsigned long long q_row_stride) {
  __shared__ float tg_o[8 * kNcDsaHeadDim];
  __shared__ float tg_max[8];
  __shared__ float tg_sum[8];

  const unsigned int local_b = blockIdx.x;
  const unsigned int head_group = blockIdx.y;
  const unsigned int split_idx = blockIdx.z;
  if (local_b >= L || head_group >= head_groups || split_idx >= k_splits) {
    return;
  }
  const unsigned int global_b = b0 + local_b;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const unsigned int h_base = head_group * 2u;
  const unsigned int n_heads = min(2u, H_q - h_base);
  const unsigned int base_len = base_lens_chunk.v[local_b];
  const unsigned int total_len = base_len + ov_len;
  const nv_bfloat16* k_base =
      reinterpret_cast<const nv_bfloat16*>(k_base_ptrs.p[local_b]);
  const nv_bfloat16* v_base =
      reinterpret_cast<const nv_bfloat16*>(v_base_ptrs.p[local_b]);

  float q_reg[2][8];
  float o_acc[2][8];
  float max_sc[2];
  float sum_ex[2];

#pragma unroll
  for (unsigned int h = 0u; h < 2u; ++h) {
    if (h < n_heads) {
      const size_t q_off =
          static_cast<size_t>(global_b) * static_cast<size_t>(q_row_stride) +
          static_cast<size_t>(h_base + h) * 256u +
          static_cast<size_t>(lane * 8u);
      const uint4 qu = __ldg(reinterpret_cast<const uint4*>(q_in + q_off));
      const __nv_bfloat162* qb = reinterpret_cast<const __nv_bfloat162*>(&qu);
      const float2 f0 = __bfloat1622float2(qb[0]);
      const float2 f1 = __bfloat1622float2(qb[1]);
      const float2 f2 = __bfloat1622float2(qb[2]);
      const float2 f3 = __bfloat1622float2(qb[3]);
      q_reg[h][0] = f0.x; q_reg[h][1] = f0.y;
      q_reg[h][2] = f1.x; q_reg[h][3] = f1.y;
      q_reg[h][4] = f2.x; q_reg[h][5] = f2.y;
      q_reg[h][6] = f3.x; q_reg[h][7] = f3.y;
    } else {
#pragma unroll
      for (int j = 0; j < 8; ++j) q_reg[h][j] = 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) o_acc[h][j] = 0.0f;
    max_sc[h] = -INFINITY;
    sum_ex[h] = 0.0f;
  }

  if (total_len > 0u) {
    if constexpr (USE_SPARSE) {
      if (total_len > topk) {
        const unsigned int chunk = (topk + k_splits - 1u) / k_splits;
        const unsigned int s_begin = min(split_idx * chunk, topk);
        const unsigned int s_end = min(s_begin + chunk, topk);
        const int* tk_row =
            topk_indices + static_cast<size_t>(global_b) * static_cast<size_t>(topk);
        for (unsigned int idx = s_begin + warp; idx < s_end; idx += 8u) {
          const int kp_i = __ldg(tk_row + idx);
          if (kp_i < 0) {
            continue;
          }
          const unsigned int kp = static_cast<unsigned int>(kp_i);
          if (kp >= total_len) {
            continue;
          }
          nc_dsa_flat_overlay_lanes_accum_key_2h(
              kp, global_b, k_base, v_base, ov_k_ptrs, ov_v_ptrs, base_len,
              sm_scale, n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
        }
      } else {
        const unsigned int chunk = (total_len + k_splits - 1u) / k_splits;
        const unsigned int k_begin = min(split_idx * chunk, total_len);
        const unsigned int k_end = min(k_begin + chunk, total_len);
        for (unsigned int kp = k_begin + warp; kp < k_end; kp += 8u) {
          nc_dsa_flat_overlay_lanes_accum_key_2h(
              kp, global_b, k_base, v_base, ov_k_ptrs, ov_v_ptrs, base_len,
              sm_scale, n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
        }
      }
    } else {
      const unsigned int chunk = (total_len + k_splits - 1u) / k_splits;
      const unsigned int k_begin = min(split_idx * chunk, total_len);
      const unsigned int k_end = min(k_begin + chunk, total_len);
      for (unsigned int kp = k_begin + warp; kp < k_end; kp += 8u) {
        nc_dsa_flat_overlay_lanes_accum_key_2h(
            kp, global_b, k_base, v_base, ov_k_ptrs, ov_v_ptrs, base_len,
            sm_scale, n_heads, q_reg, o_acc, max_sc, sum_ex, lane);
      }
    }
  }

  for (unsigned int h = 0u; h < n_heads; ++h) {
    if (lane == 0u) {
      tg_max[warp] = max_sc[h];
      tg_sum[warp] = sum_ex[h];
    }
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      tg_o[warp * kNcDsaHeadDim + lane * 8u + j] = o_acc[h][j];
    }
    __syncthreads();

    float g_max = -INFINITY;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        g_max = fmaxf(g_max, tg_max[s]);
      }
    }
    float total_sum = 0.0f;
    float total_o = 0.0f;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (tg_sum[s] > 0.0f) {
        const float f = expf(tg_max[s] - g_max);
        total_sum = fmaf(tg_sum[s], f, total_sum);
        total_o = fmaf(tg_o[s * kNcDsaHeadDim + tid], f, total_o);
      }
    }

    const unsigned int head = h_base + h;
    if (k_splits == 1u) {
      const float val = (total_sum > 0.0f) ? (total_o / total_sum) : 0.0f;
      const size_t base_qh =
          static_cast<size_t>(global_b) * static_cast<size_t>(H_q) +
          static_cast<size_t>(head);
      out[base_qh * 256u + tid] = __float2bfloat16_rn(val);
    } else {
      const size_t p_slot =
          (static_cast<size_t>(global_b) * static_cast<size_t>(H_q) +
           static_cast<size_t>(head)) *
              static_cast<size_t>(k_splits) +
          static_cast<size_t>(split_idx);
      partial_o[p_slot * 256u + tid] = total_o;
      if (tid == 0u) {
        partial_m[p_slot] = g_max;
        partial_l[p_slot] = total_sum;
      }
    }
    if (h + 1u < n_heads) {
      __syncthreads();
    }
  }
}
)cuda"
