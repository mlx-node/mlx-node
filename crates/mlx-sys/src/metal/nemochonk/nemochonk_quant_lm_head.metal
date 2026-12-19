// AOT MXFP8 Packing/Quantization, Resident-Budget BF16 Linear (+ optional
// ClampedReLU2 epilogue), BF16->F32 LM Head, and 2-Stage GPU Argmax (BF16 & MXFP8)
// for Mistral 5 / NemoChonk.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).

#include "nemochonk_abi.h"
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

namespace {

// Bit-exact match to MLX `fp8.h::fp8_e4m3` (round-to-nearest-even, saturating +-448).
inline uint8_t nc_qlm_fp8_e4m3_encode(float f) {
  const uint32_t fp8_max = 543u << 21u;
  const uint32_t denorm_mask = 141u << 23u;
  uint32_t f_bits = as_type<uint32_t>(f);
  const uint32_t sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  uint8_t bits;
  if (f_bits >= fp8_max) {
    bits = (f_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = as_type<uint32_t>(as_type<float>(f_bits) + as_type<float>(denorm_mask));
    bits = static_cast<uint8_t>(f_bits - denorm_mask);
  } else {
    const uint8_t mant_odd = static_cast<uint8_t>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<uint32_t>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<uint8_t>(f_bits >> 20u);
  }
  bits |= static_cast<uint8_t>(sign >> 24u);
  return bits;
}

inline half4 nc_qlm_fp8_e4m3_decode4_unscaled_h4(uint32_t word) {
  const ushort4 b = ushort4(as_type<uchar4>(word));
  const ushort4 v = b & ushort4(127u);
  const ushort4 sign_bit = (b & ushort4(128u)) << 8u;
  const ushort4 u = (v << 7u) | (((v + ushort4(1u)) >> 7u) << 14u) | sign_bit;
  return as_type<half4>(u);
}

inline float4 nc_qlm_fp8_e4m3_decode4_unscaled(uint32_t word) {
  return float4(nc_qlm_fp8_e4m3_decode4_unscaled_h4(word));
}

inline float4 nc_qlm_fp8_e4m3_decode4(uint32_t word) {
  return nc_qlm_fp8_e4m3_decode4_unscaled(word) * 256.0f;
}

inline float nc_qlm_decode_e8m0(uint8_t bits) {
  const uint u =
      (bits == 0u) ? 0x00400000u : ((bits == 0xFFu) ? 0x7FC00000u : (uint(bits) << 23u));
  return as_type<float>(u);
}

inline uint8_t nc_qlm_f32_to_e8m0(float s, thread float& s_eff) {
  if (!metal::isfinite(s)) {
    s_eff = 0.0f;
    return 0xFFu;
  }
  if (!(s > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float min_scale = as_type<float>(0x00400000u); // 2^-127
  if (s <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  const uint32_t bits = as_type<uint32_t>(s);
  uint32_t exp_byte = (bits >> 23u) & 0xFFu;
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = as_type<float>(exp_byte << 23u);
  return static_cast<uint8_t>(exp_byte);
}

inline uint8_t nc_qlm_ue8m0_ceil_from_amax(float amax, thread float& s_eff) {
  if (!(amax > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float r = amax * (1.0f / 448.0f);
  const float min_scale = as_type<float>(0x00400000u); // 2^-127 (sb=0)
  const float min_norm = as_type<float>(0x00800000u);  // 2^-126 (sb=1)
  const float max_scale = as_type<float>(0x7F000000u); // 2^127  (sb=254)
  if (r <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  if (r <= min_norm) {
    s_eff = min_norm;
    return 0x01u;
  }
  if (r >= max_scale) {
    s_eff = max_scale;
    return 0xFEu;
  }
  const uint32_t bits = as_type<uint32_t>(r);
  uint32_t exp_byte = (bits >> 23u) & 0xFFu;
  if ((bits & 0x007FFFFFu) != 0u) {
    exp_byte += 1u;
  }
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = as_type<float>(exp_byte << 23u);
  return static_cast<uint8_t>(exp_byte);
}

inline bfloat nc_bf16_linear_epilogue(float acc, float clamp_scale) {
  if (!(clamp_scale > 0.0f)) {
    return bfloat(acc);
  }
  // Match unfused `clamped_relu2(bf16(acc), clamp_scale, round_bf16=false)` bit-for-bit.
  const float v = float(bfloat(acc));
  if (!(v > 0.0f)) {
    return bfloat(0.0f);
  }
  const float t = clamp_scale * metal::tanh(metal::min(v / clamp_scale, 20.0f));
  return bfloat(t * t);
}

inline bool nc_argmax_better(float cand_v, int32_t cand_i, float best_v, int32_t best_i) {
  return cand_i >= 0 && (best_i < 0 || cand_v > best_v || (cand_v == best_v && cand_i < best_i));
}

inline float nc_qlm_reduce8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline float nc_qlm_reduce16(float v) {
  v += simd_shuffle_down(v, 8);
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline void nc_qlm_argmax_sg_reduce4(thread float& bv, thread int32_t& bi) {
  {
    const float ov = simd_shuffle_xor(bv, 16);
    const int32_t oi = simd_shuffle_xor(bi, 16);
    if (nc_argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  {
    const float ov = simd_shuffle_xor(bv, 8);
    const int32_t oi = simd_shuffle_xor(bi, 8);
    if (nc_argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
}

// Shared exact M=1 SIMD uint4 BF16 dot for 1 output row per SG (stride-32 contiguous).
// Used by BOTH `nemochonk_lm_head_f32_m1` and `nemochonk_lm_head_argmax_s1_m1`
// so FP32 logits and Stage-1 argmax are 100% bit-identical.
inline float nc_bf16_dot_m1_1row(
    const device uint4* x_u4,
    const device uint4* w_row,
    uint k_u4,
    uint lane) {
  float acc = 0.0f;
  for (uint k = lane; k < k_u4; k += 32u) {
    const uint4 wv = w_row[k];
    const uint4 xv = x_u4[k];
    acc += dot(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(xv.xy))) +
        dot(float4(as_type<bfloat4>(wv.zw)), float4(as_type<bfloat4>(xv.zw)));
  }
  return simd_sum(acc);
}

// Shared exact M=2..4 SIMD uint4 BF16 dot sharing weight loads across `nr` rows.
inline void nc_bf16_dot_m4(
    const device uint4* x_u4,
    const device uint4* w_row,
    uint m0,
    uint nr,
    uint k_u4,
    uint lane,
    thread float (&sums)[4]) {
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (nr == 1u) {
    const device uint4* x0 = x_u4 + ulong(m0) * ulong(k_u4);
    for (uint k = lane; k < k_u4; k += 32u) {
      const uint4 wv = w_row[k];
      const uint4 xv0 = x0[k];
      acc[0] += dot(float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(xv0.xy))) +
          dot(float4(as_type<bfloat4>(wv.zw)), float4(as_type<bfloat4>(xv0.zw)));
    }
  } else if (nr == 2u) {
    const device uint4* x0 = x_u4 + ulong(m0) * ulong(k_u4);
    const device uint4* x1 = x0 + ulong(k_u4);
    for (uint k = lane; k < k_u4; k += 32u) {
      const uint4 wv = w_row[k];
      const float4 w0 = float4(as_type<bfloat4>(wv.xy));
      const float4 w1 = float4(as_type<bfloat4>(wv.zw));
      const uint4 xv0 = x0[k];
      const uint4 xv1 = x1[k];
      acc[0] += dot(w0, float4(as_type<bfloat4>(xv0.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv0.zw)));
      acc[1] += dot(w0, float4(as_type<bfloat4>(xv1.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv1.zw)));
    }
  } else if (nr == 3u) {
    const device uint4* x0 = x_u4 + ulong(m0) * ulong(k_u4);
    const device uint4* x1 = x0 + ulong(k_u4);
    const device uint4* x2 = x1 + ulong(k_u4);
    for (uint k = lane; k < k_u4; k += 32u) {
      const uint4 wv = w_row[k];
      const float4 w0 = float4(as_type<bfloat4>(wv.xy));
      const float4 w1 = float4(as_type<bfloat4>(wv.zw));
      const uint4 xv0 = x0[k];
      const uint4 xv1 = x1[k];
      const uint4 xv2 = x2[k];
      acc[0] += dot(w0, float4(as_type<bfloat4>(xv0.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv0.zw)));
      acc[1] += dot(w0, float4(as_type<bfloat4>(xv1.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv1.zw)));
      acc[2] += dot(w0, float4(as_type<bfloat4>(xv2.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv2.zw)));
    }
  } else if (nr == 4u) {
    const device uint4* x0 = x_u4 + ulong(m0) * ulong(k_u4);
    const device uint4* x1 = x0 + ulong(k_u4);
    const device uint4* x2 = x1 + ulong(k_u4);
    const device uint4* x3 = x2 + ulong(k_u4);
    for (uint k = lane; k < k_u4; k += 32u) {
      const uint4 wv = w_row[k];
      const float4 w0 = float4(as_type<bfloat4>(wv.xy));
      const float4 w1 = float4(as_type<bfloat4>(wv.zw));
      const uint4 xv0 = x0[k];
      const uint4 xv1 = x1[k];
      const uint4 xv2 = x2[k];
      const uint4 xv3 = x3[k];
      acc[0] += dot(w0, float4(as_type<bfloat4>(xv0.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv0.zw)));
      acc[1] += dot(w0, float4(as_type<bfloat4>(xv1.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv1.zw)));
      acc[2] += dot(w0, float4(as_type<bfloat4>(xv2.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv2.zw)));
      acc[3] += dot(w0, float4(as_type<bfloat4>(xv3.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv3.zw)));
    }
  } else {
    for (uint k = lane; k < k_u4; k += 32u) {
      const uint4 wv = w_row[k];
      const float4 w0 = float4(as_type<bfloat4>(wv.xy));
      const float4 w1 = float4(as_type<bfloat4>(wv.zw));
      for (uint r = 0u; r < nr; ++r) {
        const uint4 xv = x_u4[ulong(m0 + r) * ulong(k_u4) + ulong(k)];
        acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
            dot(w1, float4(as_type<bfloat4>(xv.zw)));
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    sums[r] = simd_sum(acc[r]);
  }
}

inline float nc_qlm_mxfp8_dot32(
    uint4 p0,
    uint4 p1,
    float sc,
    const device uint4* xp) {
  const uint4 x01 = xp[0];
  const uint4 x23 = xp[1];
  const uint4 x45 = xp[2];
  const uint4 x67 = xp[3];
  float4 d = nc_qlm_fp8_e4m3_decode4_unscaled(p0.x) * float4(as_type<bfloat4>(x01.xy));
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p0.y), float4(as_type<bfloat4>(x01.zw)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p0.z), float4(as_type<bfloat4>(x23.xy)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p0.w), float4(as_type<bfloat4>(x23.zw)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p1.x), float4(as_type<bfloat4>(x45.xy)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p1.y), float4(as_type<bfloat4>(x45.zw)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p1.z), float4(as_type<bfloat4>(x67.xy)), d);
  d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(p1.w), float4(as_type<bfloat4>(x67.zw)), d);
  return sc * (256.0f * ((d.x + d.y) + (d.z + d.w)));
}

// ============================================================================
// OCP MXFP4 E2M1 + UE8M0 Helpers (bit-exact with MLX fp4.h / fp_quantized.h)
// ============================================================================
inline uint8_t nc_qlm_fp4_e2m1_encode(float x) {
  if (metal::isnan(x)) {
    return 0x7u;
  }
  const uint8_t sign_bit = metal::signbit(x) ? 0x8u : 0x0u;
  x = metal::abs(x);
  uint8_t bits;
  if (x > 5.0f) {
    bits = 0x7u;
  } else if (x >= 3.5f) {
    bits = 0x6u;
  } else if (x > 2.5f) {
    bits = 0x5u;
  } else if (x >= 1.75f) {
    bits = 0x4u;
  } else if (x > 1.25f) {
    bits = 0x3u;
  } else if (x >= 0.75f) {
    bits = 0x2u;
  } else if (x > 0.25f) {
    bits = 0x1u;
  } else {
    bits = 0x0u;
  }
  return bits | sign_bit;
}

inline uint8_t nc_qlm_ue8m0_ceil_from_amax_fp4(float amax, thread float& s_eff) {
  if (!(amax > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float r = amax / 6.0f;
  const float min_scale = as_type<float>(0x00400000u); // 2^-127 (sb=0)
  const float min_norm = as_type<float>(0x00800000u);  // 2^-126 (sb=1)
  const float max_scale = as_type<float>(0x7F000000u); // 2^127  (sb=254)
  if (r <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  if (r <= min_norm) {
    s_eff = min_norm;
    return 0x01u;
  }
  if (r >= max_scale) {
    s_eff = max_scale;
    return 0xFEu;
  }
  const uint32_t bits = as_type<uint32_t>(r);
  uint32_t exp_byte = (bits >> 23u) & 0xFFu;
  if ((bits & 0x007FFFFFu) != 0u) {
    exp_byte += 1u;
  }
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = as_type<float>(exp_byte << 23u);
  return static_cast<uint8_t>(exp_byte);
}

inline half4 nc_qlm_decode_fp4_4_unscaled(uint q) {
  const uint lo = (q & 0x000Fu) | ((q & 0x00F0u) << 12u);
  const uint hi = ((q >> 8u) & 0x000Fu) | ((q & 0xF000u) << 4u);
  const half2 a = as_type<half2>(((lo & 0x00070007u) << 9u) | ((lo & 0x00080008u) << 12u));
  const half2 b = as_type<half2>(((hi & 0x00070007u) << 9u) | ((hi & 0x00080008u) << 12u));
  return half4(a, b);
}

inline float nc_qlm_decode_e8m0_x16384(uint8_t bits) {
  const uint e = (bits == 0u) ? 14u : (uint(bits) + 14u);
  return as_type<float>(e << 23u);
}

inline float nc_qlm_mxfp4_dot32_1row(uint4 wq, uint8_t s_bits, const device uint4* xp) {
  const uint4 x01 = xp[0];
  const uint4 x23 = xp[1];
  const uint4 x45 = xp[2];
  const uint4 x67 = xp[3];
  if (s_bits < 241u) {
    float4 acc = float4(nc_qlm_decode_fp4_4_unscaled(wq.x)) * float4(as_type<bfloat4>(x01.xy));
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.x >> 16u)), float4(as_type<bfloat4>(x01.zw)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.y)), float4(as_type<bfloat4>(x23.xy)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.y >> 16u)), float4(as_type<bfloat4>(x23.zw)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.z)), float4(as_type<bfloat4>(x45.xy)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.z >> 16u)), float4(as_type<bfloat4>(x45.zw)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.w)), float4(as_type<bfloat4>(x67.xy)), acc);
    acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.w >> 16u)), float4(as_type<bfloat4>(x67.zw)), acc);
    return nc_qlm_decode_e8m0_x16384(s_bits) * ((acc.x + acc.y) + (acc.z + acc.w));
  }
  const float sc = nc_qlm_decode_e8m0(s_bits);
  float4 acc = float4(nc_qlm_decode_fp4_4_unscaled(wq.x) * half4(16384.0h)) * float4(as_type<bfloat4>(x01.xy));
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.x >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x01.zw)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.y) * half4(16384.0h)), float4(as_type<bfloat4>(x23.xy)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.y >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x23.zw)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.z) * half4(16384.0h)), float4(as_type<bfloat4>(x45.xy)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.z >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x45.zw)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.w) * half4(16384.0h)), float4(as_type<bfloat4>(x67.xy)), acc);
  acc = fma(float4(nc_qlm_decode_fp4_4_unscaled(wq.w >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x67.zw)), acc);
  return sc * ((acc.x + acc.y) + (acc.z + acc.w));
}

template <uint NR>
inline void nc_qlm_mxfp4_dot32_nr(
    uint4 wq,
    uint8_t s_bits,
    const device uint4* x0,
    const device uint4* x1,
    const device uint4* x2,
    const device uint4* x3,
    thread float (&acc)[4]) {
  const bool fast_s = (s_bits < 241u);
  const float sc = fast_s ? nc_qlm_decode_e8m0_x16384(s_bits) : nc_qlm_decode_e8m0(s_bits);
  float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
  for (uint wi = 0u; wi < 4u; ++wi) {
    const uint word = wq[wi];
    const half4 h0 = nc_qlm_decode_fp4_4_unscaled(word);
    const half4 h1 = nc_qlm_decode_fp4_4_unscaled(word >> 16u);
    const float4 w0 = float4(fast_s ? h0 : (h0 * half4(16384.0h)));
    const float4 w1 = float4(fast_s ? h1 : (h1 * half4(16384.0h)));
    {
      const uint4 xv = x0[wi];
      d0 += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
    if constexpr (NR >= 2u) {
      const uint4 xv = x1[wi];
      d1 += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
    if constexpr (NR >= 3u) {
      const uint4 xv = x2[wi];
      d2 += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
    if constexpr (NR >= 4u) {
      const uint4 xv = x3[wi];
      d3 += dot(w0, float4(as_type<bfloat4>(xv.xy))) + dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
  }
  acc[0] = fma(sc, d0, acc[0]);
  if constexpr (NR >= 2u) acc[1] = fma(sc, d1, acc[1]);
  if constexpr (NR >= 3u) acc[2] = fma(sc, d2, acc[2]);
  if constexpr (NR >= 4u) acc[3] = fma(sc, d3, acc[3]);
}

inline bool nc_topk_better(float cand_v, int32_t cand_i, float best_v, int32_t best_i) {
  return cand_i >= 0 && !metal::isnan(cand_v) &&
      (best_i < 0 || cand_v > best_v || (cand_v == best_v && cand_i < best_i));
}

inline uint nc_qlm_pack_fp4_8(float4 v0, float4 v1, float inv_s) {
  const uint n0 = uint(nc_qlm_fp4_e2m1_encode(v0.x * inv_s));
  const uint n1 = uint(nc_qlm_fp4_e2m1_encode(v0.y * inv_s));
  const uint n2 = uint(nc_qlm_fp4_e2m1_encode(v0.z * inv_s));
  const uint n3 = uint(nc_qlm_fp4_e2m1_encode(v0.w * inv_s));
  const uint n4 = uint(nc_qlm_fp4_e2m1_encode(v1.x * inv_s));
  const uint n5 = uint(nc_qlm_fp4_e2m1_encode(v1.y * inv_s));
  const uint n6 = uint(nc_qlm_fp4_e2m1_encode(v1.z * inv_s));
  const uint n7 = uint(nc_qlm_fp4_e2m1_encode(v1.w * inv_s));
  return n0 | (n1 << 4u) | (n2 << 8u) | (n3 << 12u) |
      (n4 << 16u) | (n5 << 20u) | (n6 << 24u) | (n7 << 28u);
}

#if __METAL_VERSION__ >= 400
// Shared exact Apple10 NAX 16x32 BF16xBF16->F32 matmul (BK=32) into per-SG smem.
// Shared identically by `nemochonk_lm_head_f32_nax`, `nemochonk_lm_head_argmax_s1_nax`,
// and `nemochonk_bf16_linear_nax`.
inline void nc_bf16_matmul_16x32_nax(
    const device bfloat* x,
    const device bfloat* w,
    uint row0,
    uint col0,
    uint local_m,
    uint local_n,
    int K,
    threadgroup float* smem_sg) {
  constexpr int TSM = 16;
  constexpr int TSN = 32;
  constexpr int BK = 32;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc_mac = matmul2d_descriptor(
      TSM, TSN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_mac, metal::execution_simdgroup> op;

  device bfloat* A_base = const_cast<device bfloat*>(x) + ulong(row0) * ulong(K);
  device bfloat* B_base = const_cast<device bfloat*>(w) + ulong(col0) * ulong(K);

  auto acc = op.template get_destination_cooperative_tensor<dev_b_t, dev_b_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  if (local_m == uint(TSM) && local_n == uint(TSN)) {
    for (int k = 0; k < K; k += BK) {
      auto a_tile = tensor(A_base + ulong(k), extents<int32_t, BK, TSM>(), strides_t{1, K});
      auto b_tile = tensor(B_base + ulong(k), extents<int32_t, BK, TSN>(), strides_t{1, K});
      op.run(a_tile, b_tile, acc);
    }
  } else {
    for (int k = 0; k < K; k += BK) {
      dev_b_t a_tile(A_base + ulong(k), extents_t(BK, int(local_m)), strides_t{1, K});
      dev_b_t b_tile(B_base + ulong(k), extents_t(BK, int(local_n)), strides_t{1, K});
      op.run(a_tile, b_tile, acc);
    }
  }

  tg_f_t t_smem(smem_sg, extents_t(TSN, TSM), strides_t{1, TSN});
  acc.store(t_smem);
  simdgroup_barrier(mem_flags::mem_threadgroup);
}
#endif

} // namespace

// ============================================================================
// 1a. nemochonk_mxfp8_pack_with_scale
//     Grid: (ceil(N_rows * (K / 4) / 256), 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp8_pack_with_scale(
    const device uchar* w_raw [[buffer(0)]],        // [N_rows, K] BF16 or F32
    const device float* qscale_w [[buffer(1)]],     // [N_rows, K/32] F32
    device uint32_t* w_packed [[buffer(2)]],        // [N_rows, K/4] U32
    device uint8_t* e8m0_scales [[buffer(3)]],      // [N_rows, K/32] U8
    constant NemochonkMxfp8PackParams& p [[buffer(4)]],
    uint gid [[thread_position_in_grid]]) {
  const uint words_per_row = p.K >> 2u; // K / 4
  const ulong total_words = ulong(p.N_rows) * ulong(words_per_row);
  if (ulong(gid) >= total_words) {
    return;
  }
  const ulong word_idx = ulong(gid);
  const ulong group_idx = word_idx >> 3u;
  const uint word_in_group = uint(word_idx & 7ul);

  float s_eff = 0.0f;
  const uint8_t sb = nc_qlm_f32_to_e8m0(qscale_w[group_idx], s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  const bool w_is_f32 = (p.flags & 1u) != 0u;
  const ulong elem_base = word_idx * 4ul;
  float4 vals;
  if (w_is_f32) {
    vals = *reinterpret_cast<const device float4*>(
        reinterpret_cast<const device float*>(w_raw) + elem_base);
  } else {
    vals = float4(*reinterpret_cast<const device bfloat4*>(
        reinterpret_cast<const device bfloat*>(w_raw) + elem_base));
  }

  uint8_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  if (s_eff > 0.0f) {
    const float inv_s = 1.0f / s_eff;
    b0 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.x * inv_s, -448.0f, 448.0f));
    b1 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.y * inv_s, -448.0f, 448.0f));
    b2 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.z * inv_s, -448.0f, 448.0f));
    b3 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.w * inv_s, -448.0f, 448.0f));
  }
  w_packed[word_idx] =
      uint32_t(b0) | (uint32_t(b1) << 8u) | (uint32_t(b2) << 16u) | (uint32_t(b3) << 24u);
}

// ============================================================================
// 1b. nemochonk_mxfp8_quantize
//     Grid: (ceil(total_groups / 32), 1, 1), TG: (256, 1, 1)
//     8 consecutive lanes pack one 32-element group (32 groups/TG, 0 barriers):
//     computes upward-pow2 UE8M0 scale via 3-step xor-max + packs E4M3FN U32.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp8_quantize(
    const device uchar* w_raw [[buffer(0)]],        // [N_rows, K] BF16 or F32
    device uint32_t* w_packed [[buffer(1)]],        // [N_rows, K/4] U32
    device uint8_t* e8m0_scales [[buffer(2)]],      // [N_rows, K/32] U8
    constant NemochonkMxfp8PackParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const ulong total_groups = ulong(p.N_rows) * ulong(p.K >> 5u);
  const ulong group_idx = ulong(tgid_x) * 32ul + ulong(tid >> 3u);
  if (group_idx >= total_groups) {
    return;
  }
  const uint word_in_group = tid & 7u;
  const ulong word_idx = (group_idx << 3u) + ulong(word_in_group);
  const ulong elem_base = word_idx * 4ul;
  const bool w_is_f32 = (p.flags & 1u) != 0u;

  float4 vals;
  if (w_is_f32) {
    vals = *reinterpret_cast<const device float4*>(
        reinterpret_cast<const device float*>(w_raw) + elem_base);
  } else {
    vals = float4(*reinterpret_cast<const device bfloat4*>(
        reinterpret_cast<const device bfloat*>(w_raw) + elem_base));
  }

  float amax = metal::max(
      metal::max(metal::abs(vals.x), metal::abs(vals.y)),
      metal::max(metal::abs(vals.z), metal::abs(vals.w)));
  amax = metal::max(amax, simd_shuffle_xor(amax, 4));
  amax = metal::max(amax, simd_shuffle_xor(amax, 2));
  amax = metal::max(amax, simd_shuffle_xor(amax, 1));

  float s_eff = 0.0f;
  const uint8_t sb = nc_qlm_ue8m0_ceil_from_amax(amax, s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  uint8_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  if (s_eff > 0.0f) {
    const float inv_s = 1.0f / s_eff;
    b0 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.x * inv_s, -448.0f, 448.0f));
    b1 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.y * inv_s, -448.0f, 448.0f));
    b2 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.z * inv_s, -448.0f, 448.0f));
    b3 = nc_qlm_fp8_e4m3_encode(metal::clamp(vals.w * inv_s, -448.0f, 448.0f));
  }
  w_packed[word_idx] =
      uint32_t(b0) | (uint32_t(b1) << 8u) | (uint32_t(b2) << 16u) | (uint32_t(b3) << 24u);
}

// ============================================================================
// 2a. nemochonk_bf16_linear_m1 (M == 1, stride-32 uint4, `p.num_splits` rows/TG)
//     Grid: (ceil(N / rows_per_tg), 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_m1(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows_per_tg = p.num_splits;
  const uint start = tgid_x * rows_per_tg;
  if (start >= p.V) {
    return;
  }
  const uint end = metal::min(start + rows_per_tg, p.V);
  const uint k_u4 = p.K >> 3u;
  for (uint n_base = start; n_base < end; n_base += 4u) {
    const uint n = n_base + sg;
    if (n < end) {
      const float s = nc_bf16_dot_m1_1row(x_u4, w_u4 + ulong(n) * ulong(k_u4), k_u4, lane);
      if (lane == 0u) {
        out[n] = nc_bf16_linear_epilogue(s, p.clamp_scale);
      }
    }
  }
}

// ============================================================================
// 2b. nemochonk_bf16_linear_simd (M == 2..3 and non-NAX / K%32!=0 fallback)
//     Grid: (ceil(N / 4), ceil(M / 4), 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = group.x * 4u + sg;
  const uint m0 = group.y * 4u;
  if (n >= p.V || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint k_u4 = p.K >> 3u;
  const device uint4* w_row = w_u4 + ulong(n) * ulong(k_u4);
  float sums[4];
  nc_bf16_dot_m4(x_u4, w_row, m0, nr, k_u4, lane, sums);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) {
      out[ulong(m0 + r) * ulong(p.V) + ulong(n)] =
          nc_bf16_linear_epilogue(sums[r], p.clamp_scale);
    }
  }
}

// ============================================================================
// 2c. nemochonk_bf16_linear_nax (M >= 4 on Apple10 NAX, K % 32 == 0)
//     flags & 1 == 0 (M <= 16): BM=16, BN=128, Grid = (ceil(N/128), 1, 1)
//     flags & 1 != 0 (M > 16):  BM=32, BN=64,  Grid = (ceil(N/64), ceil(M/32), 1)
//     TG: (128, 1, 1) -> 4 SGs, each running matmul2d<16, 32, 32>.
// ============================================================================
#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_nax(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const bool bm32 = (p.flags & 1u) != 0u;
  const uint row0 = bm32 ? (group.y * 32u + (sg >> 1u) * 16u) : (group.y * 16u);
  const uint col0 = bm32 ? (group.x * 64u + (sg & 1u) * 32u) : (group.x * 128u + sg * 32u);
  if (row0 >= p.M || col0 >= p.V) {
    return;
  }
  const uint local_m = metal::min(16u, p.M - row0);
  const uint local_n = metal::min(32u, p.V - col0);

  threadgroup float smem[4][16 * 32];
  nc_bf16_matmul_16x32_nax(x, w, row0, col0, local_m, local_n, int(p.K), smem[sg]);

  if (lane < local_n) {
    for (uint r = 0u; r < local_m; ++r) {
      out[ulong(row0 + r) * ulong(p.V) + ulong(col0 + lane)] =
          nc_bf16_linear_epilogue(smem[sg][r * 32u + lane], p.clamp_scale);
    }
  }
}
#endif

// ============================================================================
// 2d. Fused Split-Output BF16 Linear (`nemochonk_bf16_linear_split2_*`)
//     Computes y0 = x @ w[0..split_n]^T ([M, split_n]) and
//              y1 = x @ w[split_n..N]^T ([M, N - split_n]) in ONE dispatch!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_split2_m1(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device bfloat* out0 [[buffer(2)]],
    device bfloat* out1 [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows_per_tg = p.num_splits;
  const uint start = tgid_x * rows_per_tg;
  if (start >= p.V) {
    return;
  }
  const uint end = metal::min(start + rows_per_tg, p.V);
  const uint k_u4 = p.K >> 3u;
  const uint split_n = p.split_n;
  for (uint n_base = start; n_base < end; n_base += 4u) {
    const uint n = n_base + sg;
    if (n < end) {
      const float s = nc_bf16_dot_m1_1row(x_u4, w_u4 + ulong(n) * ulong(k_u4), k_u4, lane);
      if (lane == 0u) {
        const bfloat v = bfloat(s);
        if (n < split_n) {
          out0[n] = v;
        } else {
          out1[n - split_n] = v;
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_split2_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device bfloat* out0 [[buffer(2)]],
    device bfloat* out1 [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = group.x * 4u + sg;
  const uint m0 = group.y * 4u;
  if (n >= p.V || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint k_u4 = p.K >> 3u;
  const device uint4* w_row = w_u4 + ulong(n) * ulong(k_u4);
  float sums[4];
  nc_bf16_dot_m4(x_u4, w_row, m0, nr, k_u4, lane, sums);
  if (lane == 0u) {
    const uint split_n = p.split_n;
    if (n < split_n) {
      for (uint r = 0u; r < nr; ++r) {
        out0[ulong(m0 + r) * ulong(split_n) + ulong(n)] = bfloat(sums[r]);
      }
    } else {
      const uint n1 = n - split_n;
      const uint n1_stride = p.V - split_n;
      for (uint r = 0u; r < nr; ++r) {
        out1[ulong(m0 + r) * ulong(n1_stride) + ulong(n1)] = bfloat(sums[r]);
      }
    }
  }
}

// Note: Apple10 Metal 4 NAX split-2 BF16 linear kernels
// (`nemochonk_bf16_linear_split2_nax_m32`, `nemochonk_bf16_linear_split2_nax_bm64`)
// live in `nemochonk_moe_prefill.metal` (compiled with `-std=metal4.0 -O3`).

// ============================================================================
// 3a. nemochonk_lm_head_f32_m1 (M == 1, stride-32 uint4, `p.num_splits` vocab rows/TG)
//     Grid: (ceil(V / rows_per_tg), 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_f32_m1(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint rows_per_tg = p.num_splits;
  const uint start = tgid_x * rows_per_tg;
  if (start >= p.V) {
    return;
  }
  const uint end = metal::min(start + rows_per_tg, p.V);
  const uint k_u4 = p.K >> 3u;
  for (uint v_base = start; v_base < end; v_base += 4u) {
    const uint v = v_base + sg;
    if (v < end) {
      const float s = nc_bf16_dot_m1_1row(x_u4, w_u4 + ulong(v) * ulong(k_u4), k_u4, lane);
      if (lane == 0u) {
        logits[v] = s;
      }
    }
  }
}

// ============================================================================
// 3b. nemochonk_lm_head_f32_simd (M == 2..3 and non-NAX fallback)
//     Grid: (ceil(V / 4), ceil(M / 4), 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_f32_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint v = group.x * 4u + sg;
  const uint m0 = group.y * 4u;
  if (v >= p.V || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint k_u4 = p.K >> 3u;
  const device uint4* w_row = w_u4 + ulong(v) * ulong(k_u4);
  float sums[4];
  nc_bf16_dot_m4(x_u4, w_row, m0, nr, k_u4, lane, sums);
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) {
      logits[ulong(m0 + r) * ulong(p.V) + ulong(v)] = sums[r];
    }
  }
}

// ============================================================================
// 3c. nemochonk_lm_head_f32_nax (M >= 4 on Apple10 NAX, BK = 32)
//     Grid: (ceil(V / 128), ceil(M / 16), 1), TG: (128, 1, 1)
// ============================================================================
#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_f32_nax(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* logits [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col0 = group.x * 128u + sg * 32u;
  const uint row0 = group.y * 16u;
  if (row0 >= p.M || col0 >= p.V) {
    return;
  }
  const uint local_m = metal::min(16u, p.M - row0);
  const uint local_n = metal::min(32u, p.V - col0);

  threadgroup float smem[4][16 * 32];
  nc_bf16_matmul_16x32_nax(x, w, row0, col0, local_m, local_n, int(p.K), smem[sg]);

  if (lane < local_n) {
    for (uint r = 0u; r < local_m; ++r) {
      logits[ulong(row0 + r) * ulong(p.V) + ulong(col0 + lane)] = smem[sg][r * 32u + lane];
    }
  }
}
#endif

// ============================================================================
// 4a. nemochonk_lm_head_argmax_s1_m1 (M == 1, 64 vocab rows/TG, bit-exact)
//     Grid: (num_splits = ceil(V / 64), 1, 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_argmax_s1_m1(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device float* partial_vals [[buffer(2)]],
    device int32_t* partial_idxs [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint split [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (split >= p.num_splits) {
    return;
  }
  const uint start = split * 64u;
  const uint end = metal::min(start + 64u, p.V);
  const uint k_u4 = p.K >> 3u;

  float best_v = -INFINITY;
  int32_t best_i = -1;
  for (uint v_base = start; v_base < end; v_base += 4u) {
    const uint v = v_base + sg;
    if (v < end) {
      const float s = nc_bf16_dot_m1_1row(x_u4, w_u4 + ulong(v) * ulong(k_u4), k_u4, lane);
      if (lane == 0u && nc_argmax_better(s, int32_t(v), best_v, best_i)) {
        best_v = s;
        best_i = int32_t(v);
      }
    }
  }

  threadgroup float tg_v[4];
  threadgroup int32_t tg_i[4];
  if (lane == 0u) {
    tg_v[sg] = best_v;
    tg_i[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float bv = tg_v[0];
    int32_t bi = tg_i[0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      if (nc_argmax_better(tg_v[s], tg_i[s], bv, bi)) {
        bv = tg_v[s];
        bi = tg_i[s];
      }
    }
    partial_vals[split] = bv;
    partial_idxs[split] = bi;
  }
}

// ============================================================================
// 4b. nemochonk_lm_head_argmax_s1_simd (M == 2..3 and non-NAX fallback)
//     Grid: (num_splits = ceil(V / 64), ceil(M / 4), 1), TG: (128, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_argmax_s1_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    device float* partial_vals [[buffer(2)]],
    device int32_t* partial_idxs [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = group.x;
  const uint m0 = group.y * 4u;
  if (split >= p.num_splits || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint start = split * 64u;
  const uint end = metal::min(start + 64u, p.V);
  const uint k_u4 = p.K >> 3u;

  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t best_i[4] = {-1, -1, -1, -1};

  for (uint v_base = start; v_base < end; v_base += 4u) {
    const uint v = v_base + sg;
    if (v < end) {
      const device uint4* w_row = w_u4 + ulong(v) * ulong(k_u4);
      float sums[4];
      nc_bf16_dot_m4(x_u4, w_row, m0, nr, k_u4, lane, sums);
      if (lane == 0u) {
        for (uint r = 0u; r < nr; ++r) {
          if (nc_argmax_better(sums[r], int32_t(v), best_v[r], best_i[r])) {
            best_v[r] = sums[r];
            best_i[r] = int32_t(v);
          }
        }
      }
    }
  }

  threadgroup float tg_v[4][4];
  threadgroup int32_t tg_i[4][4];
  if (lane == 0u) {
    for (uint r = 0u; r < nr; ++r) {
      tg_v[r][sg] = best_v[r];
      tg_i[r][sg] = best_i[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < nr) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const ulong slot = ulong(m0 + lane) * ulong(p.num_splits) + ulong(split);
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

// ============================================================================
// 4c. nemochonk_lm_head_argmax_s1_nax (M >= 4 on Apple10 NAX, bit-exact)
//     Grid: (num_splits = ceil(V / 128), ceil(M / 16), 1), TG: (128, 1, 1)
// ============================================================================
#if __METAL_VERSION__ >= 400
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_lm_head_argmax_s1_nax(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* partial_vals [[buffer(2)]],
    device int32_t* partial_idxs [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = group.x;
  const uint row0 = group.y * 16u;
  if (split >= p.num_splits || row0 >= p.M) {
    return;
  }
  const uint local_m = metal::min(16u, p.M - row0);
  const uint col0 = split * 128u + sg * 32u;

  threadgroup float smem[4][16 * 32];
  threadgroup float tg_v[16][4];
  threadgroup int32_t tg_i[16][4];

  if (col0 < p.V) {
    const uint local_n = metal::min(32u, p.V - col0);
    nc_bf16_matmul_16x32_nax(x, w, row0, col0, local_m, local_n, int(p.K), smem[sg]);

    for (uint r = 0u; r < local_m; ++r) {
      float bv = (lane < local_n) ? smem[sg][r * 32u + lane] : -INFINITY;
      int32_t bi = (lane < local_n) ? int32_t(col0 + lane) : -1;
#pragma unroll
      for (ushort off = 16; off >= 1; off >>= 1) {
        const float ov = simd_shuffle_down(bv, off);
        const int32_t oi = simd_shuffle_down(bi, off);
        if (nc_argmax_better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == 0u) {
        tg_v[r][sg] = bv;
        tg_i[r][sg] = bi;
      }
    }
  } else {
    if (lane == 0u) {
      for (uint r = 0u; r < local_m; ++r) {
        tg_v[r][sg] = -INFINITY;
        tg_i[r][sg] = -1;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < local_m) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const ulong slot = ulong(row0 + lane) * ulong(p.num_splits) + ulong(split);
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}
#endif

// ============================================================================
// 5. nemochonk_mxfp8_lm_head_argmax_s1 (MXFP8 E4M3FN + UE8M0 Stage 1 Argmax)
//    Grid: (num_splits = ceil(V / 64), ceil(M / 4), 1), TG: (128, 1, 1)
//    4 SGs x 4 rows/SG (8 k-lanes/row) -> 16 rows/iter x 4 iters = 64 rows/TG.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp8_lm_head_argmax_s1(
    const device uint4* x_u4 [[buffer(0)]],      // [M, K] BF16 (as uint4 = 8 bf16)
    const device uint4* w_u4 [[buffer(1)]],      // [V, K/4] U32 (as uint4 = 16 fp8 bytes)
    const device uint8_t* scales [[buffer(2)]],  // [V, K/32] U8 (UE8M0)
    device float* partial_vals [[buffer(3)]],    // [M, num_splits] F32
    device int32_t* partial_idxs [[buffer(4)]],  // [M, num_splits] I32
    constant NemochonkLmHeadParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = group.x;
  const uint m0 = group.y * 4u;
  if (split >= p.num_splits || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint n_groups = p.K >> 5u; // K / 32
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const ulong x_row_u4 = ulong(n_groups) * 4ul;

  const uint start = split * 64u;
  const uint end = metal::min(start + 64u, p.V);
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[4][4];
  threadgroup int32_t tg_i[4][4];

  if (nr == 1u) {
    const device uint4* x_row = x_u4 + ulong(m0) * x_row_u4;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        const device uint4* w_row = w_u4 + ulong(v) * row_u4_stride;
        const device uint8_t* s_row = scales + ulong(v) * ulong(n_groups);
        float acc = 0.0f;
        uint g = k_lane;
        for (; g + 8u < n_groups; g += 16u) {
          const uint4 p0a = w_row[g * 2u + 0u];
          const uint4 p1a = w_row[g * 2u + 1u];
          const float sca = nc_qlm_decode_e8m0(s_row[g]);
          const uint g1 = g + 8u;
          const uint4 p0b = w_row[g1 * 2u + 0u];
          const uint4 p1b = w_row[g1 * 2u + 1u];
          const float scb = nc_qlm_decode_e8m0(s_row[g1]);
          acc += nc_qlm_mxfp8_dot32(p0a, p1a, sca, x_row + ulong(g) * 4ul);
          acc += nc_qlm_mxfp8_dot32(p0b, p1b, scb, x_row + ulong(g1) * 4ul);
        }
        if (g < n_groups) {
          const uint4 p0 = w_row[g * 2u + 0u];
          const uint4 p1 = w_row[g * 2u + 1u];
          const float sc = nc_qlm_decode_e8m0(s_row[g]);
          acc += nc_qlm_mxfp8_dot32(p0, p1, sc, x_row + ulong(g) * 4ul);
        }
        const float dot_v = nc_qlm_reduce8(acc);
        if (k_lane == 0u && nc_argmax_better(dot_v, int32_t(v), best_v, best_i)) {
          best_v = dot_v;
          best_i = int32_t(v);
        }
      }
    }
    nc_qlm_argmax_sg_reduce4(best_v, best_i);
    if (lane == 0u) {
      tg_v[0][sg] = best_v;
      tg_i[0][sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      float bv = tg_v[0][0];
      int32_t bi = tg_i[0][0];
#pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        if (nc_argmax_better(tg_v[0][s], tg_i[0][s], bv, bi)) {
          bv = tg_v[0][s];
          bi = tg_i[0][s];
        }
      }
      const ulong slot = ulong(m0) * ulong(p.num_splits) + ulong(split);
      partial_vals[slot] = bv;
      partial_idxs[slot] = bi;
    }
    return;
  }

  // Batched M > 1: share MXFP8 decode across all `nr` rows.
  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t best_i[4] = {-1, -1, -1, -1};
  for (uint v_base = start; v_base < end; v_base += 16u) {
    const uint v = v_base + sg * 4u + r_id;
    if (v < end) {
      const device uint4* w_row = w_u4 + ulong(v) * row_u4_stride;
      const device uint8_t* s_row = scales + ulong(v) * ulong(n_groups);
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 p0 = w_row[g * 2u + 0u];
        const uint4 p1 = w_row[g * 2u + 1u];
        const float sc = nc_qlm_decode_e8m0(s_row[g]);
        const float4 w0 = nc_qlm_fp8_e4m3_decode4_unscaled(p0.x);
        const float4 w1 = nc_qlm_fp8_e4m3_decode4_unscaled(p0.y);
        const float4 w2 = nc_qlm_fp8_e4m3_decode4_unscaled(p0.z);
        const float4 w3 = nc_qlm_fp8_e4m3_decode4_unscaled(p0.w);
        const float4 w4 = nc_qlm_fp8_e4m3_decode4_unscaled(p1.x);
        const float4 w5 = nc_qlm_fp8_e4m3_decode4_unscaled(p1.y);
        const float4 w6 = nc_qlm_fp8_e4m3_decode4_unscaled(p1.z);
        const float4 w7 = nc_qlm_fp8_e4m3_decode4_unscaled(p1.w);
        for (uint r = 0u; r < nr; ++r) {
          const device uint4* xp = x_u4 + ulong(m0 + r) * x_row_u4 + ulong(g) * 4ul;
          const uint4 x01 = xp[0];
          const uint4 x23 = xp[1];
          const uint4 x45 = xp[2];
          const uint4 x67 = xp[3];
          float4 d = w0 * float4(as_type<bfloat4>(x01.xy));
          d = fma(w1, float4(as_type<bfloat4>(x01.zw)), d);
          d = fma(w2, float4(as_type<bfloat4>(x23.xy)), d);
          d = fma(w3, float4(as_type<bfloat4>(x23.zw)), d);
          d = fma(w4, float4(as_type<bfloat4>(x45.xy)), d);
          d = fma(w5, float4(as_type<bfloat4>(x45.zw)), d);
          d = fma(w6, float4(as_type<bfloat4>(x67.xy)), d);
          d = fma(w7, float4(as_type<bfloat4>(x67.zw)), d);
          acc[r] = fma(sc, 256.0f * ((d.x + d.y) + (d.z + d.w)), acc[r]);
        }
      }
      for (uint r = 0u; r < nr; ++r) {
        const float dot_v = nc_qlm_reduce8(acc[r]);
        if (k_lane == 0u && nc_argmax_better(dot_v, int32_t(v), best_v[r], best_i[r])) {
          best_v[r] = dot_v;
          best_i[r] = int32_t(v);
        }
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    nc_qlm_argmax_sg_reduce4(best_v[r], best_i[r]);
    if (lane == 0u) {
      tg_v[r][sg] = best_v[r];
      tg_i[r][sg] = best_i[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < nr) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const ulong slot = ulong(m0 + lane) * ulong(p.num_splits) + ulong(split);
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

// ============================================================================
// 6. nemochonk_lm_head_argmax_s2 (Shared Stage 2 Reduction)
//    Grid: (M, 1, 1), TG: (stage2_threads, 1, 1) (power of 2 <= 1024)
// ============================================================================
[[kernel]] void nemochonk_lm_head_argmax_s2(
    const device float* partial_vals [[buffer(0)]],
    const device int32_t* partial_idxs [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    constant NemochonkLmHeadParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.M) {
    return;
  }
  const uint tg_threads = p.stage2_threads;
  const uint num_sgs = tg_threads >> 5u;
  const ulong base = ulong(row) * ulong(p.num_splits);

  float best_v = -INFINITY;
  int32_t best_i = -1;
  for (uint s = tid; s < p.num_splits; s += tg_threads) {
    const float v = partial_vals[base + ulong(s)];
    const int32_t i = partial_idxs[base + ulong(s)];
    if (nc_argmax_better(v, i, best_v, best_i)) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (ushort mask = 16; mask > 0; mask >>= 1) {
    const float ov = simd_shuffle_xor(best_v, mask);
    const int32_t oi = simd_shuffle_xor(best_i, mask);
    if (nc_argmax_better(ov, oi, best_v, best_i)) {
      best_v = ov;
      best_i = oi;
    }
  }

  threadgroup float tg_v[32];
  threadgroup int32_t tg_i[32];
  if (lane == 0u) {
    tg_v[sg] = best_v;
    tg_i[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float v = (lane < num_sgs) ? tg_v[lane] : -INFINITY;
    int32_t i = (lane < num_sgs) ? tg_i[lane] : -1;
#pragma unroll
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const float ov = simd_shuffle_xor(v, mask);
      const int32_t oi = simd_shuffle_xor(i, mask);
      if (nc_argmax_better(ov, oi, v, i)) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0u) {
      out_ids[row] = i;
    }
  }
}

// ============================================================================
// 7a. nemochonk_mxfp8_linear_m1 (M == 1, 4 rows/SG x 2 SGs = 8 rows/TG, TG=64)
//     Grid: (ceil(N / 8), 1, 1), TG: (64, 1, 1)
//     Full 128-bit uint4 loads (16 FP8 bytes/lane = 512B coalesced/row),
//     loads 16 BF16 elements of x ONCE into registers and shares across 4 rows,
//     unscaled FP8 decode with 256.0f hoisted once per 16 elements, 0 CB budget.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp8_linear_m1(
    const device uint4* x_u4 [[buffer(0)]],     // [1, K] BF16 (as uint4 = 8 bf16)
    const device uint4* w_u4 [[buffer(1)]],     // [N, K/4] U32 (as uint4 = 16 fp8 bytes)
    const device uint8_t* scales [[buffer(2)]], // [N, K/32] U8 (UE8M0)
    device bfloat* out [[buffer(3)]],           // [1, N] BF16
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n0 = tgid_x * 8u + sg * 4u;
  if (n0 >= p.V) {
    return;
  }
  const uint n1 = metal::min(n0 + 1u, p.V - 1u);
  const uint n2 = metal::min(n0 + 2u, p.V - 1u);
  const uint n3 = metal::min(n0 + 3u, p.V - 1u);

  const uint n_w_u4 = p.K >> 4u;   // K / 16 (always even since K % 32 == 0)
  const uint n_groups = p.K >> 5u; // K / 32
  const ulong row_u4 = ulong(n_w_u4);
  const ulong row_sc = ulong(n_groups);

  const device uint4* w0 = w_u4 + ulong(n0) * row_u4;
  const device uint4* w1 = w_u4 + ulong(n1) * row_u4;
  const device uint4* w2 = w_u4 + ulong(n2) * row_u4;
  const device uint4* w3 = w_u4 + ulong(n3) * row_u4;
  const device uint8_t* s0 = scales + ulong(n0) * row_sc;
  const device uint8_t* s1 = scales + ulong(n1) * row_sc;
  const device uint8_t* s2 = scales + ulong(n2) * row_sc;
  const device uint8_t* s3 = scales + ulong(n3) * row_sc;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint k = lane; k < n_w_u4; k += 32u) {
    const uint4 xa = x_u4[k * 2u + 0u];
    const uint4 xb = x_u4[k * 2u + 1u];
    const float4 x0 = float4(as_type<bfloat4>(xa.xy));
    const float4 x1 = float4(as_type<bfloat4>(xa.zw));
    const float4 x2 = float4(as_type<bfloat4>(xb.xy));
    const float4 x3 = float4(as_type<bfloat4>(xb.zw));
    const uint g = k >> 1u;
    {
      const uint4 wv = w0[k];
      const float sc = nc_qlm_decode_e8m0(s0[g]);
      float4 d = nc_qlm_fp8_e4m3_decode4_unscaled(wv.x) * x0;
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.y), x1, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.z), x2, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.w), x3, d);
      acc0 = fma(sc, 256.0f * ((d.x + d.y) + (d.z + d.w)), acc0);
    }
    {
      const uint4 wv = w1[k];
      const float sc = nc_qlm_decode_e8m0(s1[g]);
      float4 d = nc_qlm_fp8_e4m3_decode4_unscaled(wv.x) * x0;
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.y), x1, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.z), x2, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.w), x3, d);
      acc1 = fma(sc, 256.0f * ((d.x + d.y) + (d.z + d.w)), acc1);
    }
    {
      const uint4 wv = w2[k];
      const float sc = nc_qlm_decode_e8m0(s2[g]);
      float4 d = nc_qlm_fp8_e4m3_decode4_unscaled(wv.x) * x0;
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.y), x1, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.z), x2, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.w), x3, d);
      acc2 = fma(sc, 256.0f * ((d.x + d.y) + (d.z + d.w)), acc2);
    }
    {
      const uint4 wv = w3[k];
      const float sc = nc_qlm_decode_e8m0(s3[g]);
      float4 d = nc_qlm_fp8_e4m3_decode4_unscaled(wv.x) * x0;
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.y), x1, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.z), x2, d);
      d = fma(nc_qlm_fp8_e4m3_decode4_unscaled(wv.w), x3, d);
      acc3 = fma(sc, 256.0f * ((d.x + d.y) + (d.z + d.w)), acc3);
    }
  }

  const float r0 = simd_sum(acc0);
  const float r1 = simd_sum(acc1);
  const float r2 = simd_sum(acc2);
  const float r3 = simd_sum(acc3);
  if (lane == 0u) {
    out[n0] = nc_bf16_linear_epilogue(r0, p.clamp_scale);
    if (n0 + 1u < p.V) out[n0 + 1u] = nc_bf16_linear_epilogue(r1, p.clamp_scale);
    if (n0 + 2u < p.V) out[n0 + 2u] = nc_bf16_linear_epilogue(r2, p.clamp_scale);
    if (n0 + 3u < p.V) out[n0 + 3u] = nc_bf16_linear_epilogue(r3, p.clamp_scale);
  }
}

// ============================================================================
// 7b. nemochonk_mxfp8_linear (M >= 2, 2 rows/SG x 2 SGs = 4 rows/TG, k_lanes=16, TG=64)
//     Grid: (ceil(N / 4), ceil(M / 4), 1), TG: (64, 1, 1)
//     512B coalesced weight read/row, unscaled 2-word incremental E4M3FN decode
//     shared across `nr` (1..4) batch rows with low register pressure, 0 CB budget.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp8_linear(
    const device uint4* x_u4 [[buffer(0)]],     // [M, K] BF16 (as uint4 = 8 bf16)
    const device uint4* w_u4 [[buffer(1)]],     // [N, K/4] U32 (as uint4 = 16 fp8 bytes)
    const device uint8_t* scales [[buffer(2)]], // [N, K/32] U8 (UE8M0)
    device bfloat* out [[buffer(3)]],           // [M, N] BF16
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint k_lane = lane & 15u; // 0..15 (16 k-lanes/row -> 512B coalesced)
  const uint r_id = lane >> 4u;   // 0..1  (2 rows/SG -> 4 rows/TG)
  const uint n = group.x * 4u + sg * 2u + r_id;
  const uint m0 = group.y * 4u;
  if (n >= p.V || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint n_groups = p.K >> 5u; // K / 32
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const ulong x_row_u4 = ulong(n_groups) * 4ul;
  const device uint4* w_row = w_u4 + ulong(n) * row_u4_stride;
  const device uint8_t* s_row = scales + ulong(n) * ulong(n_groups);

  if (nr == 1u) {
    const device uint4* x_row = x_u4 + ulong(m0) * x_row_u4;
    float acc = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 16u) {
      const uint4 p0 = w_row[g * 2u + 0u];
      const uint4 p1 = w_row[g * 2u + 1u];
      const float sc = nc_qlm_decode_e8m0(s_row[g]);
      acc += nc_qlm_mxfp8_dot32(p0, p1, sc, x_row + ulong(g) * 4ul);
    }
    const float dot_v = nc_qlm_reduce16(acc);
    if (k_lane == 0u) {
      out[ulong(m0) * ulong(p.V) + ulong(n)] = nc_bf16_linear_epilogue(dot_v, p.clamp_scale);
    }
    return;
  }

  if (nr == 2u) {
    const device uint4* x0 = x_u4 + ulong(m0) * x_row_u4;
    const device uint4* x1 = x0 + x_row_u4;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 16u) {
      const uint4 p0 = w_row[g * 2u + 0u];
      const uint4 p1 = w_row[g * 2u + 1u];
      const float sc = nc_qlm_decode_e8m0(s_row[g]);
      const ulong goff = ulong(g) * 4ul;
      float d0 = 0.0f, d1 = 0.0f;
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.y);
        const uint4 v0 = x0[goff + 0ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 0ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.w);
        const uint4 v0 = x0[goff + 1ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 1ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.y);
        const uint4 v0 = x0[goff + 2ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 2ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.w);
        const uint4 v0 = x0[goff + 3ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 3ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
      }
      acc0 = fma(sc, 256.0f * d0, acc0);
      acc1 = fma(sc, 256.0f * d1, acc1);
    }
    const float s0 = nc_qlm_reduce16(acc0);
    const float s1 = nc_qlm_reduce16(acc1);
    if (k_lane == 0u) {
      const ulong v_stride = ulong(p.V);
      const ulong base = ulong(m0) * v_stride + ulong(n);
      out[base] = nc_bf16_linear_epilogue(s0, p.clamp_scale);
      out[base + v_stride] = nc_bf16_linear_epilogue(s1, p.clamp_scale);
    }
    return;
  }

  if (nr == 3u) {
    const device uint4* x0 = x_u4 + ulong(m0) * x_row_u4;
    const device uint4* x1 = x0 + x_row_u4;
    const device uint4* x2 = x1 + x_row_u4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 16u) {
      const uint4 p0 = w_row[g * 2u + 0u];
      const uint4 p1 = w_row[g * 2u + 1u];
      const float sc = nc_qlm_decode_e8m0(s_row[g]);
      const ulong goff = ulong(g) * 4ul;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.y);
        const uint4 v0 = x0[goff + 0ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 0ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 0ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.w);
        const uint4 v0 = x0[goff + 1ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 1ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 1ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.y);
        const uint4 v0 = x0[goff + 2ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 2ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 2ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.w);
        const uint4 v0 = x0[goff + 3ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 3ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 3ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
      }
      acc0 = fma(sc, 256.0f * d0, acc0);
      acc1 = fma(sc, 256.0f * d1, acc1);
      acc2 = fma(sc, 256.0f * d2, acc2);
    }
    const float s0 = nc_qlm_reduce16(acc0);
    const float s1 = nc_qlm_reduce16(acc1);
    const float s2 = nc_qlm_reduce16(acc2);
    if (k_lane == 0u) {
      const ulong v_stride = ulong(p.V);
      const ulong base = ulong(m0) * v_stride + ulong(n);
      out[base] = nc_bf16_linear_epilogue(s0, p.clamp_scale);
      out[base + v_stride] = nc_bf16_linear_epilogue(s1, p.clamp_scale);
      out[base + 2ul * v_stride] = nc_bf16_linear_epilogue(s2, p.clamp_scale);
    }
    return;
  }

  // nr == 4u
  {
    const device uint4* x0 = x_u4 + ulong(m0) * x_row_u4;
    const device uint4* x1 = x0 + x_row_u4;
    const device uint4* x2 = x1 + x_row_u4;
    const device uint4* x3 = x2 + x_row_u4;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 16u) {
      const uint4 p0 = w_row[g * 2u + 0u];
      const uint4 p1 = w_row[g * 2u + 1u];
      const float sc = nc_qlm_decode_e8m0(s_row[g]);
      const ulong goff = ulong(g) * 4ul;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.y);
        const uint4 v0 = x0[goff + 0ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 0ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 0ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
        const uint4 v3 = x3[goff + 0ul];
        d3 += dot(wa, float4(as_type<bfloat4>(v3.xy))) + dot(wb, float4(as_type<bfloat4>(v3.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p0.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p0.w);
        const uint4 v0 = x0[goff + 1ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 1ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 1ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
        const uint4 v3 = x3[goff + 1ul];
        d3 += dot(wa, float4(as_type<bfloat4>(v3.xy))) + dot(wb, float4(as_type<bfloat4>(v3.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.x);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.y);
        const uint4 v0 = x0[goff + 2ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 2ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 2ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
        const uint4 v3 = x3[goff + 2ul];
        d3 += dot(wa, float4(as_type<bfloat4>(v3.xy))) + dot(wb, float4(as_type<bfloat4>(v3.zw)));
      }
      {
        const float4 wa = nc_qlm_fp8_e4m3_decode4_unscaled(p1.z);
        const float4 wb = nc_qlm_fp8_e4m3_decode4_unscaled(p1.w);
        const uint4 v0 = x0[goff + 3ul];
        d0 += dot(wa, float4(as_type<bfloat4>(v0.xy))) + dot(wb, float4(as_type<bfloat4>(v0.zw)));
        const uint4 v1 = x1[goff + 3ul];
        d1 += dot(wa, float4(as_type<bfloat4>(v1.xy))) + dot(wb, float4(as_type<bfloat4>(v1.zw)));
        const uint4 v2 = x2[goff + 3ul];
        d2 += dot(wa, float4(as_type<bfloat4>(v2.xy))) + dot(wb, float4(as_type<bfloat4>(v2.zw)));
        const uint4 v3 = x3[goff + 3ul];
        d3 += dot(wa, float4(as_type<bfloat4>(v3.xy))) + dot(wb, float4(as_type<bfloat4>(v3.zw)));
      }
      acc0 = fma(sc, 256.0f * d0, acc0);
      acc1 = fma(sc, 256.0f * d1, acc1);
      acc2 = fma(sc, 256.0f * d2, acc2);
      acc3 = fma(sc, 256.0f * d3, acc3);
    }
    const float s0 = nc_qlm_reduce16(acc0);
    const float s1 = nc_qlm_reduce16(acc1);
    const float s2 = nc_qlm_reduce16(acc2);
    const float s3 = nc_qlm_reduce16(acc3);
    if (k_lane == 0u) {
      const ulong v_stride = ulong(p.V);
      const ulong base = ulong(m0) * v_stride + ulong(n);
      out[base] = nc_bf16_linear_epilogue(s0, p.clamp_scale);
      out[base + v_stride] = nc_bf16_linear_epilogue(s1, p.clamp_scale);
      out[base + 2ul * v_stride] = nc_bf16_linear_epilogue(s2, p.clamp_scale);
      out[base + 3ul * v_stride] = nc_bf16_linear_epilogue(s3, p.clamp_scale);
    }
  }
}

// Note: Apple10 Metal 4 NAX MXFP8 linear kernels (`nemochonk_mxfp8_linear_nax_{bm16,bm32,bm64}`)
// live in `nemochonk_moe_prefill.metal` (compiled with `-std=metal4.0 -O3`).

// ============================================================================
// 8. nemochonk_mxfp4_quantize (OCP MXFP4 E2M1 + upward-pow2 UE8M0)
//    Grid: (ceil(total_groups / 64), 1, 1), TG: (256, 1, 1)
//    4 consecutive lanes pack one 32-element group (8 elems -> 4 bytes U32/lane),
//    64 groups/TG, 0 barriers, writes `[..., K/2] U8` + `[..., K/32] U8`.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp4_quantize(
    const device uchar* w_raw [[buffer(0)]],     // [N_rows, K] BF16 or F32
    device uint32_t* w_packed [[buffer(1)]],     // [N_rows, K/2] U8 (as U32, 16B aligned)
    device uint8_t* e8m0_scales [[buffer(2)]],   // [N_rows, K/32] U8
    constant NemochonkMxfp8PackParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const ulong total_groups = ulong(p.N_rows) * ulong(p.K >> 5u);
  const ulong group_idx = ulong(tgid_x) * 64ul + ulong(tid >> 2u);
  if (group_idx >= total_groups) {
    return;
  }
  const uint word_in_group = tid & 3u;
  const ulong word_idx = (group_idx << 2u) + ulong(word_in_group);
  const bool w_is_f32 = (p.flags & 1u) != 0u;

  float4 v0, v1;
  if (w_is_f32) {
    const device float4* src4 = reinterpret_cast<const device float4*>(w_raw);
    v0 = src4[word_idx * 2ul + 0ul];
    v1 = src4[word_idx * 2ul + 1ul];
  } else {
    const device uint4* src8 = reinterpret_cast<const device uint4*>(w_raw);
    const uint4 raw = src8[word_idx];
    v0 = float4(as_type<bfloat4>(raw.xy));
    v1 = float4(as_type<bfloat4>(raw.zw));
  }

  const float4 m4 = metal::max(metal::abs(v0), metal::abs(v1));
  float amax = metal::max(metal::max(m4.x, m4.y), metal::max(m4.z, m4.w));
  amax = metal::max(amax, simd_shuffle_xor(amax, 2));
  amax = metal::max(amax, simd_shuffle_xor(amax, 1));

  float s_eff = 0.0f;
  const uint8_t sb = nc_qlm_ue8m0_ceil_from_amax_fp4(amax, s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  uint packed = 0u;
  if (s_eff > 0.0f) {
    packed = nc_qlm_pack_fp4_8(v0, v1, 1.0f / s_eff);
  }
  w_packed[word_idx] = packed;
}

// ============================================================================
// 9. nemochonk_mxfp4_lm_head_argmax_s1 (MXFP4 E2M1 + UE8M0 Stage 1 Argmax)
//    Grid: (num_splits = ceil(V / 64), ceil(M / 4), 1), TG: (128, 1, 1)
//    4 SGs x 4 rows/SG (8 k-lanes/row -> 128B coalesced uint4 reads!) x 4 iters = 64 rows/TG.
//    Reuses `nemochonk_lm_head_argmax_s2` for Stage 2.
// ============================================================================
namespace {

template <uint NR>
__attribute__((noinline)) void nc_mxfp4_lm_head_argmax_nr(
    const device uint4* x_u4,
    const device uint4* w_u4,
    const device uint8_t* scales,
    device float* partial_vals,
    device int32_t* partial_idxs,
    uint m0,
    uint split,
    uint start,
    uint end,
    uint n_groups,
    uint num_splits,
    uint k_lane,
    uint r_id,
    uint lane,
    uint sg,
    threadgroup float (&tg_v)[4][4],
    threadgroup int32_t (&tg_i)[4][4]) {
  const ulong row_g = ulong(n_groups);
  const ulong x_row_u4 = row_g * 4ul;
  const device uint4* x0 = x_u4 + ulong(m0) * x_row_u4;
  const device uint4* x1 = (NR >= 2u) ? (x0 + x_row_u4) : x0;
  const device uint4* x2 = (NR >= 3u) ? (x1 + x_row_u4) : x0;
  const device uint4* x3 = (NR >= 4u) ? (x2 + x_row_u4) : x0;

  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t best_i[4] = {-1, -1, -1, -1};
  for (uint v_base = start; v_base < end; v_base += 16u) {
    const uint v = v_base + sg * 4u + r_id;
    if (v < end) {
      const device uint4* w_row = w_u4 + ulong(v) * row_g;
      const device uint8_t* s_row = scales + ulong(v) * row_g;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const ulong g4 = ulong(g) * 4ul;
        nc_qlm_mxfp4_dot32_nr<NR>(w_row[g], s_row[g], x0 + g4, x1 + g4, x2 + g4, x3 + g4, acc);
      }
#pragma unroll
      for (uint r = 0u; r < NR; ++r) {
        const float dot_v = nc_qlm_reduce8(acc[r]);
        if (k_lane == 0u && nc_argmax_better(dot_v, int32_t(v), best_v[r], best_i[r])) {
          best_v[r] = dot_v;
          best_i[r] = int32_t(v);
        }
      }
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    nc_qlm_argmax_sg_reduce4(best_v[r], best_i[r]);
    if (lane == 0u) {
      tg_v[r][sg] = best_v[r];
      tg_i[r][sg] = best_i[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < NR) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const ulong slot = ulong(m0 + lane) * ulong(num_splits) + ulong(split);
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

template <uint NR>
__attribute__((noinline)) void nc_mxfp4_lm_head_topk16_blk64_nr(
    const device uint4* x_u4,
    const device uint4* w_u4,
    const device uint8_t* scales,
    uint m0,
    uint blk,
    uint blk_end,
    uint n_groups,
    uint k_lane,
    uint r_id,
    uint sg,
    threadgroup float (&tg_v)[4][64]) {
  const ulong row_g = ulong(n_groups);
  const ulong x_row_u4 = row_g * 4ul;
  const device uint4* x0 = x_u4 + ulong(m0) * x_row_u4;
  const device uint4* x1 = (NR >= 2u) ? (x0 + x_row_u4) : x0;
  const device uint4* x2 = (NR >= 3u) ? (x1 + x_row_u4) : x0;
  const device uint4* x3 = (NR >= 4u) ? (x2 + x_row_u4) : x0;

  for (uint v_off = 0u; v_off < 64u; v_off += 16u) {
    const uint local_idx = v_off + sg * 4u + r_id;
    const uint v = blk + local_idx;
    if (v < blk_end) {
      const device uint4* w_row = w_u4 + ulong(v) * row_g;
      const device uint8_t* s_row = scales + ulong(v) * row_g;
      float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const ulong g4 = ulong(g) * 4ul;
        nc_qlm_mxfp4_dot32_nr<NR>(w_row[g], s_row[g], x0 + g4, x1 + g4, x2 + g4, x3 + g4, acc);
      }
#pragma unroll
      for (uint r = 0u; r < NR; ++r) {
        const float dot_v = nc_qlm_reduce8(acc[r]);
        if (k_lane == 0u) {
          tg_v[r][local_idx] = dot_v;
        }
      }
    } else if (k_lane == 0u) {
#pragma unroll
      for (uint r = 0u; r < NR; ++r) {
        tg_v[r][local_idx] = -INFINITY;
      }
    }
  }
}

} // namespace

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_lm_head_argmax_s1(
    const device uint4* x_u4 [[buffer(0)]],      // [M, K] BF16 (as uint4 = 8 bf16)
    const device uint4* w_u4 [[buffer(1)]],      // [V, K/2] U8 (as uint4 = 32 fp4 = 1 group)
    const device uint8_t* scales [[buffer(2)]],  // [V, K/32] U8 (UE8M0)
    device float* partial_vals [[buffer(3)]],    // [M, num_splits] F32
    device int32_t* partial_idxs [[buffer(4)]],  // [M, num_splits] I32
    constant NemochonkLmHeadParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = group.x;
  const uint m0 = group.y * 4u;
  if (split >= p.num_splits || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint n_groups = p.K >> 5u; // K / 32
  const ulong row_g = ulong(n_groups);
  const ulong x_row_u4 = row_g * 4ul;

  const uint start = split * 64u;
  const uint end = metal::min(start + 64u, p.V);
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[4][4];
  threadgroup int32_t tg_i[4][4];

  if (nr == 1u) {
    const device uint4* x_row = x_u4 + ulong(m0) * x_row_u4;
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        const device uint4* w_row = w_u4 + ulong(v) * row_g;
        const device uint8_t* s_row = scales + ulong(v) * row_g;
        float acc = 0.0f;
        uint g = k_lane;
        for (; g + 8u < n_groups; g += 16u) {
          const uint4 wqa = w_row[g];
          const uint8_t sa = s_row[g];
          const uint g1 = g + 8u;
          const uint4 wqb = w_row[g1];
          const uint8_t sb = s_row[g1];
          acc += nc_qlm_mxfp4_dot32_1row(wqa, sa, x_row + ulong(g) * 4ul);
          acc += nc_qlm_mxfp4_dot32_1row(wqb, sb, x_row + ulong(g1) * 4ul);
        }
        if (g < n_groups) {
          acc += nc_qlm_mxfp4_dot32_1row(w_row[g], s_row[g], x_row + ulong(g) * 4ul);
        }
        const float dot_v = nc_qlm_reduce8(acc);
        if (k_lane == 0u && nc_argmax_better(dot_v, int32_t(v), best_v, best_i)) {
          best_v = dot_v;
          best_i = int32_t(v);
        }
      }
    }
    nc_qlm_argmax_sg_reduce4(best_v, best_i);
    if (lane == 0u) {
      tg_v[0][sg] = best_v;
      tg_i[0][sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      float bv = tg_v[0][0];
      int32_t bi = tg_i[0][0];
#pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        if (nc_argmax_better(tg_v[0][s], tg_i[0][s], bv, bi)) {
          bv = tg_v[0][s];
          bi = tg_i[0][s];
        }
      }
      const ulong slot = ulong(m0) * ulong(p.num_splits) + ulong(split);
      partial_vals[slot] = bv;
      partial_idxs[slot] = bi;
    }
    return;
  }

  if (nr == 2u) {
    nc_mxfp4_lm_head_argmax_nr<2u>(
        x_u4, w_u4, scales, partial_vals, partial_idxs, m0, split, start, end,
        n_groups, p.num_splits, k_lane, r_id, lane, sg, tg_v, tg_i);
  } else if (nr == 3u) {
    nc_mxfp4_lm_head_argmax_nr<3u>(
        x_u4, w_u4, scales, partial_vals, partial_idxs, m0, split, start, end,
        n_groups, p.num_splits, k_lane, r_id, lane, sg, tg_v, tg_i);
  } else {
    nc_mxfp4_lm_head_argmax_nr<4u>(
        x_u4, w_u4, scales, partial_vals, partial_idxs, m0, split, start, end,
        n_groups, p.num_splits, k_lane, r_id, lane, sg, tg_v, tg_i);
  }
}

// ============================================================================
// 10a. nemochonk_mxfp4_lm_head_topk16_s1 (Fused MXFP4 LM Head + Top-16 + NaN)
//      Grid: (num_splits, ceil(M / 4), 1), TG: (128, 1, 1)
//      Zero `[M, V]` logits DRAM write! For V <= 262,144 (`num_splits = ceil(V/64)` <= 4096),
//      each TG computes 64 rows directly into 1 KiB `tg_v[4][64]` with ZERO top-k heap
//      inside the K-loop (identical speed to `mxfp4_lm_head_argmax_s1`!), then each SG
//      extracts sorted descending top-16 via 16 barrier-free SIMD rounds.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_lm_head_topk16_s1(
    const device uint4* x_u4 [[buffer(0)]],        // [M, K] BF16 (as uint4 = 8 bf16)
    const device uint4* w_u4 [[buffer(1)]],        // [V, K/2] U8 (as uint4 = 32 fp4)
    const device uint8_t* scales [[buffer(2)]],    // [V, K/32] U8 (UE8M0)
    device float* partial_vals [[buffer(3)]],      // [M, num_splits, 16] F32 (descending)
    device int32_t* partial_ids [[buffer(4)]],     // [M, num_splits, 16] I32 (descending)
    device uint32_t* partial_has_nan [[buffer(5)]],// [M, num_splits] U32 (0 or 1)
    constant NemochonkLmHeadParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = group.x;
  const uint m0 = group.y * 4u;
  if (split >= p.num_splits || m0 >= p.M) {
    return;
  }
  const uint nr = metal::min(4u, p.M - m0);
  const uint n_groups = p.K >> 5u;
  const ulong row_g = ulong(n_groups);
  const ulong x_row_u4 = row_g * 4ul;

  const uint chunk = (p.V + p.num_splits - 1u) / p.num_splits;
  const uint v_start = metal::min(split * chunk, p.V);
  const uint v_end = metal::min(v_start + chunk, p.V);
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[4][64]; // 1,024 B total -> peak occupancy!

  // Running top-16 per batch row owned by SG `r = sg` (kept in lanes 0..15 across >64-row chunks).
  float run_v = -INFINITY;
  int32_t run_i = -1;
  uint run_nan = 0u;

  for (uint blk = v_start; blk < v_end; blk += 64u) {
    const uint blk_end = metal::min(blk + 64u, v_end);
    if (nr == 1u) {
      const device uint4* x_row = x_u4 + ulong(m0) * x_row_u4;
      for (uint v_off = 0u; v_off < 64u; v_off += 16u) {
        const uint local_idx = v_off + sg * 4u + r_id;
        const uint v = blk + local_idx;
        if (v < blk_end) {
          const device uint4* w_row = w_u4 + ulong(v) * row_g;
          const device uint8_t* s_row = scales + ulong(v) * row_g;
          float acc = 0.0f;
          uint g = k_lane;
          for (; g + 8u < n_groups; g += 16u) {
            const uint4 wqa = w_row[g];
            const uint8_t sa = s_row[g];
            const uint g1 = g + 8u;
            const uint4 wqb = w_row[g1];
            const uint8_t sb = s_row[g1];
            acc += nc_qlm_mxfp4_dot32_1row(wqa, sa, x_row + ulong(g) * 4ul);
            acc += nc_qlm_mxfp4_dot32_1row(wqb, sb, x_row + ulong(g1) * 4ul);
          }
          if (g < n_groups) {
            acc += nc_qlm_mxfp4_dot32_1row(w_row[g], s_row[g], x_row + ulong(g) * 4ul);
          }
          const float dot_v = nc_qlm_reduce8(acc);
          if (k_lane == 0u) {
            tg_v[0][local_idx] = dot_v;
          }
        } else if (k_lane == 0u) {
          tg_v[0][local_idx] = -INFINITY;
        }
      }
    } else if (nr == 2u) {
      nc_mxfp4_lm_head_topk16_blk64_nr<2u>(
          x_u4, w_u4, scales, m0, blk, blk_end, n_groups, k_lane, r_id, sg, tg_v);
    } else if (nr == 3u) {
      nc_mxfp4_lm_head_topk16_blk64_nr<3u>(
          x_u4, w_u4, scales, m0, blk, blk_end, n_groups, k_lane, r_id, sg, tg_v);
    } else {
      nc_mxfp4_lm_head_topk16_blk64_nr<4u>(
          x_u4, w_u4, scales, m0, blk, blk_end, n_groups, k_lane, r_id, sg, tg_v);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < nr) {
      const uint r = sg;
      const uint j0 = lane;
      const uint j1 = lane + 32u;
      const bool ok0 = (blk + j0 < blk_end);
      const bool ok1 = (blk + j1 < blk_end);
      float v0 = ok0 ? tg_v[r][j0] : -INFINITY;
      int32_t i0 = ok0 ? int32_t(blk + j0) : -1;
      float v1 = ok1 ? tg_v[r][j1] : -INFINITY;
      int32_t i1 = ok1 ? int32_t(blk + j1) : -1;
      if (simd_any((ok0 && metal::isnan(v0)) || (ok1 && metal::isnan(v1)))) {
        run_nan = 1u;
      }
      if (metal::isnan(v0)) {
        v0 = -INFINITY;
        i0 = -1;
      }
      if (metal::isnan(v1)) {
        v1 = -INFINITY;
        i1 = -1;
      }

      float next_v = -INFINITY;
      int32_t next_i = -1;
      for (uint k = 0u; k < 16u; ++k) {
        // Pick best of this lane's up to 3 candidates: (run_v, run_i), (v0, i0), (v1, i1).
        float cv = v0;
        int32_t ci = i0;
        if (nc_topk_better(v1, i1, cv, ci)) {
          cv = v1;
          ci = i1;
        }
        if (nc_topk_better(run_v, run_i, cv, ci)) {
          cv = run_v;
          ci = run_i;
        }
        float bv = cv;
        int32_t bi = ci;
#pragma unroll
        for (ushort mask = 16; mask > 0; mask >>= 1) {
          const float ov = simd_shuffle_xor(bv, mask);
          const int32_t oi = simd_shuffle_xor(bi, mask);
          if (nc_topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == k) {
          next_v = bv;
          next_i = bi;
        }
        if (bi >= 0) {
          if (i0 == bi) {
            v0 = -INFINITY;
            i0 = -1;
          } else if (i1 == bi) {
            v1 = -INFINITY;
            i1 = -1;
          } else if (run_i == bi) {
            run_v = -INFINITY;
            run_i = -1;
          }
        }
      }
      run_v = next_v;
      run_i = next_i;
    }
    if (blk + 64u < v_end) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (sg < nr) {
    const uint r = sg;
    const ulong split_idx = ulong(m0 + r) * ulong(p.num_splits) + ulong(split);
    const ulong out_base = split_idx * 16ul;
    if (lane < 16u) {
      partial_vals[out_base + ulong(lane)] = run_v;
      partial_ids[out_base + ulong(lane)] = run_i;
    }
    if (lane == 0u) {
      partial_has_nan[split_idx] = run_nan;
    }
  }
}

// ============================================================================
// 10b. nemochonk_mxfp4_lm_head_topk16_s2 (Stage 2 Top-16 Merge + no_nan)
//      Grid: (M, 1, 1), TG: (stage2_threads, 1, 1) (power of 2 in [32, 1024])
//      Supports up to `4 * stage2_threads` splits (up to 4,096 splits -> 64 rows/TG
//      for V = 262,144!). Reads only split head [0] initially (~128 KiB total!),
//      emitting ascending `(out_ids [M, 16] I32, out_vals [M, 16] F32, out_no_nan [M] Bool)`.
// ============================================================================
[[kernel]] void nemochonk_mxfp4_lm_head_topk16_s2(
    const device float* partial_vals [[buffer(0)]],      // [M, num_splits, 16] descending
    const device int32_t* partial_ids [[buffer(1)]],     // [M, num_splits, 16] descending
    const device uint32_t* partial_has_nan [[buffer(2)]],// [M, num_splits] U32
    device int32_t* out_ids [[buffer(3)]],               // [M, 16] I32 ascending
    device float* out_vals [[buffer(4)]],                // [M, 16] F32 ascending
    device uint8_t* out_no_nan [[buffer(5)]],            // [M] Bool (U8)
    constant NemochonkLmHeadParams& p [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.M) {
    return;
  }
  const uint num_splits = p.num_splits;
  const uint tg_threads = p.stage2_threads;
  const uint num_sgs = tg_threads >> 5u;
  const ulong row_split_base = ulong(row) * ulong(num_splits);

  threadgroup float tg_v[32];
  threadgroup int32_t tg_i[32];
  threadgroup uint tg_tid[32];
  threadgroup uint tg_nan[32];
  threadgroup uint tg_win[1];

  float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t li[4] = {-1, -1, -1, -1};
  uint8_t lp[4] = {0u, 0u, 0u, 0u};
  uint local_nan = 0u;
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint s = tid + j * tg_threads;
    if (s < num_splits) {
      if (partial_has_nan[row_split_base + ulong(s)] != 0u) {
        local_nan = 1u;
      }
      const ulong sb = (row_split_base + ulong(s)) * 16ul;
      lv[j] = partial_vals[sb];
      li[j] = partial_ids[sb];
    }
  }

  const uint sg_any_nan = simd_any(local_nan != 0u) ? 1u : 0u;
  if (lane == 0u) {
    tg_nan[sg] = sg_any_nan;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    uint any_n = 0u;
    for (uint s = 0u; s < num_sgs; ++s) {
      any_n |= tg_nan[s];
    }
    out_no_nan[row] = (any_n == 0u) ? 1u : 0u;
  }

  const ulong out_base = ulong(row) * 16ul;
  for (uint rank = 0u; rank < 16u; ++rank) {
    float bv = lv[0];
    int32_t bi = li[0];
    uint b_j = 0u;
#pragma unroll
    for (uint j = 1u; j < 4u; ++j) {
      if (nc_topk_better(lv[j], li[j], bv, bi)) {
        bv = lv[j];
        bi = li[j];
        b_j = j;
      }
    }
    uint bt = tid;
#pragma unroll
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const float ov = simd_shuffle_xor(bv, mask);
      const int32_t oi = simd_shuffle_xor(bi, mask);
      const uint ot = simd_shuffle_xor(bt, mask);
      if (nc_topk_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bt = ot;
      }
    }
    if (lane == 0u) {
      tg_v[sg] = bv;
      tg_i[sg] = bi;
      tg_tid[sg] = bt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float sv = (lane < num_sgs) ? tg_v[lane] : -INFINITY;
      int32_t si = (lane < num_sgs) ? tg_i[lane] : -1;
      uint st = (lane < num_sgs) ? tg_tid[lane] : 0u;
#pragma unroll
      for (ushort mask = 16; mask > 0; mask >>= 1) {
        const float ov = simd_shuffle_xor(sv, mask);
        const int32_t oi = simd_shuffle_xor(si, mask);
        const uint ot = simd_shuffle_xor(st, mask);
        if (nc_topk_better(ov, oi, sv, si)) {
          sv = ov;
          si = oi;
          st = ot;
        }
      }
      if (lane == 0u) {
        const ulong slot = out_base + ulong(15u - rank);
        out_ids[slot] = si;
        out_vals[slot] = sv;
        tg_win[0] = st;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == tg_win[0] && li[b_j] >= 0) {
      const uint next_p = uint(lp[b_j]) + 1u;
      lp[b_j] = uint8_t(next_p);
      if (next_p < 16u) {
        const uint s = tid + b_j * tg_threads;
        const ulong sb = (row_split_base + ulong(s)) * 16ul + ulong(next_p);
        lv[b_j] = partial_vals[sb];
        li[b_j] = partial_ids[sb];
      } else {
        lv[b_j] = -INFINITY;
        li[b_j] = -1;
      }
    }
  }
}

// ============================================================================
// 11. nemochonk_sparse_topk16_sample (Single-SG Sparse Top-16 Sampler)
//     Grid: (M, 1, 1), TG: (32, 1, 1)
//     Replaces ~45 tiny MLX ops/lane in `sparse_sample_mtp_row` with 1 dispatch,
//     matching `Current` and `Mtplx` filter modes, greedy override, `-1` NaN/invalid
//     sentinel, and sanitized fallback `[0..eff_k]` / `[1.0, 0.0, ...]`.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(32)]] void nemochonk_sparse_topk16_sample(
    const device int32_t* top16_ids [[buffer(0)]],   // [M, 16] I32 ascending
    const device float* top16_vals [[buffer(1)]],    // [M, 16] F32 ascending
    const device uint8_t* no_nan [[buffer(2)]],      // [M] Bool (U8)
    const device float* uniforms [[buffer(3)]],      // [M] F32 in [0, 1)
    device int32_t* out_sampled [[buffer(4)]],       // [M] I32 (-1 on invalid)
    device int32_t* out_sparse_ids [[buffer(5)]],    // [M, eff_k] I32
    device float* out_sparse_probs [[buffer(6)]],    // [M, eff_k] F32
    constant NemochonkSparseTopk16SampleParams& p [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= p.M || lane != 0u) {
    return;
  }
  const uint eff_k = p.eff_k;
  const bool is_greedy = (p.flags & 1u) != 0u;
  const bool temp_first = ((p.flags >> 1u) & 1u) != 0u;
  const bool row_no_nan = (no_nan[row] != 0u);
  const ulong in_base = ulong(row) * 16ul;
  const ulong out_base = ulong(row) * ulong(eff_k);

  if (is_greedy) {
    const int32_t raw_id = top16_ids[in_base + 15ul];
    const float raw_val = top16_vals[in_base + 15ul];
    const bool valid =
        row_no_nan && metal::isfinite(raw_val) && raw_id >= 0 && raw_id < p.vocab_size;
    out_sampled[row] = valid ? raw_id : -1;
    out_sparse_ids[out_base] = valid ? raw_id : 0;
    out_sparse_probs[out_base] = 1.0f;
    return;
  }

  const uint start = 16u - eff_k;
  int32_t ids[16];
  float vals[16];
  bool valid_row = row_no_nan;
  for (uint i = 0u; i < eff_k; ++i) {
    ids[i] = top16_ids[in_base + ulong(start + i)];
    vals[i] = top16_vals[in_base + ulong(start + i)];
    if (ids[i] < 0 || ids[i] >= p.vocab_size || metal::isnan(vals[i])) {
      valid_row = false;
    }
  }

  const bool use_top_p = (p.top_p > 0.0f && p.top_p < 1.0f);
  const bool use_min_p = (p.min_p > 0.0f);
  const bool needs_filters = use_top_p || use_min_p;
  const float inv_temp = 1.0f / p.temperature;

  float probs[16];
  if (!needs_filters) {
    float max_s = -INFINITY;
    float scaled[16];
    for (uint i = 0u; i < eff_k; ++i) {
      scaled[i] = vals[i] * inv_temp;
      if (scaled[i] > max_s) {
        max_s = scaled[i];
      }
    }
    if (!metal::isfinite(max_s)) {
      valid_row = false;
    }
    float esum = 0.0f;
    for (uint i = 0u; i < eff_k; ++i) {
      const float e = (scaled[i] == -INFINITY) ? 0.0f : metal::exp(scaled[i] - max_s);
      probs[i] = e;
      esum += e;
    }
    for (uint i = 0u; i < eff_k; ++i) {
      probs[i] = (esum > 0.0f && metal::isfinite(esum)) ? (probs[i] / esum) : 0.0f;
    }
  } else {
    float lp[16];
    float max_l = -INFINITY;
    for (uint i = 0u; i < eff_k; ++i) {
      lp[i] = temp_first ? (vals[i] * inv_temp) : vals[i];
      if (lp[i] > max_l) {
        max_l = lp[i];
      }
    }
    if (!metal::isfinite(max_l)) {
      valid_row = false;
    }
    float sum_e = 0.0f;
    for (uint i = 0u; i < eff_k; ++i) {
      sum_e += (lp[i] == -INFINITY) ? 0.0f : metal::exp(lp[i] - max_l);
    }
    const float lse = max_l + metal::log(sum_e);
    for (uint i = 0u; i < eff_k; ++i) {
      lp[i] = (lp[i] == -INFINITY) ? -INFINITY : (lp[i] - lse);
    }

    if (use_top_p) {
      uint ord[16];
      for (uint i = 0u; i < eff_k; ++i) {
        ord[i] = i;
      }
      if (!temp_first) {
        // Stable ascending insertion sort on lp (matches MLX `argsort(logprobs)`).
        for (uint i = 1u; i < eff_k; ++i) {
          const uint key_i = ord[i];
          const float key_v = lp[key_i];
          uint j = i;
          while (j > 0u && lp[ord[j - 1u]] > key_v) {
            ord[j] = ord[j - 1u];
            --j;
          }
          ord[j] = key_i;
        }
        const float threshold = 1.0f - (p.top_p - 1e-7f);
        float cum = 0.0f;
        for (uint j = 0u; j < eff_k; ++j) {
          const uint idx = ord[j];
          cum += (lp[idx] == -INFINITY) ? 0.0f : metal::exp(lp[idx]);
          if (!(cum > threshold)) {
            lp[idx] = -INFINITY;
          }
        }
      } else {
        // Stable descending insertion sort on lp (matches MLX `argsort(-logprobs)`).
        for (uint i = 1u; i < eff_k; ++i) {
          const uint key_i = ord[i];
          const float key_v = lp[key_i];
          uint j = i;
          while (j > 0u && lp[ord[j - 1u]] < key_v) {
            ord[j] = ord[j - 1u];
            --j;
          }
          ord[j] = key_i;
        }
        float cum = 0.0f;
        for (uint j = 0u; j < eff_k; ++j) {
          const uint idx = ord[j];
          const float p_cur = (lp[idx] == -INFINITY) ? 0.0f : metal::exp(lp[idx]);
          const float cum_before = cum;
          cum += p_cur;
          if (!(cum_before < p.top_p)) {
            lp[idx] = -INFINITY;
          }
        }
      }
    }

    if (use_min_p) {
      uint ord[16];
      for (uint i = 0u; i < eff_k; ++i) {
        ord[i] = i;
      }
      // Stable descending insertion sort on lp (matches MLX `argsort(-logprobs)`).
      for (uint i = 1u; i < eff_k; ++i) {
        const uint key_i = ord[i];
        const float key_v = lp[key_i];
        uint j = i;
        while (j > 0u && lp[ord[j - 1u]] < key_v) {
          ord[j] = ord[j - 1u];
          --j;
        }
        ord[j] = key_i;
      }
      const float top_lp = lp[ord[0]];
      const float scaled_min_p = top_lp + metal::log(p.min_p);
      // Force-keep position 0 (top token), filter j >= 1.
      for (uint j = 1u; j < eff_k; ++j) {
        const uint idx = ord[j];
        if (lp[idx] < scaled_min_p) {
          lp[idx] = -INFINITY;
        }
      }
    }

    const float final_inv_t = temp_first ? 1.0f : inv_temp;
    float scaled[16];
    float max_s = -INFINITY;
    for (uint i = 0u; i < eff_k; ++i) {
      scaled[i] = (lp[i] == -INFINITY) ? -INFINITY : (lp[i] * final_inv_t);
      if (scaled[i] > max_s) {
        max_s = scaled[i];
      }
    }
    if (!metal::isfinite(max_s)) {
      valid_row = false;
    }
    float esum = 0.0f;
    for (uint i = 0u; i < eff_k; ++i) {
      const float e = (scaled[i] == -INFINITY) ? 0.0f : metal::exp(scaled[i] - max_s);
      probs[i] = e;
      esum += e;
    }
    for (uint i = 0u; i < eff_k; ++i) {
      probs[i] = (esum > 0.0f && metal::isfinite(esum)) ? (probs[i] / esum) : 0.0f;
    }
  }

  float raw_sum = 0.0f;
  for (uint i = 0u; i < eff_k; ++i) {
    if (!(probs[i] >= 0.0f) || !metal::isfinite(probs[i])) {
      valid_row = false;
    }
    raw_sum += probs[i];
  }
  if (!(raw_sum > 0.0f) || !metal::isfinite(raw_sum)) {
    valid_row = false;
  }

  const float safe_sum = valid_row ? raw_sum : 1.0f;
  float norm_p[16];
  float norm_sum = 0.0f;
  for (uint i = 0u; i < eff_k; ++i) {
    norm_p[i] = probs[i] / safe_sum;
    norm_sum += norm_p[i];
  }
  if (!(norm_sum > 0.0f) || !metal::isfinite(norm_sum)) {
    valid_row = false;
  }

  const float u = uniforms[row];
  float cdf = 0.0f;
  int chosen_slot = -1;
  int fb_slot = 0;
  float fb_max = norm_p[0];
  for (uint i = 0u; i < eff_k; ++i) {
    cdf += norm_p[i];
    if (chosen_slot < 0 && cdf > u) {
      chosen_slot = int(i);
    }
    if (norm_p[i] > fb_max) {
      fb_max = norm_p[i];
      fb_slot = int(i);
    }
  }
  const int slot = (chosen_slot >= 0) ? chosen_slot : fb_slot;
  out_sampled[row] = valid_row ? ids[slot] : -1;
  for (uint i = 0u; i < eff_k; ++i) {
    out_sparse_ids[out_base + ulong(i)] = valid_row ? ids[i] : int32_t(i);
    out_sparse_probs[out_base + ulong(i)] = valid_row ? norm_p[i] : ((i == 0u) ? 1.0f : 0.0f);
  }
}
