// AOT Grouped MoE Metal kernels for Qwen3.8-Flash-Next (E <= 512, top_k <= 16).
// Unified routed (Q4_K / Q5_K gate/up + Affine Q5_1 / Q8_0 down) + shared (Affine Q8_0).
// 100% GPU-resident grouping + indirect dispatch + NAX / direct-gather COL execution.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "qwen4_moe_abi.h"
#include "../common/moe_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Common Quantization Decode & Activation Helpers
// ============================================================================

inline float q4_sum_bf16_32(const thread float4 (&x0)[4], const thread float4 (&x1)[4]) {
  const float4 s0 = (x0[0] + x0[1]) + (x0[2] + x0[3]);
  const float4 s1 = (x1[0] + x1[1]) + (x1[2] + x1[3]);
  const float4 s = s0 + s1;
  return (s.x + s.y) + (s.z + s.w);
}

inline float q4_dot_q6_16_signed(
    const thread uchar4* cw,
    const thread float4 (&x)[4]) {
  return (dot(float4(as_type<char4>(cw[0] - uchar4(32u))), x[0]) +
          dot(float4(as_type<char4>(cw[1] - uchar4(32u))), x[1])) +
         (dot(float4(as_type<char4>(cw[2] - uchar4(32u))), x[2]) +
          dot(float4(as_type<char4>(cw[3] - uchar4(32u))), x[3]));
}

// Hoist signed Q6_K weight conversion (`cw - 32` -> signed char4 -> float4)
// once per 8-element chunk across 1..3 active rows. Eliminates `q4_sum_bf16_16`,
// `-32.0f * xsum`, and cuts uchar->float conversions by 2-3x while keeping peak
// register pressure lower than holding 32 activations in `x0[4], x1[4]`.
inline void q4_q6_accum_3rows(
    const thread uchar4 (&cw)[8],
    float sc0,
    float sc1,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    uint n_rows,
    thread float& a0,
    thread float& a1,
    thread float& a2) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  float d0_lo = 0.0f, d1_lo = 0.0f, d2_lo = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 2u; ++c) {
    const float4 w0 = float4(as_type<char4>(cw[2u * c] - uchar4(32u)));
    const float4 w1 = float4(as_type<char4>(cw[2u * c + 1u] - uchar4(32u)));
    const uint4 v0 = p0[c];
    d0_lo += dot(w0, float4(as_type<bfloat4>(v0.xy))) +
             dot(w1, float4(as_type<bfloat4>(v0.zw)));
    if (n_rows > 1u) {
      const uint4 v1 = p1[c];
      d1_lo += dot(w0, float4(as_type<bfloat4>(v1.xy))) +
               dot(w1, float4(as_type<bfloat4>(v1.zw)));
    }
    if (n_rows > 2u) {
      const uint4 v2 = p2[c];
      d2_lo += dot(w0, float4(as_type<bfloat4>(v2.xy))) +
               dot(w1, float4(as_type<bfloat4>(v2.zw)));
    }
  }
  float d0_hi = 0.0f, d1_hi = 0.0f, d2_hi = 0.0f;
#pragma unroll
  for (uint c = 2u; c < 4u; ++c) {
    const float4 w0 = float4(as_type<char4>(cw[2u * c] - uchar4(32u)));
    const float4 w1 = float4(as_type<char4>(cw[2u * c + 1u] - uchar4(32u)));
    const uint4 v0 = p0[c];
    d0_hi += dot(w0, float4(as_type<bfloat4>(v0.xy))) +
             dot(w1, float4(as_type<bfloat4>(v0.zw)));
    if (n_rows > 1u) {
      const uint4 v1 = p1[c];
      d1_hi += dot(w0, float4(as_type<bfloat4>(v1.xy))) +
               dot(w1, float4(as_type<bfloat4>(v1.zw)));
    }
    if (n_rows > 2u) {
      const uint4 v2 = p2[c];
      d2_hi += dot(w0, float4(as_type<bfloat4>(v2.xy))) +
               dot(w1, float4(as_type<bfloat4>(v2.zw)));
    }
  }
  a0 += fma(sc0, d0_lo, sc1 * d0_hi);
  if (n_rows > 1u) a1 += fma(sc0, d1_lo, sc1 * d1_hi);
  if (n_rows > 2u) a2 += fma(sc0, d2_lo, sc1 * d2_hi);
}

inline void q4_q6_accum_4rows(
    const thread uchar4 (&cw)[8],
    float sc0,
    float sc1,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    const device bfloat* xp3,
    uint nr,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  const device uint4* p3 = reinterpret_cast<const device uint4*>(xp3);
  float d0_lo = 0.0f, d1_lo = 0.0f, d2_lo = 0.0f, d3_lo = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 2u; ++c) {
    const float4 w0 = float4(as_type<char4>(cw[2u * c] - uchar4(32u)));
    const float4 w1 = float4(as_type<char4>(cw[2u * c + 1u] - uchar4(32u)));
    const uint4 v0 = p0[c];
    d0_lo += dot(w0, float4(as_type<bfloat4>(v0.xy))) +
             dot(w1, float4(as_type<bfloat4>(v0.zw)));
    if (nr > 1u) {
      const uint4 v1 = p1[c];
      d1_lo += dot(w0, float4(as_type<bfloat4>(v1.xy))) +
               dot(w1, float4(as_type<bfloat4>(v1.zw)));
    }
    if (nr > 2u) {
      const uint4 v2 = p2[c];
      d2_lo += dot(w0, float4(as_type<bfloat4>(v2.xy))) +
               dot(w1, float4(as_type<bfloat4>(v2.zw)));
    }
    if (nr > 3u) {
      const uint4 v3 = p3[c];
      d3_lo += dot(w0, float4(as_type<bfloat4>(v3.xy))) +
               dot(w1, float4(as_type<bfloat4>(v3.zw)));
    }
  }
  float d0_hi = 0.0f, d1_hi = 0.0f, d2_hi = 0.0f, d3_hi = 0.0f;
#pragma unroll
  for (uint c = 2u; c < 4u; ++c) {
    const float4 w0 = float4(as_type<char4>(cw[2u * c] - uchar4(32u)));
    const float4 w1 = float4(as_type<char4>(cw[2u * c + 1u] - uchar4(32u)));
    const uint4 v0 = p0[c];
    d0_hi += dot(w0, float4(as_type<bfloat4>(v0.xy))) +
             dot(w1, float4(as_type<bfloat4>(v0.zw)));
    if (nr > 1u) {
      const uint4 v1 = p1[c];
      d1_hi += dot(w0, float4(as_type<bfloat4>(v1.xy))) +
               dot(w1, float4(as_type<bfloat4>(v1.zw)));
    }
    if (nr > 2u) {
      const uint4 v2 = p2[c];
      d2_hi += dot(w0, float4(as_type<bfloat4>(v2.xy))) +
               dot(w1, float4(as_type<bfloat4>(v2.zw)));
    }
    if (nr > 3u) {
      const uint4 v3 = p3[c];
      d3_hi += dot(w0, float4(as_type<bfloat4>(v3.xy))) +
               dot(w1, float4(as_type<bfloat4>(v3.zw)));
    }
  }
  a0 += fma(sc0, d0_lo, sc1 * d0_hi);
  if (nr > 1u) a1 += fma(sc0, d1_lo, sc1 * d1_hi);
  if (nr > 2u) a2 += fma(sc0, d2_lo, sc1 * d2_hi);
  if (nr > 3u) a3 += fma(sc0, d3_lo, sc1 * d3_hi);
}

inline void q4_q6_accum_dual_4rows(
    const thread uchar4 (&gw)[8],
    const thread uchar4 (&uw)[8],
    float gsc0,
    float gsc1,
    float usc0,
    float usc1,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    const device bfloat* xp3,
    uint nr,
    thread float (&ag)[4],
    thread float (&au)[4]) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  const device uint4* p3 = reinterpret_cast<const device uint4*>(xp3);
  float g0_lo = 0.0f, g1_lo = 0.0f, g2_lo = 0.0f, g3_lo = 0.0f;
  float u0_lo = 0.0f, u1_lo = 0.0f, u2_lo = 0.0f, u3_lo = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 2u; ++c) {
    const float4 gw0 = float4(as_type<char4>(gw[2u * c] - uchar4(32u)));
    const float4 gw1 = float4(as_type<char4>(gw[2u * c + 1u] - uchar4(32u)));
    const float4 uw0 = float4(as_type<char4>(uw[2u * c] - uchar4(32u)));
    const float4 uw1 = float4(as_type<char4>(uw[2u * c + 1u] - uchar4(32u)));
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g0_lo += dot(gw0, x0) + dot(gw1, x1);
      u0_lo += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g1_lo += dot(gw0, x0) + dot(gw1, x1);
      u1_lo += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 2u) {
      const uint4 v = p2[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g2_lo += dot(gw0, x0) + dot(gw1, x1);
      u2_lo += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 3u) {
      const uint4 v = p3[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g3_lo += dot(gw0, x0) + dot(gw1, x1);
      u3_lo += dot(uw0, x0) + dot(uw1, x1);
    }
  }
  float g0_hi = 0.0f, g1_hi = 0.0f, g2_hi = 0.0f, g3_hi = 0.0f;
  float u0_hi = 0.0f, u1_hi = 0.0f, u2_hi = 0.0f, u3_hi = 0.0f;
#pragma unroll
  for (uint c = 2u; c < 4u; ++c) {
    const float4 gw0 = float4(as_type<char4>(gw[2u * c] - uchar4(32u)));
    const float4 gw1 = float4(as_type<char4>(gw[2u * c + 1u] - uchar4(32u)));
    const float4 uw0 = float4(as_type<char4>(uw[2u * c] - uchar4(32u)));
    const float4 uw1 = float4(as_type<char4>(uw[2u * c + 1u] - uchar4(32u)));
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g0_hi += dot(gw0, x0) + dot(gw1, x1);
      u0_hi += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g1_hi += dot(gw0, x0) + dot(gw1, x1);
      u1_hi += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 2u) {
      const uint4 v = p2[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g2_hi += dot(gw0, x0) + dot(gw1, x1);
      u2_hi += dot(uw0, x0) + dot(uw1, x1);
    }
    if (nr > 3u) {
      const uint4 v = p3[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g3_hi += dot(gw0, x0) + dot(gw1, x1);
      u3_hi += dot(uw0, x0) + dot(uw1, x1);
    }
  }
  ag[0] += fma(gsc0, g0_lo, gsc1 * g0_hi);
  au[0] += fma(usc0, u0_lo, usc1 * u0_hi);
  if (nr > 1u) {
    ag[1] += fma(gsc0, g1_lo, gsc1 * g1_hi);
    au[1] += fma(usc0, u1_lo, usc1 * u1_hi);
  }
  if (nr > 2u) {
    ag[2] += fma(gsc0, g2_lo, gsc1 * g2_hi);
    au[2] += fma(usc0, u2_lo, usc1 * u2_hi);
  }
  if (nr > 3u) {
    ag[3] += fma(gsc0, g3_lo, gsc1 * g3_hi);
    au[3] += fma(usc0, u3_lo, usc1 * u3_hi);
  }
}

inline void q4_q6_accum_dual_2rows(
    const thread uchar4 (&cw0)[8],
    const thread uchar4 (&cw1)[8],
    float s00,
    float s01,
    float s10,
    float s11,
    const device bfloat* xp0,
    const device bfloat* xp1,
    uint nr,
    thread float (&acc0)[2],
    thread float (&acc1)[2]) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  float d00_lo = 0.0f, d01_lo = 0.0f, d10_lo = 0.0f, d11_lo = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 2u; ++c) {
    const float4 w00 = float4(as_type<char4>(cw0[2u * c] - uchar4(32u)));
    const float4 w01 = float4(as_type<char4>(cw0[2u * c + 1u] - uchar4(32u)));
    const float4 w10 = float4(as_type<char4>(cw1[2u * c] - uchar4(32u)));
    const float4 w11 = float4(as_type<char4>(cw1[2u * c + 1u] - uchar4(32u)));
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d00_lo += dot(w00, x0) + dot(w01, x1);
      d10_lo += dot(w10, x0) + dot(w11, x1);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d01_lo += dot(w00, x0) + dot(w01, x1);
      d11_lo += dot(w10, x0) + dot(w11, x1);
    }
  }
  float d00_hi = 0.0f, d01_hi = 0.0f, d10_hi = 0.0f, d11_hi = 0.0f;
#pragma unroll
  for (uint c = 2u; c < 4u; ++c) {
    const float4 w00 = float4(as_type<char4>(cw0[2u * c] - uchar4(32u)));
    const float4 w01 = float4(as_type<char4>(cw0[2u * c + 1u] - uchar4(32u)));
    const float4 w10 = float4(as_type<char4>(cw1[2u * c] - uchar4(32u)));
    const float4 w11 = float4(as_type<char4>(cw1[2u * c + 1u] - uchar4(32u)));
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d00_hi += dot(w00, x0) + dot(w01, x1);
      d10_hi += dot(w10, x0) + dot(w11, x1);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d01_hi += dot(w00, x0) + dot(w01, x1);
      d11_hi += dot(w10, x0) + dot(w11, x1);
    }
  }
  acc0[0] += fma(s00, d00_lo, s01 * d00_hi);
  acc1[0] += fma(s10, d10_lo, s11 * d10_hi);
  if (nr > 1u) {
    acc0[1] += fma(s00, d01_lo, s01 * d01_hi);
    acc1[1] += fma(s10, d11_lo, s11 * d11_hi);
  }
}

// Hoist uchar4->float4 weight conversion once per 8-element chunk across 1..3
// or 1..4 active rows (cuts Q5_K converts by 2-4x, scalar regs with 0 spills).
inline void q4_u8_accum_3rows(
    const thread uchar4 (&cw)[8],
    float sc,
    float bi,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    uint n_rows,
    thread float& a0,
    thread float& a1,
    thread float& a2) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  float d0 = 0.0f, s0 = 0.0f;
  float d1 = 0.0f, s1 = 0.0f;
  float d2 = 0.0f, s2 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const float4 w0 = float4(cw[2u * c]);
    const float4 w1 = float4(cw[2u * c + 1u]);
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d0 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (n_rows > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d1 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (n_rows > 2u) {
      const uint4 v = p2[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d2 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s2 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  a0 += fma(sc, d0, bi * s0);
  if (n_rows > 1u) a1 += fma(sc, d1, bi * s1);
  if (n_rows > 2u) a2 += fma(sc, d2, bi * s2);
}

inline void q4_u8_accum_4rows(
    const thread uchar4 (&cw)[8],
    float sc,
    float bi,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    const device bfloat* xp3,
    uint nr,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  const device uint4* p3 = reinterpret_cast<const device uint4*>(xp3);
  float d0 = 0.0f, s0 = 0.0f;
  float d1 = 0.0f, s1 = 0.0f;
  float d2 = 0.0f, s2 = 0.0f;
  float d3 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const float4 w0 = float4(cw[2u * c]);
    const float4 w1 = float4(cw[2u * c + 1u]);
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d0 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d1 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 2u) {
      const uint4 v = p2[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d2 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s2 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 3u) {
      const uint4 v = p3[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d3 += dot(w0, x0) + dot(w1, x1);
      const float4 sx = x0 + x1;
      s3 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  a0 += fma(sc, d0, bi * s0);
  if (nr > 1u) a1 += fma(sc, d1, bi * s1);
  if (nr > 2u) a2 += fma(sc, d2, bi * s2);
  if (nr > 3u) a3 += fma(sc, d3, bi * s3);
}

inline void q4_u8_accum_dual_4rows(
    const thread uchar4 (&gw)[8],
    const thread uchar4 (&uw)[8],
    float gs,
    float gb,
    float us,
    float ub,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    const device bfloat* xp3,
    uint nr,
    thread float (&ag)[4],
    thread float (&au)[4]) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  const device uint4* p3 = reinterpret_cast<const device uint4*>(xp3);
  float g0 = 0.0f, u0 = 0.0f, s0 = 0.0f;
  float g1 = 0.0f, u1 = 0.0f, s1 = 0.0f;
  float g2 = 0.0f, u2 = 0.0f, s2 = 0.0f;
  float g3 = 0.0f, u3 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const float4 gw0 = float4(gw[2u * c]);
    const float4 gw1 = float4(gw[2u * c + 1u]);
    const float4 uw0 = float4(uw[2u * c]);
    const float4 uw1 = float4(uw[2u * c + 1u]);
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g0 += dot(gw0, x0) + dot(gw1, x1);
      u0 += dot(uw0, x0) + dot(uw1, x1);
      const float4 sx = x0 + x1;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g1 += dot(gw0, x0) + dot(gw1, x1);
      u1 += dot(uw0, x0) + dot(uw1, x1);
      const float4 sx = x0 + x1;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 2u) {
      const uint4 v = p2[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g2 += dot(gw0, x0) + dot(gw1, x1);
      u2 += dot(uw0, x0) + dot(uw1, x1);
      const float4 sx = x0 + x1;
      s2 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 3u) {
      const uint4 v = p3[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      g3 += dot(gw0, x0) + dot(gw1, x1);
      u3 += dot(uw0, x0) + dot(uw1, x1);
      const float4 sx = x0 + x1;
      s3 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  ag[0] += fma(gs, g0, gb * s0);
  au[0] += fma(us, u0, ub * s0);
  if (nr > 1u) {
    ag[1] += fma(gs, g1, gb * s1);
    au[1] += fma(us, u1, ub * s1);
  }
  if (nr > 2u) {
    ag[2] += fma(gs, g2, gb * s2);
    au[2] += fma(us, u2, ub * s2);
  }
  if (nr > 3u) {
    ag[3] += fma(gs, g3, gb * s3);
    au[3] += fma(us, u3, ub * s3);
  }
}

inline void q4_u8_accum_dual_2rows(
    const thread uchar4 (&cw0)[8],
    const thread uchar4 (&cw1)[8],
    float sc0,
    float bi0,
    float sc1,
    float bi1,
    const device bfloat* xp0,
    const device bfloat* xp1,
    uint nr,
    thread float (&acc0)[2],
    thread float (&acc1)[2]) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  float d00 = 0.0f, d10 = 0.0f, s0 = 0.0f;
  float d01 = 0.0f, d11 = 0.0f, s1 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const float4 w00 = float4(cw0[2u * c]);
    const float4 w01 = float4(cw0[2u * c + 1u]);
    const float4 w10 = float4(cw1[2u * c]);
    const float4 w11 = float4(cw1[2u * c + 1u]);
    {
      const uint4 v = p0[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d00 += dot(w00, x0) + dot(w01, x1);
      d10 += dot(w10, x0) + dot(w11, x1);
      const float4 sx = x0 + x1;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const float4 x0 = float4(as_type<bfloat4>(v.xy));
      const float4 x1 = float4(as_type<bfloat4>(v.zw));
      d01 += dot(w00, x0) + dot(w01, x1);
      d11 += dot(w10, x0) + dot(w11, x1);
      const float4 sx = x0 + x1;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  acc0[0] += fma(sc0, d00, bi0 * s0);
  acc1[0] += fma(sc1, d10, bi1 * s0);
  if (nr > 1u) {
    acc0[1] += fma(sc0, d01, bi0 * s1);
    acc1[1] += fma(sc1, d11, bi1 * s1);
  }
}

// Hoist Q4_K nibble unpack (`& 0x0F0F0F0Fu`, `>> 4u`, uchar4->float4) once per
// 8-element word across 1..3 or 1..4 active rows (scalar regs, 0 stack spills).
inline void q4_q4_accum_3rows(
    uint4 packed,
    float sc,
    float bi,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    uint n_rows,
    thread float& a0,
    thread float& a1,
    thread float& a2) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  float d0 = 0.0f, s0 = 0.0f;
  float d1 = 0.0f, s1 = 0.0f;
  float d2 = 0.0f, s2 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint pv = packed[c];
    const float4 we = float4(as_type<uchar4>(pv & 0x0F0F0F0Fu));
    const float4 wo = float4(as_type<uchar4>((pv >> 4u) & 0x0F0F0F0Fu));
    {
      const uint4 v = p0[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d0 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (n_rows > 1u) {
      const uint4 v = p1[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d1 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (n_rows > 2u) {
      const uint4 v = p2[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d2 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s2 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  a0 += fma(sc, d0, bi * s0);
  if (n_rows > 1u) a1 += fma(sc, d1, bi * s1);
  if (n_rows > 2u) a2 += fma(sc, d2, bi * s2);
}

inline void q4_q4_accum_4rows(
    uint4 packed,
    float sc,
    float bi,
    const device bfloat* xp0,
    const device bfloat* xp1,
    const device bfloat* xp2,
    const device bfloat* xp3,
    uint nr,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
  const device uint4* p0 = reinterpret_cast<const device uint4*>(xp0);
  const device uint4* p1 = reinterpret_cast<const device uint4*>(xp1);
  const device uint4* p2 = reinterpret_cast<const device uint4*>(xp2);
  const device uint4* p3 = reinterpret_cast<const device uint4*>(xp3);
  float d0 = 0.0f, s0 = 0.0f;
  float d1 = 0.0f, s1 = 0.0f;
  float d2 = 0.0f, s2 = 0.0f;
  float d3 = 0.0f, s3 = 0.0f;
#pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    const uint pv = packed[c];
    const float4 we = float4(as_type<uchar4>(pv & 0x0F0F0F0Fu));
    const float4 wo = float4(as_type<uchar4>((pv >> 4u) & 0x0F0F0F0Fu));
    {
      const uint4 v = p0[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d0 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s0 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 1u) {
      const uint4 v = p1[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d1 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s1 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 2u) {
      const uint4 v = p2[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d2 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s2 += (sx.x + sx.y) + (sx.z + sx.w);
    }
    if (nr > 3u) {
      const uint4 v = p3[c];
      const bfloat4 b0 = as_type<bfloat4>(v.xy);
      const bfloat4 b1 = as_type<bfloat4>(v.zw);
      const float4 xe = float4(b0.x, b0.z, b1.x, b1.z);
      const float4 xo = float4(b0.y, b0.w, b1.y, b1.w);
      d3 += dot(we, xe) + dot(wo, xo);
      const float4 sx = xe + xo;
      s3 += (sx.x + sx.y) + (sx.z + sx.w);
    }
  }
  a0 += fma(sc, d0, bi * s0);
  if (nr > 1u) a1 += fma(sc, d1, bi * s1);
  if (nr > 2u) a2 += fma(sc, d2, bi * s2);
  if (nr > 3u) a3 += fma(sc, d3, bi * s3);
}

inline uchar4 q4_unpack_q6_4(uint bits24) {
  return uchar4(
      uchar(bits24 & 63u),
      uchar((bits24 >> 6u) & 63u),
      uchar((bits24 >> 12u) & 63u),
      uchar((bits24 >> 18u) & 63u));
}

// Extract sub-block `u` (0..7) 2-byte pair from a cached Tiled64 16-byte superblock
// scale vector (`uint4`): `(scale, min)` for Q4_K/Q5_K or `(sc0, sc1)` for Q6_K.
inline uchar2 q4_t64_extract_pair(uint4 sb_s, uint u) {
  const uint word = sb_s[u >> 1u];
  const uint pair = (word >> ((u & 1u) * 16u)) & 0xFFFFu;
  return uchar2(uchar(pair & 0xFFu), uchar(pair >> 8u));
}

inline void q4_unpack_q6_32(
    uint2 p0,
    uint2 p1,
    uint2 p2,
    thread uchar4 (&cw)[8]) {
  const uint w0 = p0.x, w1 = p0.y, w2 = p1.x;
  const uint w3 = p1.y, w4 = p2.x, w5 = p2.y;
  cw[0] = q4_unpack_q6_4(w0);
  cw[1] = q4_unpack_q6_4((w0 >> 24u) | (w1 << 8u));
  cw[2] = q4_unpack_q6_4((w1 >> 16u) | (w2 << 16u));
  cw[3] = q4_unpack_q6_4(w2 >> 8u);
  cw[4] = q4_unpack_q6_4(w3);
  cw[5] = q4_unpack_q6_4((w3 >> 24u) | (w4 << 8u));
  cw[6] = q4_unpack_q6_4((w4 >> 16u) | (w5 << 16u));
  cw[7] = q4_unpack_q6_4(w5 >> 8u);
}

// Pre-scaled dequantized staging into `half` (zero post-MMA scale/bias/xsum).
inline void q4_store_q4_32_half(uint4 packed, float sc, float bi, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint v = packed[j];
    const uint e = v & 0x0F0F0F0Fu;
    const uint o = (v >> 4u) & 0x0F0F0F0Fu;
    const half4 fe = half4(fma(float4(as_type<uchar4>(e)), sv, bv));
    const half4 fo = half4(fma(float4(as_type<uchar4>(o)), sv, bv));
    dst4[2u * j] = half4(fe.x, fo.x, fe.y, fo.y);
    dst4[2u * j + 1u] = half4(fe.z, fo.z, fe.w, fo.w);
  }
}

inline void q4_store_u8_32_half(
    const thread uchar4 (&cw)[8],
    float sc,
    float bi,
    threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = half4(fma(float4(cw[j]), sv, bv));
  }
}

inline void q4_store_q6_32_half(
    const thread uchar4 (&cw)[8],
    float sc0,
    float bi0,
    float sc1,
    float bi1,
    threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  const float4 sv0 = float4(sc0), bv0 = float4(bi0);
  const float4 sv1 = float4(sc1), bv1 = float4(bi1);
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    dst4[j] = half4(fma(float4(cw[j]), sv0, bv0));
  }
#pragma unroll
  for (uint j = 4u; j < 8u; ++j) {
    dst4[j] = half4(fma(float4(cw[j]), sv1, bv1));
  }
}

inline void q4_store_q8_32_half(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
  dst4[0] = half4(fma(float4(as_type<uchar4>(p0.x)), sv, bv));
  dst4[1] = half4(fma(float4(as_type<uchar4>(p0.y)), sv, bv));
  dst4[2] = half4(fma(float4(as_type<uchar4>(p0.z)), sv, bv));
  dst4[3] = half4(fma(float4(as_type<uchar4>(p0.w)), sv, bv));
  dst4[4] = half4(fma(float4(as_type<uchar4>(p1.x)), sv, bv));
  dst4[5] = half4(fma(float4(as_type<uchar4>(p1.y)), sv, bv));
  dst4[6] = half4(fma(float4(as_type<uchar4>(p1.z)), sv, bv));
  dst4[7] = half4(fma(float4(as_type<uchar4>(p1.w)), sv, bv));
}

inline void q4_decode_q4_32_regs(uint4 packed, thread uchar4 (&cw)[8]) {
  const uint w0 = packed.x;
  const uint w1 = packed.y;
  const uint w2 = packed.z;
  const uint w3 = packed.w;
  cw[0] = uchar4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u);
  cw[1] = uchar4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u);
  cw[2] = uchar4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u);
  cw[3] = uchar4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u);
  cw[4] = uchar4(w2 & 15u, (w2 >> 4u) & 15u, (w2 >> 8u) & 15u, (w2 >> 12u) & 15u);
  cw[5] = uchar4((w2 >> 16u) & 15u, (w2 >> 20u) & 15u, (w2 >> 24u) & 15u, w2 >> 28u);
  cw[6] = uchar4(w3 & 15u, (w3 >> 4u) & 15u, (w3 >> 8u) & 15u, (w3 >> 12u) & 15u);
  cw[7] = uchar4((w3 >> 16u) & 15u, (w3 >> 20u) & 15u, (w3 >> 24u) & 15u, w3 >> 28u);
}

inline float q4_dot_u8_32_regs(
    const thread uchar4 (&cw)[8],
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(cw[0]), x0[0]);
  acc += dot(float4(cw[1]), x0[1]);
  acc += dot(float4(cw[2]), x0[2]);
  acc += dot(float4(cw[3]), x0[3]);
  acc += dot(float4(cw[4]), x1[0]);
  acc += dot(float4(cw[5]), x1[1]);
  acc += dot(float4(cw[6]), x1[2]);
  acc += dot(float4(cw[7]), x1[3]);
  return acc;
}

inline float q4_dot_q8_32_u4(
    uint4 p0,
    uint4 p1,
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(as_type<uchar4>(p0.x)), x0[0]);
  acc += dot(float4(as_type<uchar4>(p0.y)), x0[1]);
  acc += dot(float4(as_type<uchar4>(p0.z)), x0[2]);
  acc += dot(float4(as_type<uchar4>(p0.w)), x0[3]);
  acc += dot(float4(as_type<uchar4>(p1.x)), x1[0]);
  acc += dot(float4(as_type<uchar4>(p1.y)), x1[1]);
  acc += dot(float4(as_type<uchar4>(p1.z)), x1[2]);
  acc += dot(float4(as_type<uchar4>(p1.w)), x1[3]);
  return acc;
}

// Load 32 BF16 activations split into even/odd float4 quads for fast Q4_K nibble
// dot products (1 shift + 2 masks per 8 weights instead of 6 shifts + 7 masks).
inline float q4_load_bf16_32_eo(
    device const bfloat* src,
    thread float4 (&xe)[4],
    thread float4 (&xo)[4]) {
  const device uint4* p = reinterpret_cast<device const uint4*>(src);
  const uint4 a = p[0];
  const uint4 b = p[1];
  const uint4 c = p[2];
  const uint4 d = p[3];
  const bfloat4 a0 = as_type<bfloat4>(a.xy);
  const bfloat4 a1 = as_type<bfloat4>(a.zw);
  const bfloat4 b0 = as_type<bfloat4>(b.xy);
  const bfloat4 b1 = as_type<bfloat4>(b.zw);
  const bfloat4 c0 = as_type<bfloat4>(c.xy);
  const bfloat4 c1 = as_type<bfloat4>(c.zw);
  const bfloat4 d0 = as_type<bfloat4>(d.xy);
  const bfloat4 d1 = as_type<bfloat4>(d.zw);
  xe[0] = float4(a0.x, a0.z, a1.x, a1.z);
  xo[0] = float4(a0.y, a0.w, a1.y, a1.w);
  xe[1] = float4(b0.x, b0.z, b1.x, b1.z);
  xo[1] = float4(b0.y, b0.w, b1.y, b1.w);
  xe[2] = float4(c0.x, c0.z, c1.x, c1.z);
  xo[2] = float4(c0.y, c0.w, c1.y, c1.w);
  xe[3] = float4(d0.x, d0.z, d1.x, d1.z);
  xo[3] = float4(d0.y, d0.w, d1.y, d1.w);
  const float4 s0 = (xe[0] + xo[0]) + (xe[1] + xo[1]);
  const float4 s1 = (xe[2] + xo[2]) + (xe[3] + xo[3]);
  const float4 s = s0 + s1;
  return (s.x + s.y) + (s.z + s.w);
}

inline float q4_dot_q4_32_eo(
    uint4 packed,
    const thread float4 (&xe)[4],
    const thread float4 (&xo)[4]) {
  float acc = dot(float4(as_type<uchar4>(packed.x & 0x0F0F0F0Fu)), xe[0]);
  acc += dot(float4(as_type<uchar4>((packed.x >> 4u) & 0x0F0F0F0Fu)), xo[0]);
  acc += dot(float4(as_type<uchar4>(packed.y & 0x0F0F0F0Fu)), xe[1]);
  acc += dot(float4(as_type<uchar4>((packed.y >> 4u) & 0x0F0F0F0Fu)), xo[1]);
  acc += dot(float4(as_type<uchar4>(packed.z & 0x0F0F0F0Fu)), xe[2]);
  acc += dot(float4(as_type<uchar4>((packed.z >> 4u) & 0x0F0F0F0Fu)), xo[2]);
  acc += dot(float4(as_type<uchar4>(packed.w & 0x0F0F0F0Fu)), xe[3]);
  acc += dot(float4(as_type<uchar4>((packed.w >> 4u) & 0x0F0F0F0Fu)), xo[3]);
  return acc;
}

inline void q4_decode_q5_32_from_words(
    uint w0, uint w1, uint w2, uint w3, uint w4,
    thread uchar4 (&cw)[8]) {
  cw[0] = moe_unpack_q5_4(w0);
  cw[1] = moe_unpack_q5_4((w0 >> 20u) | (w1 << 12u));
  cw[2] = moe_unpack_q5_4(w1 >> 8u);
  cw[3] = moe_unpack_q5_4((w1 >> 28u) | (w2 << 4u));
  cw[4] = moe_unpack_q5_4((w2 >> 16u) | (w3 << 16u));
  cw[5] = moe_unpack_q5_4(w3 >> 4u);
  cw[6] = moe_unpack_q5_4((w3 >> 24u) | (w4 << 8u));
  cw[7] = moe_unpack_q5_4(w4 >> 12u);
}

// Raw integer staging into `half` (0-ULP exact for all u4/u5/u8 codes 0..255).
inline void q4_stage_q4_32_raw_half(uint4 packed, threadgroup half* dst) {
  uchar4 cw[8];
  q4_decode_q4_32_regs(packed, cw);
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = half4(cw[j]);
  }
}

inline void q4_stage_q5_32_raw_half(const device uint* w_ptr, threadgroup half* dst) {
  uchar4 cw[8];
  moe_decode_q5_32_regs(w_ptr, cw);
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = half4(cw[j]);
  }
}

inline void q4_stage_q8_32_raw_half(uint4 w0, uint4 w1, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  dst4[0] = half4(as_type<uchar4>(w0.x));
  dst4[1] = half4(as_type<uchar4>(w0.y));
  dst4[2] = half4(as_type<uchar4>(w0.z));
  dst4[3] = half4(as_type<uchar4>(w0.w));
  dst4[4] = half4(as_type<uchar4>(w1.x));
  dst4[5] = half4(as_type<uchar4>(w1.y));
  dst4[6] = half4(as_type<uchar4>(w1.z));
  dst4[7] = half4(as_type<uchar4>(w1.w));
}

// Compute the 8 row sums of an [8, 32] bfloat slice using 32 lanes (4 lanes/row).
inline void q4_compute_tile_xsum8(
    device const bfloat* x_tile,
    uint K,
    uint step,
    uint lane,
    threadgroup float* dst_xs) {
  const uint r = lane >> 2u;
  const uint c = (lane & 3u) * 8u;
  const uint4 a = *reinterpret_cast<device const uint4*>(
      x_tile + ulong(r) * K + step * 32u + c);
  const float4 s4 = float4(as_type<bfloat4>(a.xy)) + float4(as_type<bfloat4>(a.zw));
  float s = (s4.x + s4.y) + (s4.z + s4.w);
  s += simd_shuffle_xor(s, 1u);
  s += simd_shuffle_xor(s, 2u);
  if ((lane & 3u) == 0u) {
    dst_xs[r] = s;
  }
}

// Exact routed SwiGLU matching `precise_sigmoid.metal.inc` + `quantized_expert_decode.metal.inc`:
// `T silu = T(precise_sigmoid(gate) * gate); T(silu * up)`.
inline bfloat q4_precise_sigmoid(bfloat x) {
  const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(x))));
  const auto y = 1 / (1 + ex);
  return (x < 0) ? y : 1 - y;
}

inline bfloat q4_routed_swiglu(float g_f32, float u_f32) {
  const bfloat gate = bfloat(g_f32);
  const bfloat up = bfloat(u_f32);
  const bfloat silu = bfloat(q4_precise_sigmoid(gate) * gate);
  return bfloat(silu * up);
}

// Exact shared SwiGLU matching `shared_expert_decode.metal.inc`:
// `sigmoid_table[as_type<ushort>(T(g))] * T(g) * T(u)`.
inline bfloat q4_shared_swiglu(float g_f32, float u_f32, device const bfloat* sigmoid_table) {
  const bfloat gate = bfloat(g_f32);
  const bfloat up = bfloat(u_f32);
  const bfloat sig = sigmoid_table[as_type<ushort>(gate)];
  const bfloat silu = bfloat(sig * gate);
  return bfloat(silu * up);
}

// ============================================================================
// Stage 1: GPU Grouping (1 TG x 512 threads, E <= 512)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_moe_group(
    device const uint* selected [[buffer(0)]],
    device Q4MoeTile* tiles [[buffer(1)]],
    device Q4MoeTileCount* tile_count [[buffer(2)]],
    device uint* routes [[buffer(3)]],
    device uint* inverse [[buffer(4)]],
    device uint* tile_lists [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup uint totals_t[16];
  threadgroup uint totals_s[16];
  threadgroup uint16_t tg_sel[512];
  threadgroup atomic_uint col_cnt;
  threadgroup atomic_uint nax_cnt;
  threadgroup uint routed_tiles_tg;

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  if (tid == 0u) {
    atomic_store_explicit(&col_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&nax_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool use_tg_sel = total_routes <= 512u;
  for (uint r = tid; r < total_routes; r += 512u) {
    const uint e = selected[r];
    if (use_tg_sel) {
      tg_sel[r] = uint16_t(e < p.experts ? e : 0xFFFFu);
    }
    if (e < p.experts) {
      atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    } else {
      inverse[r] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = tid < p.experts
      ? atomic_load_explicit(counts + tid, memory_order_relaxed)
      : 0u;
  const uint nt = (count + p.tile_rows - 1u) / p.tile_rows;

  // 16-SG exclusive prefix sums for tile offsets (`nt`) and packed slot offsets (`count`).
  uint tile_start = simd_prefix_exclusive_sum(nt);
  uint slot_start = simd_prefix_exclusive_sum(count);
  if (lane == 31u) {
    totals_t[sg] = tile_start + nt;
    totals_s[sg] = slot_start + count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    tile_start += totals_t[i];
    slot_start += totals_s[i];
  }
  if (tid == 511u) {
    routed_tiles_tg = tile_start + nt;
  }

  const uint col_hidden_base = p.max_nax_tiles * p.tile_rows;
  for (uint t = 0u; t < nt; ++t) {
    const uint tile_idx = tile_start + t;
    const uint live = min(p.tile_rows, count - t * p.tile_rows);
    const uint sbase = slot_start + t * p.tile_rows;
    if (live <= p.col_cutoff) {
      const uint pos = atomic_fetch_add_explicit(&col_cnt, 1u, memory_order_relaxed);
      tile_lists[pos] = tile_idx;
      tiles[tile_idx] = {tid, live, sbase, col_hidden_base + sbase};
    } else {
      const uint pos = atomic_fetch_add_explicit(&nax_cnt, 1u, memory_order_relaxed);
      tile_lists[p.max_tiles + pos] = tile_idx;
      tiles[tile_idx] = {tid, live, sbase, pos * p.tile_rows};
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Deterministic in-order route scatter per expert (zero atomics).
  if (tid < p.experts && count > 0u) {
    uint slot = 0u;
    if (use_tg_sel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    } else {
      for (uint r = 0u; r < total_routes; ++r) {
        if (selected[r] == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    }
  }

  // Unified shared expert tiles (expert == E, ALWAYS routed to nax_list).
  const uint routed_tiles = routed_tiles_tg;
  const uint shared_tiles = (p.rows + p.tile_rows - 1u) / p.tile_rows;
  for (uint t = tid; t < shared_tiles; t += 512u) {
    const uint tile_idx = routed_tiles + t;
    const uint live = min(p.tile_rows, p.rows - t * p.tile_rows);
    const uint sbase = total_routes + t * p.tile_rows;
    const uint pos = atomic_fetch_add_explicit(&nax_cnt, 1u, memory_order_relaxed);
    tile_lists[p.max_tiles + pos] = tile_idx;
    tiles[tile_idx] = {p.experts, live, sbase, pos * p.tile_rows};
  }
  for (uint r = tid; r < p.rows; r += 512u) {
    routes[total_routes + r] = r;
    inverse[total_routes + r] = total_routes + r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    const uint c_tiles = atomic_load_explicit(&col_cnt, memory_order_relaxed);
    const uint n_tiles = atomic_load_explicit(&nax_cnt, memory_order_relaxed);

    tile_count->total_tiles = live_tiles;
    tile_count->col_tiles = c_tiles;
    tile_count->nax_tiles = n_tiles;

    tile_count->gather_grid[0] = n_tiles;
    tile_count->gather_grid[1] = (p.hidden + 255u) / 256u;
    tile_count->gather_grid[2] = 1u;

    tile_count->col_gu_grid[0] = c_tiles > 0u ? ((p.intermediate + 7u) / 8u) : 0u;
    tile_count->col_gu_grid[1] = c_tiles;
    tile_count->col_gu_grid[2] = 1u;

    tile_count->nax_gu_grid[0] = n_tiles > 0u ? ((p.intermediate + 31u) / 32u) : 0u;
    tile_count->nax_gu_grid[1] = n_tiles;
    tile_count->nax_gu_grid[2] = 1u;

    tile_count->col_dn_grid[0] = c_tiles > 0u ? ((p.hidden + 15u) / 16u) : 0u;
    tile_count->col_dn_grid[1] = c_tiles;
    tile_count->col_dn_grid[2] = 1u;

    tile_count->nax_dn_grid[0] = n_tiles > 0u ? ((p.hidden + 63u) / 64u) : 0u;
    tile_count->nax_dn_grid[1] = n_tiles;
    tile_count->nax_dn_grid[2] = 1u;
  }
}

// ============================================================================
// Stage 2: Indirect Gather (nax_tiles ONLY, zero-padded to 8 rows)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_gather(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const Q4MoeTileCount* count [[buffer(4)]],
    device bfloat* gathered [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (group.x >= count->nax_tiles) return;
  const uint col = group.y * 256u + (tid & 31u) * 8u;
  if (col >= p.hidden) return;

  const uint tile_idx = tile_lists[p.max_tiles + group.x];
  const Q4MoeTile t = tiles[tile_idx];
  const uint row_i = tid >> 5u; // 0..7
  uint4 val = uint4(0u);
  if (row_i < t.rows) {
    const uint tok = routes[t.slot_base + row_i];
    val = *reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden + col);
  }
  *reinterpret_cast<device uint4*>(
      gathered + ulong(t.aux_base + row_i) * p.hidden + col) = val;
}

// ============================================================================
// Stage 3A: Direct-Gather COL Gate/Up + SwiGLU (routed tiles, live_rows 1..2)
// ============================================================================

template <int GateBits>
inline void qwen4_moe_col_gu_run(
    device const bfloat* x,
    device const uint* routes,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->col_tiles) return;
  constexpr uint kLanes = 8u;
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.intermediate) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  const ulong row_idx = ulong(t.expert) * I + col;
  const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
  const device uint* gw_row = rg_w + row_idx * row_w_words;
  const device uchar2* gs_row =
      reinterpret_cast<device const uchar2*>(rg_s) + row_idx * ulong(n_groups);
  const device half2* gb_row =
      reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);

  const device uint* uw_row = ru_w + row_idx * row_w_words;
  const device uchar2* us_row =
      reinterpret_cast<device const uchar2*>(ru_s) + row_idx * ulong(n_groups);
  const device half2* ub_row =
      reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);

  const uint rx0 = routes[t.slot_base];
  const device bfloat* xp0 = x + ulong(rx0) * K;
  const uint rx1 = (n_rows > 1u) ? routes[t.slot_base + 1u] : rx0;
  const device bfloat* xp1 = x + ulong(rx1) * K;

  float ag0 = 0.0f, au0 = 0.0f;
  float ag1 = 0.0f, au1 = 0.0f;
  for (uint sb = 0u; sb < n_super; ++sb) {
    const uint g = (sb << 3u) + k_lane;
    const half2 gdm = gb_row[sb];
    const half2 udm = ub_row[sb];
    const uchar2 gsm = gs_row[g];
    const uchar2 usm = us_row[g];
    const float gs = float(gdm.x) * float(gsm.x);
    const float gb = -(float(gdm.y) * float(gsm.y));
    const float us = float(udm.x) * float(usm.x);
    const float ub = -(float(udm.y) * float(usm.y));

    uchar4 gw[8], uw[8];
    if constexpr (GateBits == 4) {
      const uint4 gp = *reinterpret_cast<device const uint4*>(gw_row + ulong(g) * 4ul);
      const uint4 up = *reinterpret_cast<device const uint4*>(uw_row + ulong(g) * 4ul);
      q4_decode_q4_32_regs(gp, gw);
      q4_decode_q4_32_regs(up, uw);
    } else {
      moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
      moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
    }

    const uint k0 = g << 5u;
    float4 x0[4], x1[4];
    moe_load_bf16_32(xp0 + k0, x0, x1);
    const float xsum0 = q4_sum_bf16_32(x0, x1);
    ag0 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum0);
    au0 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum0);

    if (n_rows > 1u) {
      moe_load_bf16_32(xp1 + k0, x0, x1);
      const float xsum1 = q4_sum_bf16_32(x0, x1);
      ag1 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum1);
      au1 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum1);
    }
  }

  ag0 = moe_reduce_k_lanes<kLanes>(ag0);
  au0 = moe_reduce_k_lanes<kLanes>(au0);
  if (k_lane == 0u) {
    hidden[ulong(t.aux_base) * I + col] = q4_routed_swiglu(ag0, au0);
  }
  if (n_rows > 1u) {
    ag1 = moe_reduce_k_lanes<kLanes>(ag1);
    au1 = moe_reduce_k_lanes<kLanes>(au1);
    if (k_lane == 0u) {
      hidden[ulong(t.aux_base + 1u) * I + col] = q4_routed_swiglu(ag1, au1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_gu_q4k(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_run<4>(
      x, routes, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_gu_q5k(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_run<5>(
      x, routes, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, group, lane, sg);
}

// ============================================================================
// Stage 3B: 2-SG NAX Gate/Up + SwiGLU (routed live >= 3 AND unified shared Q8_0)
// ============================================================================

template <int GateBits>
inline void qwen4_moe_nax_gu_run(
    device bfloat* gathered,
    device const bfloat* sigmoid_table,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    threadgroup half* stage,
    threadgroup float* sg_sc,
    threadgroup float* sg_bi,
    threadgroup float* sg_xs,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->nax_tiles) return;
  const uint tile_idx = tile_lists[p.max_tiles + group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const bool is_shared = (t.expert == p.experts);
  const bool is_up = (sg == 1u);
  device bfloat* x_tile = gathered + ulong(t.aux_base) * K;
  threadgroup half* my_stage = stage + sg * 2048u;
  threadgroup float* my_sc_base = sg_sc + sg * 64u;
  threadgroup float* my_bi_base = sg_bi + sg * 64u;
  threadgroup float* my_xs_base = sg_xs + sg * 16u;

  constexpr auto desc = matmul2d_descriptor(
      8, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), 8}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + 1024u, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, 8>(0, 0);
  auto b0 = bt0.template slice<32, 32>(0, 0);
  auto b1 = bt1.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  if (is_shared) {
    const uint row_idx = origin + lane;
    const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
        (is_up ? su_w : sg_w) + ulong(row_idx) * ulong(K >> 2u));
    const device half* s_row = (is_up ? su_s : sg_s) + ulong(row_idx) * ulong(n_steps);
    const device half* b_row = (is_up ? su_b : sg_b) + ulong(row_idx) * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      q4_stage_q8_32_raw_half(
          w_u4[step * 2u], w_u4[step * 2u + 1u],
          my_stage + buf * 1024u + lane * 32u);
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  } else {
    const ulong row_idx = ulong(t.expert) * I + origin + lane;
    const uint n_super = K >> 8u;
    const device uint* w_row =
        (is_up ? ru_w : rg_w) + row_idx * (ulong(n_steps) * ulong(GateBits));
    const device uchar2* s_row =
        reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
        row_idx * ulong(n_steps);
    const device half2* b_row =
        reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b) +
        row_idx * ulong(n_super);

    half2 cur_dm = b_row[0];
    for (uint step = 0u; step < n_steps; ++step) {
      if ((step & 7u) == 0u && step > 0u) {
        cur_dm = b_row[step >> 3u];
      }
      const uchar2 sm = s_row[step];
      const uint buf = step & 1u;
      threadgroup half* dst = my_stage + buf * 1024u + lane * 32u;
      if constexpr (GateBits == 4) {
        const uint4 packed = *reinterpret_cast<device const uint4*>(w_row + ulong(step) * 4ul);
        q4_stage_q4_32_raw_half(packed, dst);
      } else {
        q4_stage_q5_32_raw_half(w_row + ulong(step) * 5ul, dst);
      }
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(cur_dm.x) * float(sm.x);
      bi_ptr[lane] = -(float(cur_dm.y) * float(sm.y));
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* gate_f32 = reinterpret_cast<threadgroup float*>(stage);
  if (!is_up) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        gate_f32[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint c = uint(idx[0]);
        const ulong dst_idx = ulong(t.aux_base + r) * I + origin + c;
        if (r < t.rows) {
          const float gv = gate_f32[r * 32u + c];
          const float uv = float(acc[i]);
          hidden[dst_idx] = is_shared
              ? q4_shared_swiglu(gv, uv, sigmoid_table)
              : q4_routed_swiglu(gv, uv);
        } else {
          hidden[dst_idx] = bfloat(0.0f);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_gu_q4k(
    device bfloat* gathered [[buffer(0)]],
    device const bfloat* sigmoid_table [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    device const uint* sg_w [[buffer(13)]],
    device const half* sg_s [[buffer(14)]],
    device const half* sg_b [[buffer(15)]],
    device const uint* su_w [[buffer(16)]],
    device const half* su_s [[buffer(17)]],
    device const half* su_b [[buffer(18)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_gu_run<4>(
      gathered, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_gu_q5k(
    device bfloat* gathered [[buffer(0)]],
    device const bfloat* sigmoid_table [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    device const uint* sg_w [[buffer(13)]],
    device const half* sg_s [[buffer(14)]],
    device const half* sg_b [[buffer(15)]],
    device const uint* su_w [[buffer(16)]],
    device const half* su_s [[buffer(17)]],
    device const half* su_b [[buffer(18)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_gu_run<5>(
      gathered, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

// ============================================================================
// Stage 4A: COL Down (routed tiles, live_rows 1..2, Affine Q5_1 or Q8_0)
// ============================================================================

template <int DownBits>
inline void qwen4_moe_col_dn_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->col_tiles) return;
  constexpr uint kLanes = 4u;
  const uint k_lane = lane & 3u;
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group.x * 16u + sg * 8u + r_id;
  if (col >= p.hidden) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint n_groups = K >> 5u;

  const ulong row_idx = ulong(t.expert) * D + col;
  const device uint* w_row = rd_w + row_idx * (ulong(n_groups) * ulong(DownBits));
  const device half* s_row = rd_s + row_idx * ulong(n_groups);
  const device half* b_row = rd_b + row_idx * ulong(n_groups);

  const device bfloat* x0_row = hidden + ulong(t.aux_base) * K;
  const device bfloat* x1_row = hidden + ulong(t.aux_base + 1u) * K;

  float a0 = 0.0f;
  float a1 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const float sc = float(s_row[g]);
    const float bi = float(b_row[g]);
    const uint k0 = g << 5u;
    if constexpr (DownBits == 5) {
      uchar4 cw[8];
      moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
      float4 x0[4], x1[4];
      moe_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        moe_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    } else {
      const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
      const uint4 p0 = w_u4[g * 2u];
      const uint4 p1 = w_u4[g * 2u + 1u];
      float4 x0[4], x1[4];
      moe_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        moe_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    }
  }

  a0 = moe_reduce_k_lanes<kLanes>(a0);
  if (k_lane == 0u) {
    projected[ulong(t.slot_base) * D + col] = bfloat(a0);
  }
  if (n_rows > 1u) {
    a1 = moe_reduce_k_lanes<kLanes>(a1);
    if (k_lane == 0u) {
      projected[ulong(t.slot_base + 1u) * D + col] = bfloat(a1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_dn_a5(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_dn_a8(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p, group, lane, sg);
}

// ============================================================================
// Stage 4B: 2-SG NAX Down (BN=64, routed Affine Q5_1/Q8_0 AND shared Q8_0)
// ============================================================================

template <int DownBits>
inline void qwen4_moe_nax_dn_run(
    device bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    threadgroup half* stage,
    threadgroup float* sg_sc,
    threadgroup float* sg_bi,
    threadgroup float* sg_xs,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->nax_tiles) return;
  const uint D = p.hidden;
  const uint K = p.intermediate;
  const uint origin = group.x * 64u + sg * 32u;
  if (origin >= D) return;

  const uint tile_idx = tile_lists[p.max_tiles + group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const bool is_shared = (t.expert == p.experts);

  device bfloat* x_tile = hidden + ulong(t.aux_base) * K;
  threadgroup half* my_stage = stage + sg * 2048u;
  threadgroup float* my_sc_base = sg_sc + sg * 64u;
  threadgroup float* my_bi_base = sg_bi + sg * 64u;
  threadgroup float* my_xs_base = sg_xs + sg * 16u;

  constexpr auto desc = matmul2d_descriptor(
      8, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), 8}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + 1024u, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, 8>(0, 0);
  auto b0 = bt0.template slice<32, 32>(0, 0);
  auto b1 = bt1.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  if (is_shared) {
    const uint row_idx = origin + lane;
    const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
        sd_w + ulong(row_idx) * ulong(K >> 2u));
    const device half* s_row = sd_s + ulong(row_idx) * ulong(n_steps);
    const device half* b_row = sd_b + ulong(row_idx) * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      q4_stage_q8_32_raw_half(
          w_u4[step * 2u], w_u4[step * 2u + 1u],
          my_stage + buf * 1024u + lane * 32u);
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  } else {
    const ulong row_idx = ulong(t.expert) * D + origin + lane;
    const device uint* w_row = rd_w + row_idx * (ulong(n_steps) * ulong(DownBits));
    const device half* s_row = rd_s + row_idx * ulong(n_steps);
    const device half* b_row = rd_b + row_idx * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      threadgroup half* dst = my_stage + buf * 1024u + lane * 32u;
      if constexpr (DownBits == 5) {
        q4_stage_q5_32_raw_half(w_row + ulong(step) * 5ul, dst);
      } else {
        const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
        q4_stage_q8_32_raw_half(w_u4[step * 2u], w_u4[step * 2u + 1u], dst);
      }
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]);
    const uint c = uint(idx[0]);
    if (r < t.rows) {
      projected[ulong(t.slot_base + r) * D + origin + c] = bfloat(float(acc[i]));
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_dn_a5(
    device bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_dn_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_dn_a8(
    device bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_dn_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

// ============================================================================
// Stage 5: Atomic-Free Exact 8-Lane Fold + Shared Gate Sigmoid Combine
// ============================================================================

template <typename P>
inline void qwen4_moe_combine_run(
    device const bfloat* projected,
    device const uint* inverse,
    device const P* scores,
    device const bfloat* shared_gate,
    device const bfloat* sigmoid_table,
    device bfloat* out,
    constant Q4MoeParams& p,
    uint2 group,
    uint tid,
    uint tg_size) {
  #pragma clang fp contract(off)
  const uint row = group.x;
  if (row >= p.rows) return;
  const bool direct_m1 = (p.flags & 2u) != 0u;
  const uint base = row * p.top_k;
  const uint H = p.hidden;
  const bfloat sg_val = sigmoid_table[as_type<ushort>(shared_gate[row])];

  // M = 1 uses bfloat2 (64 elems/TG at 32 threads -> 32 TGs for H=2048,
  // 40 TGs for H=2560, 1 exact 128B cache line per warp).
  // M >= 2 uses bfloat4 (128 elems/TG at 32 threads -> 16*M..20*M TGs,
  // 4x amortized inverse/score loads, 2 exact 128B cache lines per warp).
  if (p.rows == 1u) {
    const uint col2 = group.y * tg_size + tid;
    const uint H2 = H >> 1u;
    if (col2 >= H2) return;
    const device bfloat2* proj2 = reinterpret_cast<device const bfloat2*>(projected);
    device bfloat2* out2 = reinterpret_cast<device bfloat2*>(out);

    typedef vec<P, 2> P2;
    P2 totals[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      totals[i] = P2(P(0.0f));
    }
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      uint pos;
      if (direct_m1) {
        const uint eid = inverse[slot];
        pos = (eid < p.experts) ? slot : ~0u;
      } else {
        pos = inverse[base + slot];
      }
      const bfloat2 val = (pos != ~0u)
          ? proj2[ulong(pos) * ulong(H2) + ulong(col2)]
          : bfloat2(bfloat(0.0f));
      const float2 prod = float2(P2(val)) * float(scores[base + slot]);
      totals[slot & 7u] = P2(P2(prod) + totals[slot & 7u]);
    }
    P2 total = totals[0];
#pragma unroll
    for (uint i = 1u; i < 8u; ++i) {
      total = P2(totals[i] + total);
    }
    const uint shared_pos = direct_m1 ? p.top_k : inverse[p.rows * p.top_k + row];
    const bfloat2 shared_val = proj2[ulong(shared_pos) * ulong(H2) + ulong(col2)];
    const bfloat2 shared_term = bfloat2(bfloat2(sg_val) * shared_val);
    out2[ulong(row) * ulong(H2) + ulong(col2)] = bfloat2(bfloat2(total) + shared_term);
    return;
  }

  const uint col4 = group.y * tg_size + tid;
  const uint H4 = H >> 2u;
  if (col4 >= H4) return;
  const device bfloat4* proj4 = reinterpret_cast<device const bfloat4*>(projected);
  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

  typedef vec<P, 4> P4;
  P4 totals[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    totals[i] = P4(P(0.0f));
  }
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const uint pos = inverse[base + slot];
    const bfloat4 val = (pos != ~0u)
        ? proj4[ulong(pos) * ulong(H4) + ulong(col4)]
        : bfloat4(bfloat(0.0f));
    const float4 prod = float4(P4(val)) * float(scores[base + slot]);
    totals[slot & 7u] = P4(P4(prod) + totals[slot & 7u]);
  }
  P4 total = totals[0];
#pragma unroll
  for (uint i = 1u; i < 8u; ++i) {
    total = P4(totals[i] + total);
  }
  const uint shared_pos = inverse[p.rows * p.top_k + row];
  const bfloat4 shared_val = proj4[ulong(shared_pos) * ulong(H4) + ulong(col4)];
  const bfloat4 shared_term = bfloat4(bfloat4(sg_val) * shared_val);
  out4[ulong(row) * ulong(H4) + ulong(col4)] = bfloat4(bfloat4(total) + shared_term);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_combine_bf16(
    device const bfloat* projected [[buffer(0)]],
    device const uint* inverse [[buffer(1)]],
    device const bfloat* scores [[buffer(2)]],
    device const bfloat* shared_gate [[buffer(3)]],
    device const bfloat* sigmoid_table [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  qwen4_moe_combine_run<bfloat>(
      projected, inverse, scores, shared_gate, sigmoid_table, out, p, group, tid, tg_size.x);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_combine_f32(
    device const bfloat* projected [[buffer(0)]],
    device const uint* inverse [[buffer(1)]],
    device const float* scores [[buffer(2)]],
    device const bfloat* shared_gate [[buffer(3)]],
    device const bfloat* sigmoid_table [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  qwen4_moe_combine_run<float>(
      projected, inverse, scores, shared_gate, sigmoid_table, out, p, group, tid, tg_size.x);
}

// ============================================================================
// Unified M = 1..=32 Planner (Optional LPT Sort, tile_rows in {8, 16})
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_moe_plan_m16_v2(
    device const uint* selected [[buffer(0)]],
    device Q4MoeTile* tiles [[buffer(1)]],
    device Q4MoeTileCount* tile_count [[buffer(2)]],
    device uint* routes [[buffer(3)]],
    device uint* inverse [[buffer(4)]],
    device uint* tile_lists [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup uint totals_t[16];
  threadgroup uint totals_s[16];
  threadgroup uint totals_h[16];
  threadgroup uint totals_l[16];
  threadgroup uint16_t tg_sel[512];
  threadgroup uint tile_meta[2];

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool use_tg_sel = total_routes <= 512u;
  for (uint r = tid; r < total_routes; r += 512u) {
    const uint e = selected[r];
    if (use_tg_sel) {
      tg_sel[r] = uint16_t(e < p.experts ? e : 0xFFFFu);
    }
    if (e < p.experts) {
      atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    } else {
      inverse[r] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = tid < p.experts
      ? atomic_load_explicit(counts + tid, memory_order_relaxed)
      : 0u;
  const uint nt = (count + p.tile_rows - 1u) / p.tile_rows;
  const uint my_light =
      (nt > 0u && (count - (nt - 1u) * p.tile_rows) <= 3u) ? 1u : 0u;
  const uint my_heavy = nt - my_light;

  uint tile_start = simd_prefix_exclusive_sum(nt);
  uint slot_start = simd_prefix_exclusive_sum(count);
  uint heavy_start = simd_prefix_exclusive_sum(my_heavy);
  uint light_start = simd_prefix_exclusive_sum(my_light);
  if (lane == 31u) {
    totals_t[sg] = tile_start + nt;
    totals_s[sg] = slot_start + count;
    totals_h[sg] = heavy_start + my_heavy;
    totals_l[sg] = light_start + my_light;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    tile_start += totals_t[i];
    slot_start += totals_s[i];
    heavy_start += totals_h[i];
    light_start += totals_l[i];
  }
  if (tid == 511u) {
    tile_meta[0] = tile_start + nt;
    tile_meta[1] = heavy_start + my_heavy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint routed_tiles = tile_meta[0];
  const uint routed_heavy = tile_meta[1];
  const uint shared_tiles = p.shared_active != 0u
      ? ((p.rows + p.tile_rows - 1u) / p.tile_rows)
      : 0u;
  const uint shared_light =
      (shared_tiles > 0u && (p.rows - (shared_tiles - 1u) * p.tile_rows) <= 3u)
          ? 1u
          : 0u;
  const uint shared_heavy = shared_tiles - shared_light;
  const bool lpt = (p.flags & 1u) != 0u;

  for (uint t = 0u; t < nt; ++t) {
    const uint tile_idx = tile_start + t;
    const uint live = min(p.tile_rows, count - t * p.tile_rows);
    const uint sbase = slot_start + t * p.tile_rows;
    tiles[tile_idx] = {tid, live, sbase, sbase};
    if (lpt) {
      if (live >= 4u) {
        tile_lists[shared_heavy + heavy_start + t] = tile_idx;
      } else {
        tile_lists[shared_heavy + routed_heavy + shared_light + light_start] = tile_idx;
      }
    } else {
      tile_lists[tile_idx] = tile_idx;
    }
  }

  if (tid < p.experts && count > 0u) {
    uint slot = 0u;
    if (use_tg_sel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    } else {
      for (uint r = 0u; r < total_routes; ++r) {
        if (selected[r] == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    }
  }

  for (uint t = tid; t < shared_tiles; t += 512u) {
    const uint tile_idx = routed_tiles + t;
    const uint live = min(p.tile_rows, p.rows - t * p.tile_rows);
    const uint sbase = total_routes + t * p.tile_rows;
    tiles[tile_idx] = {p.experts, live, sbase, sbase};
    if (lpt) {
      if (live >= 4u) {
        tile_lists[t] = tile_idx;
      } else {
        tile_lists[shared_heavy + routed_heavy] = tile_idx;
      }
    } else {
      tile_lists[tile_idx] = tile_idx;
    }
  }
  for (uint r = tid; r < p.rows; r += 512u) {
    routes[total_routes + r] = r;
    inverse[total_routes + r] = total_routes + r;
  }

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    tile_count->total_tiles = live_tiles;
    tile_count->col_tiles = live_tiles;
    tile_count->nax_tiles = live_tiles;

    tile_count->gather_grid[0] = 0u;
    tile_count->gather_grid[1] = 0u;
    tile_count->gather_grid[2] = 0u;

    const bool gu_t64 = (p.flags & 16u) != 0u;
    tile_count->col_gu_grid[0] = live_tiles > 0u
        ? (gu_t64 ? ((p.intermediate + 31u) / 32u) : ((p.intermediate + 15u) / 16u))
        : 0u;
    tile_count->col_gu_grid[1] = live_tiles;
    tile_count->col_gu_grid[2] = 1u;

    tile_count->nax_gu_grid[0] = live_tiles > 0u ? ((p.intermediate + 31u) / 32u) : 0u;
    tile_count->nax_gu_grid[1] = live_tiles;
    tile_count->nax_gu_grid[2] = 1u;

    const bool dn_bn64 = (p.flags & 128u) != 0u;
    tile_count->col_dn_grid[0] = live_tiles > 0u
        ? (dn_bn64 ? (p.hidden >> 6u) : ((p.hidden + 31u) / 32u))
        : 0u;
    tile_count->col_dn_grid[1] = live_tiles;
    tile_count->col_dn_grid[2] = 1u;

    tile_count->nax_dn_grid[0] = live_tiles > 0u ? ((p.hidden + 63u) / 64u) : 0u;
    tile_count->nax_dn_grid[1] = live_tiles;
    tile_count->nax_dn_grid[2] = 1u;
  }
}

// Versioned Split COL/NAX M = 1..=32 Planner (`qwen4_moe_plan_m16_split`, kFlagSplitColNax = 64u):
// Partitions live tiles using `p.col_cutoff` into:
//   - heavy tiles (`live > p.col_cutoff`, shared first) -> `tile_lists[0 .. n_heavy)` -> NAX
//   - light tiles (`live <= p.col_cutoff`, shared first) -> `tile_lists[n_heavy .. live_tiles)` -> COL
// Emits separate indirect grids for concurrent `nax_gu || col_gu` and `nax_dn || col_dn` execution.
[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_moe_plan_m16_split_v2(
    device const uint* selected [[buffer(0)]],
    device Q4MoeTile* tiles [[buffer(1)]],
    device Q4MoeTileCount* tile_count [[buffer(2)]],
    device uint* routes [[buffer(3)]],
    device uint* inverse [[buffer(4)]],
    device uint* tile_lists [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup uint totals_t[16];
  threadgroup uint totals_s[16];
  threadgroup uint totals_h[16];
  threadgroup uint totals_l[16];
  threadgroup uint16_t tg_sel[512];
  threadgroup uint tile_meta[2];

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool use_tg_sel = total_routes <= 512u;
  for (uint r = tid; r < total_routes; r += 512u) {
    const uint e = selected[r];
    if (use_tg_sel) {
      tg_sel[r] = uint16_t(e < p.experts ? e : 0xFFFFu);
    }
    if (e < p.experts) {
      atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    } else {
      inverse[r] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint cutoff = p.col_cutoff;
  const uint count = tid < p.experts
      ? atomic_load_explicit(counts + tid, memory_order_relaxed)
      : 0u;
  const uint nt = (count + p.tile_rows - 1u) / p.tile_rows;
  const uint my_light = (nt == 0u)
      ? 0u
      : ((cutoff >= p.tile_rows)
             ? nt
             : (((count - (nt - 1u) * p.tile_rows) <= cutoff) ? 1u : 0u));
  const uint my_heavy = nt - my_light;

  uint tile_start = simd_prefix_exclusive_sum(nt);
  uint slot_start = simd_prefix_exclusive_sum(count);
  uint heavy_start = simd_prefix_exclusive_sum(my_heavy);
  uint light_start = simd_prefix_exclusive_sum(my_light);
  if (lane == 31u) {
    totals_t[sg] = tile_start + nt;
    totals_s[sg] = slot_start + count;
    totals_h[sg] = heavy_start + my_heavy;
    totals_l[sg] = light_start + my_light;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    tile_start += totals_t[i];
    slot_start += totals_s[i];
    heavy_start += totals_h[i];
    light_start += totals_l[i];
  }
  if (tid == 511u) {
    tile_meta[0] = tile_start + nt;
    tile_meta[1] = heavy_start + my_heavy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint routed_tiles = tile_meta[0];
  const uint routed_heavy = tile_meta[1];
  const uint shared_tiles = p.shared_active != 0u
      ? ((p.rows + p.tile_rows - 1u) / p.tile_rows)
      : 0u;
  const uint shared_light = (shared_tiles == 0u)
      ? 0u
      : ((cutoff >= p.tile_rows)
             ? shared_tiles
             : (((p.rows - (shared_tiles - 1u) * p.tile_rows) <= cutoff) ? 1u : 0u));
  const uint shared_heavy = shared_tiles - shared_light;
  const uint n_heavy = shared_heavy + routed_heavy;

  for (uint t = 0u; t < nt; ++t) {
    const uint tile_idx = tile_start + t;
    const uint live = min(p.tile_rows, count - t * p.tile_rows);
    const uint sbase = slot_start + t * p.tile_rows;
    tiles[tile_idx] = {tid, live, sbase, sbase};
    if (live > cutoff) {
      tile_lists[shared_heavy + heavy_start + t] = tile_idx;
    } else {
      tile_lists[n_heavy + shared_light + light_start + (t - my_heavy)] = tile_idx;
    }
  }

  if (tid < p.experts && count > 0u) {
    uint slot = 0u;
    if (use_tg_sel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    } else {
      for (uint r = 0u; r < total_routes; ++r) {
        if (selected[r] == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    }
  }

  for (uint t = tid; t < shared_tiles; t += 512u) {
    const uint tile_idx = routed_tiles + t;
    const uint live = min(p.tile_rows, p.rows - t * p.tile_rows);
    const uint sbase = total_routes + t * p.tile_rows;
    tiles[tile_idx] = {p.experts, live, sbase, sbase};
    if (live > cutoff) {
      tile_lists[t] = tile_idx;
    } else {
      tile_lists[n_heavy + (t - shared_heavy)] = tile_idx;
    }
  }
  for (uint r = tid; r < p.rows; r += 512u) {
    routes[total_routes + r] = r;
    inverse[total_routes + r] = total_routes + r;
  }

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    const uint n_light = live_tiles - n_heavy;
    tile_count->total_tiles = live_tiles;
    tile_count->nax_tiles = n_heavy;
    tile_count->col_tiles = n_light;

    tile_count->gather_grid[0] = 0u;
    tile_count->gather_grid[1] = 0u;
    tile_count->gather_grid[2] = 0u;

    const bool gu_t64 = (p.flags & 16u) != 0u;
    tile_count->col_gu_grid[0] = n_light > 0u
        ? (gu_t64 ? ((p.intermediate + 31u) / 32u) : ((p.intermediate + 15u) / 16u))
        : 0u;
    tile_count->col_gu_grid[1] = n_light;
    tile_count->col_gu_grid[2] = 1u;

    tile_count->nax_gu_grid[0] = n_heavy > 0u ? ((p.intermediate + 31u) / 32u) : 0u;
    tile_count->nax_gu_grid[1] = n_heavy;
    tile_count->nax_gu_grid[2] = 1u;

    const bool dn_bn64 = (p.flags & 128u) != 0u;
    tile_count->col_dn_grid[0] = n_light > 0u
        ? (dn_bn64 ? (p.hidden >> 6u) : ((p.hidden + 31u) / 32u))
        : 0u;
    tile_count->col_dn_grid[1] = n_light;
    tile_count->col_dn_grid[2] = 1u;

    tile_count->nax_dn_grid[0] = n_heavy > 0u ? ((p.hidden + 63u) / 64u) : 0u;
    tile_count->nax_dn_grid[1] = n_heavy;
    tile_count->nax_dn_grid[2] = 1u;
  }
}

// ============================================================================
// Unified Direct-Gather NAX Gate/Up (`m8k1`, `m8k2`, `m16_unified`)
//   - Direct-gather from `x[routes[...]]` (ZERO `qwen4_moe_gather` dispatch!)
//   - Handles BOTH routed (Q4_K/Q5_K, RowMajor or Tiled64) AND shared (`expert == E`, Q8_0)
//   - Pre-scaled `half` staging + MPP `multiply_accumulate` (zero `tmp`, zero post-MMA loop,
//     double-buffered `stage_x` -> 1 threadgroup_barrier per K-step!)
//   - `t.rows <= SimdCutoff`: coalesced SIMD path (Tiled64: 32 contiguous rows/SG!)
//   - `t.rows > SimdCutoff`:  MPP `matmul2d(TileRows, 32, 32)` with KParts in {1, 2}
// ============================================================================

template <int GateBits, ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_gu_unified_run(
    device const bfloat* x,
    device const uint* routes,
    device const bfloat* sigmoid_table,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    threadgroup bfloat* stage_x,
    threadgroup half* stage_w,
    threadgroup uint* tg_rx,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= (((p.flags & 64u) != 0u) ? count->nax_tiles : count->total_tiles)) return;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const bool gu_t64 = (p.flags & 16u) != 0u;
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const bool is_up = (sub_sg == 1u);

  if constexpr (SimdCutoff > 0u) {
  if (n_rows <= SimdCutoff) {
    const uint n_super = K >> 8u;
    const uint n_groups = K >> 5u;
    const uint rx0 = routes[t.slot_base];
    const uint rx1 = (n_rows > 1u) ? routes[t.slot_base + 1u] : rx0;
    const uint rx2 = (n_rows > 2u) ? routes[t.slot_base + 2u] : rx0;
    const device bfloat* xp0 = x + ulong(rx0) * K;
    const device bfloat* xp1 = x + ulong(rx1) * K;
    const device bfloat* xp2 = x + ulong(rx2) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    if (!is_shared && gu_t64) {
      // Tiled64 coalesced SIMD: 32 lanes = 32 contiguous rows in ONE Tiled64 tile.
      // sub_sg=0 computes Gate, sub_sg=1 computes Up (halves live registers vs
      // fused Gate+Up so NAX occupancy stays maximal across M=2..16!).
      const uint col = origin + lane;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < I) {
        const ulong t_idx = ulong(t.expert) * ulong(I >> 6u) + ulong(origin >> 6u);
        const uint rr = (origin & 32u) + lane;
        const uint g_begin = (part * n_groups) / KParts;
        const uint g_end = ((part + 1u) * n_groups) / KParts;
        const device uint* rw_base = is_up ? ru_w : rg_w;
        const device uint4* rs_u4 = reinterpret_cast<device const uint4*>(is_up ? ru_s : rg_s);
        const device half2* rb_h2 = reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b);
        const ulong w_tile_base = t_idx * ulong(n_groups);
        const ulong sb_tile_base = t_idx * ulong(n_super);

        uint4 sb_s = uint4(0u);
        half2 sb_dm = half2(0.0h);
        for (uint g = g_begin; g < g_end; ++g) {
          if (g == g_begin || (g & 7u) == 0u) {
            const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
            sb_s = rs_u4[sb_off];
            sb_dm = rb_h2[sb_off];
          }
          const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
          const uint k0 = g << 5u;
          if constexpr (GateBits == 4) {
            const uint4 gp = reinterpret_cast<device const uint4*>(rw_base)[w_elem];
            q4_q4_accum_3rows(gp, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
          } else {
            uchar4 cw[8];
            moe_decode_q5_32_regs(rw_base + w_elem * 5ul, cw);
            q4_u8_accum_3rows(cw, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
          }
        }
      }
      part_f32[sg * kRowBuf + lane] = a0;
      if (n_rows > 1u) part_f32[sg * kRowBuf + 32u + lane] = a1;
      if (n_rows > 2u) part_f32[sg * kRowBuf + 64u + lane] = a2;
    } else {
      const uint k_lane = lane & 7u;
      const uint r_id = lane >> 3u; // 0..3
      const uint sb_begin = (part * n_super) / KParts;
      const uint sb_end = ((part + 1u) * n_super) / KParts;

      for (uint cb = 0u; cb < 8u; ++cb) {
        const uint col_local = cb * 4u + r_id;
        const uint col = origin + col_local;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        if (col < I) {
          if (is_shared) {
            const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
                (is_up ? su_w : sg_w) + ulong(col) * ulong(K >> 2u));
            const device half* s_row = (is_up ? su_s : sg_s) + ulong(col) * ulong(n_groups);
            const device half* b_row = (is_up ? su_b : sg_b) + ulong(col) * ulong(n_groups);
            const uint g_begin = sb_begin << 3u;
            const uint g_end = sb_end << 3u;
            for (uint g = g_begin + k_lane; g < g_end; g += 8u) {
              const float sc = float(s_row[g]);
              const float bi = float(b_row[g]);
              const uint4 p0 = w_u4[g * 2u];
              const uint4 p1 = w_u4[g * 2u + 1u];
              const uint k0 = g << 5u;
              float4 x0[4], x1[4];
              moe_load_bf16_32(xp0 + k0, x0, x1);
              a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(xp1 + k0, x0, x1);
                a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(xp2 + k0, x0, x1);
                a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            }
          } else {
            const ulong row_idx = ulong(t.expert) * I + col;
            const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
            const device uint* w_row = (is_up ? ru_w : rg_w) + row_idx * row_w_words;
            const device uchar2* s_row =
                reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
                row_idx * ulong(n_groups);
            const device half2* b_row =
                reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b) +
                row_idx * ulong(n_super);
            for (uint sb = sb_begin; sb < sb_end; ++sb) {
              const uint g = (sb << 3u) + k_lane;
              const half2 dm = b_row[sb];
              const uchar2 sm = s_row[g];
              const float sc = float(dm.x) * float(sm.x);
              const float bi = -(float(dm.y) * float(sm.y));
              const uint k0 = g << 5u;
              if constexpr (GateBits == 4) {
                const uint4 gp = *reinterpret_cast<device const uint4*>(w_row + ulong(g) * 4ul);
                q4_q4_accum_3rows(gp, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
              } else {
                uchar4 cw[8];
                moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
                q4_u8_accum_3rows(cw, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
              }
            }
          }
        }
        a0 = moe_reduce_k_lanes<8>(a0);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + col_local] = a0;
        }
        if (n_rows > 1u) {
          a1 = moe_reduce_k_lanes<8>(a1);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 32u + col_local] = a1;
          }
        }
        if (n_rows > 2u) {
          a2 = moe_reduce_k_lanes<8>(a2);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 64u + col_local] = a2;
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && origin + lane < I) {
      for (uint r = 0u; r < n_rows; ++r) {
        float gv = part_f32[0u * kRowBuf + r * 32u + lane];
        float uv = part_f32[1u * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          gv += part_f32[2u * kRowBuf + r * 32u + lane];
          uv += part_f32[3u * kRowBuf + r * 32u + lane];
        }
        hidden[ulong(t.slot_base + r) * I + origin + lane] = is_shared
            ? q4_shared_swiglu(gv, uv, sigmoid_table)
            : q4_routed_swiglu(gv, uv);
      }
    }
    return;
  }
  }

  // NAX direct-gather pre-scaled `multiply_accumulate` path (`n_rows > SimdCutoff`).
  if (tid < uint(TileRows)) {
    tg_rx[tid] = (tid < n_rows) ? routes[t.slot_base + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup bfloat* my_sx0 = stage_x + part * uint(TileRows) * 32u;
  threadgroup bfloat* my_sx1 = stage_x + (KParts + part) * uint(TileRows) * 32u;
  threadgroup half* my_sw = stage_w + sg * 1024u;

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at0(
      my_sx0, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at1(
      my_sx1, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at0.template slice<32, TileRows>(0, 0);
  auto a1 = at1.template slice<32, TileRows>(0, 0);
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint n_super = K >> 8u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint max_iters = (n_steps + KParts - 1u) / KParts;
  const uint local_tid = sub_sg * 32u + lane;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < I;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            (is_up ? su_w : sg_w) + ulong(min(col_lane, I - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? (is_up ? su_s : sg_s) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? (is_up ? su_b : sg_b) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;

  const device uint* rw_base = is_up ? ru_w : rg_w;
  const device uchar* rs_base = is_up ? ru_s : rg_s;
  const device half* rb_base = is_up ? ru_b : rg_b;

  const ulong r_row_idx = ulong(t.expert) * I + min(col_lane, I - 1u);
  const device uint* rw_row = (!is_shared && !gu_t64)
      ? rw_base + r_row_idx * (ulong(n_steps) * ulong(GateBits))
      : nullptr;
  const device uchar2* rs_row = (!is_shared && !gu_t64)
      ? reinterpret_cast<device const uchar2*>(rs_base) + r_row_idx * ulong(n_steps)
      : nullptr;
  const device half2* rb_row = (!is_shared && !gu_t64)
      ? reinterpret_cast<device const half2*>(rb_base) + r_row_idx * ulong(n_super)
      : nullptr;

  const ulong t64_tile = ulong(t.expert) * ulong(I >> 6u) + ulong(origin >> 6u);
  const uint t64_rr = (origin & 32u) + lane;
  const ulong t64_w_base = t64_tile * ulong(n_steps);
  const ulong t64_sb_base = t64_tile * ulong(n_super);

  const uint x_r = (TileRows == 8) ? (lane >> 2u) : (local_tid >> 2u);
  const uint x_c = ((TileRows == 8) ? (lane & 3u) : (local_tid & 3u)) * 8u;
  const bool x_do_store = (TileRows == 8) ? (sub_sg == 0u) : true;
  const bool x_row_valid = x_do_store && (x_r < n_rows);
  const ulong x_row_off = x_row_valid ? (ulong(tg_rx[x_r]) * K + x_c) : 0ul;

  uint4 sb_s = uint4(0u);
  half2 sb_dm = half2(0.0h);

  for (uint it = 0u; it < max_iters; ++it) {
    const uint step = step_begin + it;
    const bool active = step < step_end;
    const uint buf = it & 1u;
    threadgroup bfloat* cur_sx = buf ? my_sx1 : my_sx0;
    if (it > 0u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
      if (x_do_store) {
        const uint4 xv = x_row_valid
            ? *reinterpret_cast<device const uint4*>(x + x_row_off + step * 32u)
            : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(cur_sx + x_r * 32u + x_c) = xv;
      }

      if (col_valid) {
        if (is_shared) {
          q4_store_q8_32_half(
              sw_u4[step * 2u], sw_u4[step * 2u + 1u],
              float(ss_row[step]), float(sb_row[step]), my_sw + lane * 32u);
        } else if (gu_t64) {
          if (step == step_begin || (step & 7u) == 0u) {
            const ulong sb_off = (t64_sb_base + ulong(step >> 3u)) * 64ul + ulong(t64_rr);
            sb_s = reinterpret_cast<device const uint4*>(rs_base)[sb_off];
            sb_dm = reinterpret_cast<device const half2*>(rb_base)[sb_off];
          }
          const uchar2 sm = q4_t64_extract_pair(sb_s, step & 7u);
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          const ulong w_elem = (t64_w_base + ulong(step)) * 64ul + ulong(t64_rr);
          if constexpr (GateBits == 4) {
            const uint4 packed = reinterpret_cast<device const uint4*>(rw_base)[w_elem];
            q4_store_q4_32_half(packed, sc, bi, my_sw + lane * 32u);
          } else {
            uchar4 cw[8];
            moe_decode_q5_32_regs(rw_base + w_elem * 5ul, cw);
            q4_store_u8_32_half(cw, sc, bi, my_sw + lane * 32u);
          }
        } else {
          if (step == step_begin || (step & 7u) == 0u) {
            sb_dm = rb_row[step >> 3u];
          }
          const uchar2 sm = rs_row[step];
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          if constexpr (GateBits == 4) {
            const uint4 packed =
                *reinterpret_cast<device const uint4*>(rw_row + ulong(step) * 4ul);
            q4_store_q4_32_half(packed, sc, bi, my_sw + lane * 32u);
          } else {
            uchar4 cw[8];
            moe_decode_q5_32_regs(rw_row + ulong(step) * 5ul, cw);
            q4_store_u8_32_half(cw, sc, bi, my_sw + lane * 32u);
          }
        }
      } else {
        threadgroup half4* dst4 =
            reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          dst4[j] = half4(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      if (buf) {
        op.run(a1, b0, acc);
      } else {
        op.run(a0, b0, acc);
      }
    }
  }

  // Reuse each SG's own 2048 B `stage_w` slot (`512` floats) as `my_part` so
  // `simdgroup_barrier` is race-free for both `TileRows == 8` and `TileRows == 16`.
  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kPartStride = 512u;
  threadgroup float* my_part = part_f32 + sg * kPartStride;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 32u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    if (origin + c < I) {
      float gv = part_f32[0u * kPartStride + idx];
      float uv = part_f32[1u * kPartStride + idx];
      if constexpr (KParts == 2u) {
        gv += part_f32[2u * kPartStride + idx];
        uv += part_f32[3u * kPartStride + idx];
      }
      hidden[ulong(t.slot_base + r) * I + origin + c] = is_shared
          ? q4_shared_swiglu(gv, uv, sigmoid_table)
          : q4_routed_swiglu(gv, uv);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(NAME, BITS, TILE_ROWS, KPARTS, CUTOFF)  \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(         \
      device const bfloat* x [[buffer(0)]],                                     \
      device const uint* routes [[buffer(1)]],                                  \
      device const bfloat* sigmoid_table [[buffer(2)]],                         \
      device const Q4MoeTile* tiles [[buffer(3)]],                              \
      device const uint* tile_lists [[buffer(4)]],                              \
      device const uint* rg_w [[buffer(5)]],                                    \
      device const uchar* rg_s [[buffer(6)]],                                   \
      device const half* rg_b [[buffer(7)]],                                    \
      device const uint* ru_w [[buffer(8)]],                                    \
      device const uchar* ru_s [[buffer(9)]],                                   \
      device const half* ru_b [[buffer(10)]],                                   \
      device const Q4MoeTileCount* count [[buffer(11)]],                        \
      device bfloat* hidden [[buffer(12)]],                                     \
      constant Q4MoeParams& p [[buffer(13)]],                                   \
      device const uint* sg_w [[buffer(14)]],                                   \
      device const half* sg_s [[buffer(15)]],                                   \
      device const half* sg_b [[buffer(16)]],                                   \
      device const uint* su_w [[buffer(17)]],                                   \
      device const half* su_s [[buffer(18)]],                                   \
      device const half* su_b [[buffer(19)]],                                   \
      uint2 group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    alignas(16) threadgroup bfloat stage_x[2 * KPARTS * TILE_ROWS * 32];        \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                    \
    threadgroup uint tg_rx[TILE_ROWS];                                          \
    qwen4_moe_nax_gu_unified_run<BITS, TILE_ROWS, KPARTS, CUTOFF>(              \
        x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,          \
        ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b, \
        stage_x, stage_w, tg_rx, group, tid, lane, sg);                         \
  }

DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m8k1, 4, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m8k1, 5, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m8k2, 4, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m8k2, 5, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m16_unified, 4, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m16_unified, 5, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m16_split, 4, 16, 2, 0)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m16_split, 5, 16, 2, 0)

// Pre-scaled NAX Gate/Up for Q6_K (RowMajor or Tiled64; two 16-group scales per
// 32-step -> stage dequantized `half` weights directly into `stage_w` and run
// MPP `multiply_accumulate` with double-buffered `stage_x` & 1 barrier/K-step).
template <ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_gu_q6k_unified_run(
    device const bfloat* x,
    device const uint* routes,
    device const bfloat* sigmoid_table,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    threadgroup bfloat* stage_x,
    threadgroup half* stage_w,
    threadgroup uint* tg_rx,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= (((p.flags & 64u) != 0u) ? count->nax_tiles : count->total_tiles)) return;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const bool gu_t64 = (p.flags & 16u) != 0u;
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const bool is_up = (sub_sg == 1u);

  if constexpr (SimdCutoff > 0u) {
  if (n_rows <= SimdCutoff) {
    const uint n_super = K >> 8u;
    const uint n_groups = K >> 5u;
    const uint rx0 = routes[t.slot_base];
    const uint rx1 = (n_rows > 1u) ? routes[t.slot_base + 1u] : rx0;
    const uint rx2 = (n_rows > 2u) ? routes[t.slot_base + 2u] : rx0;
    const device bfloat* xp0 = x + ulong(rx0) * K;
    const device bfloat* xp1 = x + ulong(rx1) * K;
    const device bfloat* xp2 = x + ulong(rx2) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    if (!is_shared && gu_t64) {
      // Tiled64 coalesced SIMD for Q6_K: sub_sg=0 Gate, sub_sg=1 Up (half registers!).
      const uint col = origin + lane;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < I) {
        const ulong t_idx = ulong(t.expert) * ulong(I >> 6u) + ulong(origin >> 6u);
        const uint rr = (origin & 32u) + lane;
        const uint g_begin = (part * n_groups) / KParts;
        const uint g_end = ((part + 1u) * n_groups) / KParts;
        const device uint2* rw_u2 = reinterpret_cast<device const uint2*>(is_up ? ru_w : rg_w);
        const device uint4* rs_u4 = reinterpret_cast<device const uint4*>(is_up ? ru_s : rg_s);
        const device half* rb_ptr = is_up ? ru_b : rg_b;
        const ulong w_tile_base = t_idx * ulong(n_groups);
        const ulong sb_tile_base = t_idx * ulong(n_super);

        uint4 sb_s = uint4(0u);
        float sb_df = 0.0f;
        for (uint g = g_begin; g < g_end; ++g) {
          if (g == g_begin || (g & 7u) == 0u) {
            const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
            sb_s = rs_u4[sb_off];
            sb_df = float(rb_ptr[sb_off]);
          }
          const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
          const float sc0 = sb_df * float(as_type<char>(sm.x));
          const float sc1 = sb_df * float(as_type<char>(sm.y));
          const ulong woff = ((w_tile_base + ulong(g)) * 64ul + ulong(rr)) * 3ul;
          uchar4 cw[8];
          q4_unpack_q6_32(rw_u2[woff], rw_u2[woff + 1ul], rw_u2[woff + 2ul], cw);
          const uint k0 = g << 5u;
          q4_q6_accum_3rows(cw, sc0, sc1, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
        }
      }
      part_f32[sg * kRowBuf + lane] = a0;
      if (n_rows > 1u) part_f32[sg * kRowBuf + 32u + lane] = a1;
      if (n_rows > 2u) part_f32[sg * kRowBuf + 64u + lane] = a2;
    } else {
      const uint k_lane = lane & 7u;
      const uint r_id = lane >> 3u; // 0..3
      const uint sb_begin = (part * n_super) / KParts;
      const uint sb_end = ((part + 1u) * n_super) / KParts;

      for (uint cb = 0u; cb < 8u; ++cb) {
        const uint col_local = cb * 4u + r_id;
        const uint col = origin + col_local;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        if (col < I) {
          if (is_shared) {
            const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
                (is_up ? su_w : sg_w) + ulong(col) * ulong(K >> 2u));
            const device half* s_row = (is_up ? su_s : sg_s) + ulong(col) * ulong(n_groups);
            const device half* b_row = (is_up ? su_b : sg_b) + ulong(col) * ulong(n_groups);
            const uint g_begin = sb_begin << 3u;
            const uint g_end = sb_end << 3u;
            for (uint g = g_begin + k_lane; g < g_end; g += 8u) {
              const float sc = float(s_row[g]);
              const float bi = float(b_row[g]);
              const uint4 p0 = w_u4[g * 2u];
              const uint4 p1 = w_u4[g * 2u + 1u];
              const uint k0 = g << 5u;
              float4 x0[4], x1[4];
              moe_load_bf16_32(xp0 + k0, x0, x1);
              a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(xp1 + k0, x0, x1);
                a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(xp2 + k0, x0, x1);
                a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            }
          } else {
            const ulong row_idx = ulong(t.expert) * I + col;
            const device uint* w_row = (is_up ? ru_w : rg_w) + row_idx * (ulong(n_groups) * 6ul);
            const device uchar2* s_row =
                reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
                row_idx * ulong(n_groups);
            const device half* b_row = (is_up ? ru_b : rg_b) + row_idx * ulong(n_super);
            for (uint sb = sb_begin; sb < sb_end; ++sb) {
              const uint g = (sb << 3u) + k_lane;
              const float df = float(b_row[sb]);
              const uchar2 sc_u = s_row[g];
              const float sc0 = df * float(as_type<char>(sc_u.x));
              const float sc1 = df * float(as_type<char>(sc_u.y));
              const device uint2* w2 =
                  reinterpret_cast<device const uint2*>(w_row + ulong(g) * 6ul);
              uchar4 cw[8];
              q4_unpack_q6_32(w2[0], w2[1], w2[2], cw);
              const uint k0 = g << 5u;
              q4_q6_accum_3rows(cw, sc0, sc1, xp0 + k0, xp1 + k0, xp2 + k0, n_rows, a0, a1, a2);
            }
          }
        }
        a0 = moe_reduce_k_lanes<8>(a0);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + col_local] = a0;
        }
        if (n_rows > 1u) {
          a1 = moe_reduce_k_lanes<8>(a1);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 32u + col_local] = a1;
          }
        }
        if (n_rows > 2u) {
          a2 = moe_reduce_k_lanes<8>(a2);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 64u + col_local] = a2;
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && origin + lane < I) {
      for (uint r = 0u; r < n_rows; ++r) {
        float gv = part_f32[0u * kRowBuf + r * 32u + lane];
        float uv = part_f32[1u * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          gv += part_f32[2u * kRowBuf + r * 32u + lane];
          uv += part_f32[3u * kRowBuf + r * 32u + lane];
        }
        hidden[ulong(t.slot_base + r) * I + origin + lane] = is_shared
            ? q4_shared_swiglu(gv, uv, sigmoid_table)
            : q4_routed_swiglu(gv, uv);
      }
    }
    return;
  }
  }

  // NAX direct-gather pre-scaled path (`n_rows > SimdCutoff`, zero register prefetch).
  if (tid < uint(TileRows)) {
    tg_rx[tid] = (tid < n_rows) ? routes[t.slot_base + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup bfloat* my_sx0 = stage_x + part * uint(TileRows) * 32u;
  threadgroup bfloat* my_sx1 = stage_x + (KParts + part) * uint(TileRows) * 32u;
  threadgroup half* my_sw = stage_w + sg * 1024u;

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at0(
      my_sx0, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at1(
      my_sx1, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at0.template slice<32, TileRows>(0, 0);
  auto a1 = at1.template slice<32, TileRows>(0, 0);
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint n_super = K >> 8u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint max_iters = (n_steps + KParts - 1u) / KParts;
  const uint local_tid = sub_sg * 32u + lane;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < I;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            (is_up ? su_w : sg_w) + ulong(min(col_lane, I - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? (is_up ? su_s : sg_s) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? (is_up ? su_b : sg_b) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;

  const device uint* rw_base = is_up ? ru_w : rg_w;
  const device uchar* rs_base = is_up ? ru_s : rg_s;
  const device half* rb_base = is_up ? ru_b : rg_b;

  const ulong r_row_idx = ulong(t.expert) * I + min(col_lane, I - 1u);
  const device uint2* rw_u2 = (!is_shared && !gu_t64)
      ? reinterpret_cast<device const uint2*>(rw_base + r_row_idx * (ulong(n_steps) * 6ul))
      : nullptr;
  const device uchar2* rs_row = (!is_shared && !gu_t64)
      ? reinterpret_cast<device const uchar2*>(rs_base) + r_row_idx * ulong(n_steps)
      : nullptr;
  const device half* rb_row = (!is_shared && !gu_t64)
      ? rb_base + r_row_idx * ulong(n_super)
      : nullptr;

  const ulong t64_tile = ulong(t.expert) * ulong(I >> 6u) + ulong(origin >> 6u);
  const uint t64_rr = (origin & 32u) + lane;
  const ulong t64_w_base = t64_tile * ulong(n_steps);
  const ulong t64_sb_base = t64_tile * ulong(n_super);

  const uint x_r = local_tid >> 2u;
  const uint x_c = (local_tid & 3u) * 8u;
  const bool x_row_valid = x_r < n_rows;
  const ulong x_row_off = x_row_valid ? (ulong(tg_rx[x_r]) * K + x_c) : 0ul;

  uint4 sb_s = uint4(0u);
  float sb_df = 0.0f;

  for (uint it = 0u; it < max_iters; ++it) {
    const uint step = step_begin + it;
    const bool active = step < step_end;
    const uint buf = it & 1u;
    threadgroup bfloat* cur_sx = buf ? my_sx1 : my_sx0;
    if (it > 0u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
      const uint4 xv = x_row_valid
          ? *reinterpret_cast<device const uint4*>(x + x_row_off + step * 32u)
          : uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(cur_sx + x_r * 32u + x_c) = xv;
      if (col_valid) {
        if (is_shared) {
          q4_store_q8_32_half(
              sw_u4[step * 2u], sw_u4[step * 2u + 1u],
              float(ss_row[step]), float(sb_row[step]), my_sw + lane * 32u);
        } else if (gu_t64) {
          if (step == step_begin || (step & 7u) == 0u) {
            const ulong sb_off = (t64_sb_base + ulong(step >> 3u)) * 64ul + ulong(t64_rr);
            sb_s = reinterpret_cast<device const uint4*>(rs_base)[sb_off];
            sb_df = float(rb_base[sb_off]);
          }
          const uchar2 sc_u = q4_t64_extract_pair(sb_s, step & 7u);
          const float sc0 = sb_df * float(as_type<char>(sc_u.x));
          const float sc1 = sb_df * float(as_type<char>(sc_u.y));
          const device uint2* tw2 = reinterpret_cast<device const uint2*>(rw_base);
          const ulong woff = ((t64_w_base + ulong(step)) * 64ul + ulong(t64_rr)) * 3ul;
          uchar4 cw[8];
          q4_unpack_q6_32(tw2[woff], tw2[woff + 1ul], tw2[woff + 2ul], cw);
          q4_store_q6_32_half(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, my_sw + lane * 32u);
        } else {
          if (step == step_begin || (step & 7u) == 0u) {
            sb_df = float(rb_row[step >> 3u]);
          }
          const uchar2 sc_u = rs_row[step];
          const float sc0 = sb_df * float(as_type<char>(sc_u.x));
          const float sc1 = sb_df * float(as_type<char>(sc_u.y));
          const ulong woff = ulong(step) * 3ul;
          uchar4 cw[8];
          q4_unpack_q6_32(rw_u2[woff], rw_u2[woff + 1ul], rw_u2[woff + 2ul], cw);
          q4_store_q6_32_half(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, my_sw + lane * 32u);
        }
      } else {
        threadgroup half4* dst4 =
            reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          dst4[j] = half4(0.0h);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      if (buf) {
        op.run(a1, b0, acc);
      } else {
        op.run(a0, b0, acc);
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kPartStride = 512u;
  threadgroup float* my_part = part_f32 + sg * kPartStride;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 32u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    if (origin + c < I) {
      float gv = part_f32[0u * kPartStride + idx];
      float uv = part_f32[1u * kPartStride + idx];
      if constexpr (KParts == 2u) {
        gv += part_f32[2u * kPartStride + idx];
        uv += part_f32[3u * kPartStride + idx];
      }
      hidden[ulong(t.slot_base + r) * I + origin + c] = is_shared
          ? q4_shared_swiglu(gv, uv, sigmoid_table)
          : q4_routed_swiglu(gv, uv);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_GU_Q6K(NAME, TILE_ROWS, KPARTS, CUTOFF)           \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(        \
      device const bfloat* x [[buffer(0)]],                                    \
      device const uint* routes [[buffer(1)]],                                 \
      device const bfloat* sigmoid_table [[buffer(2)]],                        \
      device const Q4MoeTile* tiles [[buffer(3)]],                             \
      device const uint* tile_lists [[buffer(4)]],                             \
      device const uint* rg_w [[buffer(5)]],                                   \
      device const uchar* rg_s [[buffer(6)]],                                  \
      device const half* rg_b [[buffer(7)]],                                   \
      device const uint* ru_w [[buffer(8)]],                                   \
      device const uchar* ru_s [[buffer(9)]],                                  \
      device const half* ru_b [[buffer(10)]],                                  \
      device const Q4MoeTileCount* count [[buffer(11)]],                       \
      device bfloat* hidden [[buffer(12)]],                                    \
      constant Q4MoeParams& p [[buffer(13)]],                                  \
      device const uint* sg_w [[buffer(14)]],                                  \
      device const half* sg_s [[buffer(15)]],                                  \
      device const half* sg_b [[buffer(16)]],                                  \
      device const uint* su_w [[buffer(17)]],                                  \
      device const half* su_s [[buffer(18)]],                                  \
      device const half* su_b [[buffer(19)]],                                  \
      uint2 group [[threadgroup_position_in_grid]],                            \
      uint tid [[thread_index_in_threadgroup]],                                \
      uint lane [[thread_index_in_simdgroup]],                                 \
      uint sg [[simdgroup_index_in_threadgroup]]) {                            \
    alignas(16) threadgroup bfloat stage_x[2 * KPARTS * TILE_ROWS * 32];       \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                   \
    threadgroup uint tg_rx[TILE_ROWS];                                         \
    qwen4_moe_nax_gu_q6k_unified_run<TILE_ROWS, KPARTS, CUTOFF>(               \
        x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,         \
        ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,\
        stage_x, stage_w, tg_rx, group, tid, lane, sg);                        \
  }

DEFINE_QWEN4_MOE_NAX_GU_Q6K(qwen4_moe_nax_gu_q6k_m16_unified, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_GU_Q6K(qwen4_moe_nax_gu_q6k_m16_split, 16, 2, 0)
#undef DEFINE_QWEN4_MOE_NAX_GU_Q6K

// ============================================================================
// Unified Direct-Gather NAX Down (`m8k1`, `m8k2`, `m16_unified`)
//   - Direct-gather from `hidden[t.slot_base + r]` (ZERO extra padding rows!)
//   - Handles BOTH routed (Affine Q5_1/Q8_0) AND shared (`expert == E`, Q8_0)
// ============================================================================

template <int DownBits, ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_dn_unified_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    threadgroup bfloat* stage_x,
    threadgroup half* stage_w,
    threadgroup float* stage_sc,
    threadgroup float* stage_bi,
    threadgroup float* stage_xs,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= (((p.flags & 64u) != 0u) ? count->nax_tiles : count->total_tiles)) return;
  const uint D = p.hidden;
  const uint K = p.intermediate;
  const uint origin_tg = group.x * 64u;
  if (origin_tg >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const uint origin = origin_tg + sub_sg * 32u;

  if constexpr (SimdCutoff > 0u) {
  if (n_rows <= SimdCutoff) {
    const uint k_lane = lane & 3u;
    const uint r_id = lane >> 2u; // 0..7
    const uint n_groups = K >> 5u;
    const uint g_begin = (part * n_groups) / KParts;
    const uint g_end = ((part + 1u) * n_groups) / KParts;
    const device bfloat* x0_row = hidden + ulong(t.slot_base) * K;
    const device bfloat* x1_row = hidden + ulong(t.slot_base + min(1u, n_rows - 1u)) * K;
    const device bfloat* x2_row = hidden + ulong(t.slot_base + min(2u, n_rows - 1u)) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    for (uint cb = 0u; cb < 4u; ++cb) {
      const uint col_local = cb * 8u + r_id;
      const uint col = origin + col_local;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < D) {
        if (is_shared) {
          const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
              sd_w + ulong(col) * ulong(K >> 2u));
          const device half* s_row = sd_s + ulong(col) * ulong(n_groups);
          const device half* b_row = sd_b + ulong(col) * ulong(n_groups);
          for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint4 p0 = w_u4[g * 2u];
            const uint4 p1 = w_u4[g * 2u + 1u];
            const uint k0 = g << 5u;
            float4 x0[4], x1[4];
            moe_load_bf16_32(x0_row + k0, x0, x1);
            a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            if (n_rows > 1u) {
              moe_load_bf16_32(x1_row + k0, x0, x1);
              a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
            if (n_rows > 2u) {
              moe_load_bf16_32(x2_row + k0, x0, x1);
              a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
          }
        } else {
          const ulong row_idx = ulong(t.expert) * D + col;
          const device uint* w_row = rd_w + row_idx * (ulong(n_groups) * ulong(DownBits));
          const device half* s_row = rd_s + row_idx * ulong(n_groups);
          const device half* b_row = rd_b + row_idx * ulong(n_groups);
          for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint k0 = g << 5u;
            if constexpr (DownBits == 5) {
              uchar4 cw[8];
              moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
              q4_u8_accum_3rows(cw, sc, bi, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
            } else {
              const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
              const uint4 p0 = w_u4[g * 2u];
              const uint4 p1 = w_u4[g * 2u + 1u];
              float4 x0[4], x1[4];
              moe_load_bf16_32(x0_row + k0, x0, x1);
              a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(x1_row + k0, x0, x1);
                a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(x2_row + k0, x0, x1);
                a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            }
          }
        }
      }
      a0 = moe_reduce_k_lanes<4>(a0);
      if (k_lane == 0u) {
        part_f32[sg * kRowBuf + col_local] = a0;
      }
      if (n_rows > 1u) {
        a1 = moe_reduce_k_lanes<4>(a1);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 32u + col_local] = a1;
        }
      }
      if (n_rows > 2u) {
        a2 = moe_reduce_k_lanes<4>(a2);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 64u + col_local] = a2;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && origin + lane < D) {
      for (uint r = 0u; r < n_rows; ++r) {
        float v = part_f32[sub_sg * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          v += part_f32[(2u + sub_sg) * kRowBuf + r * 32u + lane];
        }
        projected[ulong(t.slot_base + r) * D + origin + lane] = bfloat(v);
      }
    }
    return;
  }
  }

  // NAX direct-gather path (`n_rows > SimdCutoff`).
  threadgroup bfloat* my_sx = stage_x + part * uint(TileRows) * 32u;
  threadgroup half* my_sw = stage_w + sg * 1024u;
  threadgroup float* my_sc = stage_sc + sg * 32u;
  threadgroup float* my_bi = stage_bi + sg * 32u;
  threadgroup float* my_xs = stage_xs + part * uint(TileRows);

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at(
      my_sx, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, TileRows>(0, 0);
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint max_iters = (n_steps + KParts - 1u) / KParts;
  const uint local_tid = sub_sg * 32u + lane;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < D;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            sd_w + ulong(min(col_lane, D - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? sd_s + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? sd_b + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;

  const ulong r_row_idx = ulong(t.expert) * D + min(col_lane, D - 1u);
  const device uint* rw_row = !is_shared
      ? rd_w + r_row_idx * (ulong(n_steps) * ulong(DownBits))
      : nullptr;
  const device half* rs_row = !is_shared
      ? rd_s + r_row_idx * ulong(n_steps)
      : nullptr;
  const device half* rb_row = !is_shared
      ? rd_b + r_row_idx * ulong(n_steps)
      : nullptr;

  for (uint it = 0u; it < max_iters; ++it) {
    const uint step = step_begin + it;
    const bool active = step < step_end;
    if (active) {
      if constexpr (TileRows == 8) {
        if (sub_sg == 0u) {
          const uint r = lane >> 2u;
          const uint c = (lane & 3u) * 8u;
          const uint4 xv = (r < n_rows)
              ? *reinterpret_cast<device const uint4*>(
                    hidden + ulong(t.slot_base + r) * K + step * 32u + c)
              : uint4(0u);
          *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
          const float4 s4 =
              float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
          float s = (s4.x + s4.y) + (s4.z + s4.w);
          s += simd_shuffle_xor(s, 1u);
          s += simd_shuffle_xor(s, 2u);
          if ((lane & 3u) == 0u) {
            my_xs[r] = s;
          }
        }
      } else {
        const uint r = local_tid >> 2u;
        const uint c = (local_tid & 3u) * 8u;
        const uint4 xv = (r < n_rows)
            ? *reinterpret_cast<device const uint4*>(
                  hidden + ulong(t.slot_base + r) * K + step * 32u + c)
            : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
        const float4 s4 =
            float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
        float s = (s4.x + s4.y) + (s4.z + s4.w);
        s += simd_shuffle_xor(s, 1u);
        s += simd_shuffle_xor(s, 2u);
        if ((lane & 3u) == 0u) {
          my_xs[r] = s;
        }
      }

      if (col_valid) {
        if (is_shared) {
          q4_stage_q8_32_raw_half(
              sw_u4[step * 2u], sw_u4[step * 2u + 1u], my_sw + lane * 32u);
          my_sc[lane] = float(ss_row[step]);
          my_bi[lane] = float(sb_row[step]);
        } else {
          if constexpr (DownBits == 5) {
            q4_stage_q5_32_raw_half(rw_row + ulong(step) * 5ul, my_sw + lane * 32u);
          } else {
            const device uint4* rw_u4 = reinterpret_cast<device const uint4*>(rw_row);
            q4_stage_q8_32_raw_half(
                rw_u4[step * 2u], rw_u4[step * 2u + 1u], my_sw + lane * 32u);
          }
          my_sc[lane] = float(rs_row[step]);
          my_bi[lane] = float(rb_row[step]);
        }
      } else {
        threadgroup half4* dst4 =
            reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          dst4[j] = half4(0.0h);
        }
        my_sc[lane] = 0.0f;
        my_bi[lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      op.run(a0, b0, tmp);
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              my_sc[uint(idx[0])],
              my_xs[uint(idx[1])] * my_bi[uint(idx[0])]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kTileElems = uint(TileRows) * 32u;
  threadgroup float* my_part = part_f32 + sg * kTileElems;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 64u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    if (origin_tg + c < D) {
      const uint sub = c >> 5u;
      const uint cc = c & 31u;
      float v = part_f32[sub * kTileElems + r * 32u + cc];
      if constexpr (KParts == 2u) {
        v += part_f32[(2u + sub) * kTileElems + r * 32u + cc];
      }
      projected[ulong(t.slot_base + r) * D + origin_tg + c] = bfloat(v);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(NAME, BITS, TILE_ROWS, KPARTS, CUTOFF)  \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(         \
      device const bfloat* hidden [[buffer(0)]],                                \
      device const Q4MoeTile* tiles [[buffer(1)]],                              \
      device const uint* tile_lists [[buffer(2)]],                              \
      device const Q4MoeTileCount* count [[buffer(3)]],                         \
      device const uint* rd_w [[buffer(4)]],                                    \
      device const half* rd_s [[buffer(5)]],                                    \
      device const half* rd_b [[buffer(6)]],                                    \
      device bfloat* projected [[buffer(7)]],                                   \
      constant Q4MoeParams& p [[buffer(8)]],                                    \
      device const uint* sd_w [[buffer(9)]],                                    \
      device const half* sd_s [[buffer(10)]],                                   \
      device const half* sd_b [[buffer(11)]],                                   \
      uint2 group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    alignas(16) threadgroup bfloat stage_x[KPARTS * TILE_ROWS * 32];            \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                    \
    threadgroup float stage_sc[2 * KPARTS * 32];                                \
    threadgroup float stage_bi[2 * KPARTS * 32];                                \
    threadgroup float stage_xs[KPARTS * TILE_ROWS];                             \
    qwen4_moe_nax_dn_unified_run<BITS, TILE_ROWS, KPARTS, CUTOFF>(              \
        hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,       \
        sd_w, sd_s, sd_b, stage_x, stage_w, stage_sc, stage_bi, stage_xs,       \
        group, tid, lane, sg);                                                  \
  }

DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m8k1, 5, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m8k1, 8, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m8k2, 5, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m8k2, 8, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m16_unified, 5, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m16_unified, 8, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m16_split, 5, 16, 2, 0)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m16_split, 8, 16, 2, 0)

// Pre-scaled NAX Down for K-quants (Q4_K, Q5_K, Q6_K; RowMajor or Tiled64) +
// unified shared Q8_0.
// - Direct device `hidden` read via dynamic-extent tensor (ZERO `stage_x`, ZERO
//   `threadgroup_barrier`s in the K-loop, 8 KiB total TG memory!).
// - Zero register prefetch across `op.run` (high occupancy, zero register spills!).
template <int DownBits, ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_dn_kquant_unified_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const uchar* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    threadgroup half* stage_w,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= (((p.flags & 64u) != 0u) ? count->nax_tiles : count->total_tiles)) return;
  const uint D = p.hidden;
  const uint K = p.intermediate;
  const uint origin_tg = group.x * 64u;
  if (origin_tg >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const bool dn_t64 = (p.flags & 32u) != 0u;
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const uint origin = origin_tg + sub_sg * 32u;

  if constexpr (SimdCutoff > 0u) {
  if (n_rows <= SimdCutoff) {
    const uint n_groups = K >> 5u;
    const uint n_super = K >> 8u;
    const uint g_begin = (part * n_groups) / KParts;
    const uint g_end = ((part + 1u) * n_groups) / KParts;
    const device bfloat* x0_row = hidden + ulong(t.slot_base) * K;
    const device bfloat* x1_row = hidden + ulong(t.slot_base + min(1u, n_rows - 1u)) * K;
    const device bfloat* x2_row = hidden + ulong(t.slot_base + min(2u, n_rows - 1u)) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    if (!is_shared && dn_t64) {
      // Tiled64 coalesced SIMD: 32 lanes = 32 contiguous rows in ONE Tiled64 tile!
      const uint col = origin + lane;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < D) {
        const ulong t_idx = ulong(t.expert) * ulong(D >> 6u) + ulong(group.x);
        const uint rr = sub_sg * 32u + lane;
        const device uint4* s_u4 = reinterpret_cast<device const uint4*>(rd_s);
        const ulong w_tile_base = t_idx * ulong(n_groups);
        const ulong sb_tile_base = t_idx * ulong(n_super);

        uint4 sb_s = uint4(0u);
        half2 sb_dm = half2(0.0h);
        float sb_df = 0.0f;
        for (uint g = g_begin; g < g_end; ++g) {
          if (g == g_begin || (g & 7u) == 0u) {
            const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
            sb_s = s_u4[sb_off];
            if constexpr (DownBits == 6) {
              sb_df = float(rd_b[sb_off]);
            } else {
              sb_dm = reinterpret_cast<device const half2*>(rd_b)[sb_off];
            }
          }
          const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
          const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
          const uint k0 = g << 5u;
          if constexpr (DownBits == 4) {
            const float sc = float(sb_dm.x) * float(sm.x);
            const float bi = -(float(sb_dm.y) * float(sm.y));
            const uint4 gp = reinterpret_cast<device const uint4*>(rd_w)[w_elem];
            q4_q4_accum_3rows(gp, sc, bi, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
          } else if constexpr (DownBits == 5) {
            const float sc = float(sb_dm.x) * float(sm.x);
            const float bi = -(float(sb_dm.y) * float(sm.y));
            uchar4 cw[8];
            moe_decode_q5_32_regs(rd_w + w_elem * 5ul, cw);
            q4_u8_accum_3rows(cw, sc, bi, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
          } else {
            const float sc0 = sb_df * float(as_type<char>(sm.x));
            const float sc1 = sb_df * float(as_type<char>(sm.y));
            const device uint2* w2 = reinterpret_cast<device const uint2*>(rd_w);
            const ulong woff = w_elem * 3ul;
            uchar4 cw[8];
            q4_unpack_q6_32(w2[woff], w2[woff + 1ul], w2[woff + 2ul], cw);
            q4_q6_accum_3rows(
                cw, sc0, sc1, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
          }
        }
      }
      part_f32[sg * kRowBuf + lane] = a0;
      if (n_rows > 1u) part_f32[sg * kRowBuf + 32u + lane] = a1;
      if (n_rows > 2u) part_f32[sg * kRowBuf + 64u + lane] = a2;
    } else {
      const uint k_lane = lane & 3u;
      const uint r_id = lane >> 2u; // 0..7

      for (uint cb = 0u; cb < 4u; ++cb) {
        const uint col_local = cb * 8u + r_id;
        const uint col = origin + col_local;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
        if (col < D) {
          if (is_shared) {
            const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
                sd_w + ulong(col) * ulong(K >> 2u));
            const device half* s_row = sd_s + ulong(col) * ulong(n_groups);
            const device half* b_row = sd_b + ulong(col) * ulong(n_groups);
            for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
              const float sc = float(s_row[g]);
              const float bi = float(b_row[g]);
              const uint4 p0 = w_u4[g * 2u];
              const uint4 p1 = w_u4[g * 2u + 1u];
              const uint k0 = g << 5u;
              float4 x0[4], x1[4];
              moe_load_bf16_32(x0_row + k0, x0, x1);
              a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(x1_row + k0, x0, x1);
                a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(x2_row + k0, x0, x1);
                a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            }
          } else {
            const ulong row_idx = ulong(t.expert) * D + col;
            const device uint* w_row = rd_w + row_idx * (ulong(n_groups) * ulong(DownBits));
            const device uchar2* s_row =
                reinterpret_cast<device const uchar2*>(rd_s) + row_idx * ulong(n_groups);
            for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
              const uint sb = g >> 3u;
              const uint k0 = g << 5u;
              if constexpr (DownBits == 6) {
                const float df = float(rd_b[row_idx * ulong(n_super) + ulong(sb)]);
                const uchar2 sc_u = s_row[g];
                const float sc0 = df * float(as_type<char>(sc_u.x));
                const float sc1 = df * float(as_type<char>(sc_u.y));
                const device uint2* w2 =
                    reinterpret_cast<device const uint2*>(w_row + ulong(g) * 6ul);
                uchar4 cw[8];
                q4_unpack_q6_32(w2[0], w2[1], w2[2], cw);
                q4_q6_accum_3rows(
                    cw, sc0, sc1, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
              } else {
                const half2 dm = reinterpret_cast<device const half2*>(rd_b)[
                    row_idx * ulong(n_super) + ulong(sb)];
                const uchar2 sm = s_row[g];
                const float sc = float(dm.x) * float(sm.x);
                const float bi = -(float(dm.y) * float(sm.y));
                if constexpr (DownBits == 4) {
                  const uint4 gp = *reinterpret_cast<device const uint4*>(w_row + ulong(g) * 4ul);
                  q4_q4_accum_3rows(
                      gp, sc, bi, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
                } else {
                  uchar4 cw[8];
                  moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
                  q4_u8_accum_3rows(
                      cw, sc, bi, x0_row + k0, x1_row + k0, x2_row + k0, n_rows, a0, a1, a2);
                }
              }
            }
          }
        }
        a0 = moe_reduce_k_lanes<4>(a0);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + col_local] = a0;
        }
        if (n_rows > 1u) {
          a1 = moe_reduce_k_lanes<4>(a1);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 32u + col_local] = a1;
          }
        }
        if (n_rows > 2u) {
          a2 = moe_reduce_k_lanes<4>(a2);
          if (k_lane == 0u) {
            part_f32[sg * kRowBuf + 64u + col_local] = a2;
          }
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && origin + lane < D) {
      for (uint r = 0u; r < n_rows; ++r) {
        float v = part_f32[sub_sg * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          v += part_f32[(2u + sub_sg) * kRowBuf + r * 32u + lane];
        }
        projected[ulong(t.slot_base + r) * D + origin + lane] = bfloat(v);
      }
    }
    return;
  }
  }

  // NAX direct device-A pre-scaled path (`n_rows > SimdCutoff`):
  // ZERO `stage_x`, ZERO `threadgroup_barrier`s in the K-loop, ZERO prefetch spills!
  device bfloat* x_tile = const_cast<device bfloat*>(hidden + ulong(t.slot_base) * K);
  threadgroup half* my_sw = stage_w + sg * 1024u;

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> a_proto(
      x_tile, dextents<int, 2>{32, int(n_rows)}, array<int, 2>{1, int(K)});
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint n_super = K >> 8u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < D;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            sd_w + ulong(min(col_lane, D - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? sd_s + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? sd_b + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;

  const ulong r_row_idx = ulong(t.expert) * D + min(col_lane, D - 1u);
  const device uint* rw_row = (!is_shared && !dn_t64)
      ? rd_w + r_row_idx * (ulong(n_steps) * ulong(DownBits))
      : nullptr;
  const device uchar2* rs_row = (!is_shared && !dn_t64)
      ? reinterpret_cast<device const uchar2*>(rd_s) + r_row_idx * ulong(n_steps)
      : nullptr;

  const ulong t64_tile = ulong(t.expert) * ulong(D >> 6u) + ulong(group.x);
  const uint t64_rr = sub_sg * 32u + lane;
  const ulong t64_w_base = t64_tile * ulong(n_steps);
  const ulong t64_sb_base = t64_tile * ulong(n_super);

  uint4 sb_s = uint4(0u);
  half2 sb_dm = half2(0.0h);
  float sb_df = 0.0f;

  for (uint step = step_begin; step < step_end; ++step) {
    if (step > step_begin) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (col_valid) {
      if (is_shared) {
        q4_store_q8_32_half(
            sw_u4[step * 2u], sw_u4[step * 2u + 1u],
            float(ss_row[step]), float(sb_row[step]), my_sw + lane * 32u);
      } else if (dn_t64) {
        if (step == step_begin || (step & 7u) == 0u) {
          const ulong sb_off = (t64_sb_base + ulong(step >> 3u)) * 64ul + ulong(t64_rr);
          sb_s = reinterpret_cast<device const uint4*>(rd_s)[sb_off];
          if constexpr (DownBits == 6) {
            sb_df = float(rd_b[sb_off]);
          } else {
            sb_dm = reinterpret_cast<device const half2*>(rd_b)[sb_off];
          }
        }
        const uchar2 sm = q4_t64_extract_pair(sb_s, step & 7u);
        const ulong w_elem = (t64_w_base + ulong(step)) * 64ul + ulong(t64_rr);
        if constexpr (DownBits == 4) {
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          const uint4 packed = reinterpret_cast<device const uint4*>(rd_w)[w_elem];
          q4_store_q4_32_half(packed, sc, bi, my_sw + lane * 32u);
        } else if constexpr (DownBits == 5) {
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          uchar4 cw[8];
          moe_decode_q5_32_regs(rd_w + w_elem * 5ul, cw);
          q4_store_u8_32_half(cw, sc, bi, my_sw + lane * 32u);
        } else {
          const float sc0 = sb_df * float(as_type<char>(sm.x));
          const float sc1 = sb_df * float(as_type<char>(sm.y));
          const device uint2* tw2 = reinterpret_cast<device const uint2*>(rd_w);
          const ulong woff = w_elem * 3ul;
          uchar4 cw[8];
          q4_unpack_q6_32(tw2[woff], tw2[woff + 1ul], tw2[woff + 2ul], cw);
          q4_store_q6_32_half(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, my_sw + lane * 32u);
        }
      } else {
        if (step == step_begin || (step & 7u) == 0u) {
          const ulong sb = ulong(step >> 3u);
          if constexpr (DownBits == 6) {
            sb_df = float(rd_b[r_row_idx * ulong(n_super) + sb]);
          } else {
            sb_dm = reinterpret_cast<device const half2*>(rd_b)[r_row_idx * ulong(n_super) + sb];
          }
        }
        const uchar2 sm = rs_row[step];
        if constexpr (DownBits == 4) {
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          const uint4 packed =
              *reinterpret_cast<device const uint4*>(rw_row + ulong(step) * 4ul);
          q4_store_q4_32_half(packed, sc, bi, my_sw + lane * 32u);
        } else if constexpr (DownBits == 5) {
          const float sc = float(sb_dm.x) * float(sm.x);
          const float bi = -(float(sb_dm.y) * float(sm.y));
          uchar4 cw[8];
          moe_decode_q5_32_regs(rw_row + ulong(step) * 5ul, cw);
          q4_store_u8_32_half(cw, sc, bi, my_sw + lane * 32u);
        } else {
          const float sc0 = sb_df * float(as_type<char>(sm.x));
          const float sc1 = sb_df * float(as_type<char>(sm.y));
          const device uint2* w2 =
              reinterpret_cast<device const uint2*>(rw_row + ulong(step) * 6ul);
          uchar4 cw[8];
          q4_unpack_q6_32(w2[0], w2[1], w2[2], cw);
          q4_store_q6_32_half(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, my_sw + lane * 32u);
        }
      }
    } else {
      threadgroup half4* dst4 =
          reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) {
        dst4[j] = half4(0.0h);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    tensor<device bfloat, dextents<int, 2>, tensor_inline> av(
        x_tile + step * 32u, dextents<int, 2>{32, int(n_rows)}, array<int, 2>{1, int(K)});
    op.run(av, b0, acc);
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kPartStride = 512u;
  threadgroup float* my_part = part_f32 + sg * kPartStride;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 64u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    if (origin_tg + c < D) {
      const uint sub = c >> 5u;
      const uint cc = c & 31u;
      float v = part_f32[sub * kPartStride + r * 32u + cc];
      if constexpr (KParts == 2u) {
        v += part_f32[(2u + sub) * kPartStride + r * 32u + cc];
      }
      projected[ulong(t.slot_base + r) * D + origin_tg + c] = bfloat(v);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(NAME, BITS, TILE_ROWS, KPARTS, CUTOFF) \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(               \
      device const bfloat* hidden [[buffer(0)]],                                      \
      device const Q4MoeTile* tiles [[buffer(1)]],                                    \
      device const uint* tile_lists [[buffer(2)]],                                    \
      device const Q4MoeTileCount* count [[buffer(3)]],                               \
      device const uint* rd_w [[buffer(4)]],                                          \
      device const uchar* rd_s [[buffer(5)]],                                         \
      device const half* rd_b [[buffer(6)]],                                          \
      device bfloat* projected [[buffer(7)]],                                         \
      constant Q4MoeParams& p [[buffer(8)]],                                          \
      device const uint* sd_w [[buffer(9)]],                                          \
      device const half* sd_s [[buffer(10)]],                                         \
      device const half* sd_b [[buffer(11)]],                                         \
      uint2 group [[threadgroup_position_in_grid]],                                   \
      uint tid [[thread_index_in_threadgroup]],                                       \
      uint lane [[thread_index_in_simdgroup]],                                        \
      uint sg [[simdgroup_index_in_threadgroup]]) {                                   \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                          \
    qwen4_moe_nax_dn_kquant_unified_run<BITS, TILE_ROWS, KPARTS, CUTOFF>(             \
        hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,             \
        sd_w, sd_s, sd_b, stage_w, group, tid, lane, sg);                             \
  }

DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q4k_m16_unified, 4, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q5k_m16_unified, 5, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q6k_m16_unified, 6, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q4k_m16_split, 4, 16, 2, 0)
DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q5k_m16_split, 5, 16, 2, 0)
DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED(qwen4_moe_nax_dn_q6k_m16_split, 6, 16, 2, 0)
#undef DEFINE_QWEN4_MOE_NAX_DN_KQUANT_UNIFIED

// ============================================================================
// Bit-Exact AOT Direct-Gather COL Unified (M = 1..=4 on NAX, M = 1..=32 non-NAX)
//   - Zero MPP/NAX instructions, handles BOTH routed + shared (`expert == E`)
//   - Preserves exact `kquant.h` `load_vector` + `qdot` + 32-lane `simd_sum`
//     arithmetic and ascending K order of `quantized_expert_gate_up`,
//     `q4_shared_gu`, `affine_expert_down_combine`, and `q4_shared_down`,
//     giving 0-ULP bit-exact parity with host MoE and batch-invariance across M!
// ============================================================================

inline float q4_kquant_load_vec_bf16_q4(
    const device bfloat* x,
    thread float (&x_thread)[16]) {
  const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
  const uint4 v0 = x4[0];
  const uint4 v1 = x4[1];
  const bfloat4 q[4] = {
      as_type<bfloat4>(v0.xy),
      as_type<bfloat4>(v0.zw),
      as_type<bfloat4>(v1.xy),
      as_type<bfloat4>(v1.zw),
  };
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    bfloat s = q[c].x + q[c].y;
    s = s + q[c].z;
    s = s + q[c].w;
    sum += float(s);
    x_thread[4 * c] = float(q[c].x);
    x_thread[4 * c + 1] = float(q[c].y) / 16.0f;
    x_thread[4 * c + 2] = float(q[c].z) / 256.0f;
    x_thread[4 * c + 3] = float(q[c].w) / 4096.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_bf16_q5(
    const device bfloat* x,
    thread float (&x_thread)[16]) {
  const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
  const uint4 v[2] = {x4[0], x4[1]};
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const bfloat4 lo = as_type<bfloat4>(v[c].xy);
    const bfloat4 hi = as_type<bfloat4>(v[c].zw);
    bfloat s = lo.x + lo.y;
    s = s + lo.z;
    s = s + lo.w;
    s = s + hi.x;
    s = s + hi.y;
    s = s + hi.z;
    s = s + hi.w;
    sum += float(s);
    const int i = 8 * c;
    x_thread[i] = float(lo.x);
    x_thread[i + 1] = float(lo.y) / 32.0f;
    x_thread[i + 2] = float(lo.z) / 4.0f;
    x_thread[i + 3] = float(lo.w) / 128.0f;
    x_thread[i + 4] = float(hi.x) / 16.0f;
    x_thread[i + 5] = float(hi.y) / 2.0f;
    x_thread[i + 6] = float(hi.z) / 64.0f;
    x_thread[i + 7] = float(hi.w) / 8.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_bf16_q6(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  const uint4 v0 = *reinterpret_cast<const device uint4*>(x);
  const bfloat4 q[2] = {as_type<bfloat4>(v0.xy), as_type<bfloat4>(v0.zw)};
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    bfloat s = q[c].x + q[c].y;
    s = s + q[c].z;
    s = s + q[c].w;
    sum += float(s);
    x_thread[4 * c] = float(q[c].x);
    x_thread[4 * c + 1] = float(q[c].y) / 64.0f;
    x_thread[4 * c + 2] = float(q[c].z) / 16.0f;
    x_thread[4 * c + 3] = float(q[c].w) / 4.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_f32_q4(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  const uint4 v0 = *reinterpret_cast<const device uint4*>(x);
  const float4 q[2] = {
      float4(as_type<bfloat4>(v0.xy)),
      float4(as_type<bfloat4>(v0.zw)),
  };
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    sum += ((q[c].x + q[c].y) + q[c].z) + q[c].w;
    x_thread[4 * c] = q[c].x;
    x_thread[4 * c + 1] = q[c].y / 16.0f;
    x_thread[4 * c + 2] = q[c].z / 256.0f;
    x_thread[4 * c + 3] = q[c].w / 4096.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_f32_q5(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  const uint4 v0 = *reinterpret_cast<const device uint4*>(x);
  const float4 lo = float4(as_type<bfloat4>(v0.xy));
  const float4 hi = float4(as_type<bfloat4>(v0.zw));
  const float sum = ((((((lo.x + lo.y) + lo.z) + lo.w) + hi.x) + hi.y) + hi.z) + hi.w;
  x_thread[0] = lo.x;
  x_thread[1] = lo.y / 32.0f;
  x_thread[2] = lo.z / 4.0f;
  x_thread[3] = lo.w / 128.0f;
  x_thread[4] = hi.x / 16.0f;
  x_thread[5] = hi.y / 2.0f;
  x_thread[6] = hi.z / 64.0f;
  x_thread[7] = hi.w / 8.0f;
  return sum;
}

inline float q4_kquant_load_vec_f32_q6(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  const uint4 v0 = *reinterpret_cast<const device uint4*>(x);
  const float4 q[2] = {
      float4(as_type<bfloat4>(v0.xy)),
      float4(as_type<bfloat4>(v0.zw)),
  };
  float sum = 0.0f;
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    sum += ((q[c].x + q[c].y) + q[c].z) + q[c].w;
    x_thread[4 * c] = q[c].x;
    x_thread[4 * c + 1] = q[c].y / 64.0f;
    x_thread[4 * c + 2] = q[c].z / 16.0f;
    x_thread[4 * c + 3] = q[c].w / 4.0f;
  }
  return sum;
}

template <int VP>
inline float q4_kquant_load_vec_q8(
    const device bfloat* x,
    thread float (&x_thread)[VP]) {
  float sum = 0.0f;
  if constexpr (VP == 8) {
    const uint4 v = *reinterpret_cast<const device uint4*>(x);
    const float4 lo = float4(as_type<bfloat4>(v.xy));
    const float4 hi = float4(as_type<bfloat4>(v.zw));
    x_thread[0] = lo.x; sum += lo.x;
    x_thread[1] = lo.y; sum += lo.y;
    x_thread[2] = lo.z; sum += lo.z;
    x_thread[3] = lo.w; sum += lo.w;
    x_thread[4] = hi.x; sum += hi.x;
    x_thread[5] = hi.y; sum += hi.y;
    x_thread[6] = hi.z; sum += hi.z;
    x_thread[7] = hi.w; sum += hi.w;
  } else if constexpr (VP == 4) {
    const uint2 v = *reinterpret_cast<const device uint2*>(x);
    const float4 lo = float4(as_type<bfloat4>(v));
    x_thread[0] = lo.x; sum += lo.x;
    x_thread[1] = lo.y; sum += lo.y;
    x_thread[2] = lo.z; sum += lo.z;
    x_thread[3] = lo.w; sum += lo.w;
  } else {
#pragma unroll
    for (int i = 0; i < VP; ++i) {
      const float v = float(x[i]);
      sum += v;
      x_thread[i] = v;
    }
  }
  return sum;
}

template <int VP>
inline float q4_kquant_qdot_q4(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  if constexpr (VP == 16) {
    const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
    const ushort ws[4] = {
        ushort(w2.x & 0xFFFFu), ushort(w2.x >> 16u),
        ushort(w2.y & 0xFFFFu), ushort(w2.y >> 16u),
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      accum +=
          (x_thread[4 * i] * float(ws[i] & 0x000fu) +
           x_thread[4 * i + 1] * float(ws[i] & 0x00f0u) +
           x_thread[4 * i + 2] * float(ws[i] & 0x0f00u) +
           x_thread[4 * i + 3] * float(ws[i] & 0xf000u));
    }
  } else if constexpr (VP == 8) {
    const uint w0 = *reinterpret_cast<const device uint*>(w);
    const ushort ws[2] = {ushort(w0 & 0xFFFFu), ushort(w0 >> 16u)};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      accum +=
          (x_thread[4 * i] * float(ws[i] & 0x000fu) +
           x_thread[4 * i + 1] * float(ws[i] & 0x00f0u) +
           x_thread[4 * i + 2] * float(ws[i] & 0x0f00u) +
           x_thread[4 * i + 3] * float(ws[i] & 0xf000u));
    }
  } else {
    const device uint16_t* ws = reinterpret_cast<const device uint16_t*>(w);
#pragma unroll
    for (int i = 0; i < (VP / 4); ++i) {
      accum +=
          (x_thread[4 * i] * float(ws[i] & 0x000fu) +
           x_thread[4 * i + 1] * float(ws[i] & 0x00f0u) +
           x_thread[4 * i + 2] * float(ws[i] & 0x0f00u) +
           x_thread[4 * i + 3] * float(ws[i] & 0xf000u));
    }
  }
  return scale * accum + sum * bias;
}

template <int VP>
inline float q4_kquant_qdot_q5(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
#pragma unroll
  for (int i = 0; i < (VP / 8); ++i) {
    const thread float* xt = x_thread + 8 * i;
    const device uint8_t* wb = w + 5 * i;
    accum += float(wb[0] & 0x1fu) * xt[0];
    accum += float(wb[0] & 0xe0u) * xt[1];
    accum += float(wb[1] & 0x03u) * (xt[1] * 256.0f);
    accum += float(wb[1] & 0x7cu) * xt[2];
    accum += float(wb[1] & 0x80u) * xt[3];
    accum += float(wb[2] & 0x0fu) * (xt[3] * 256.0f);
    accum += float(wb[2] & 0xf0u) * xt[4];
    accum += float(wb[3] & 0x01u) * (xt[4] * 256.0f);
    accum += float(wb[3] & 0x3eu) * xt[5];
    accum += float(wb[3] & 0xc0u) * xt[6];
    accum += float(wb[4] & 0x07u) * (xt[6] * 256.0f);
    accum += float(wb[4] & 0xf8u) * xt[7];
  }
  return scale * accum + sum * bias;
}

template <int VP>
inline float q4_kquant_qdot_q6(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
#pragma unroll
  for (int i = 0; i < (VP / 4); ++i) {
    const thread float* xt = x_thread + 4 * i;
    const device uint8_t* wb = w + 3 * i;
    accum += float(wb[0] & 0x3fu) * xt[0];
    accum += float(wb[0] & 0xc0u) * xt[1];
    accum += float(wb[1] & 0x0fu) * (xt[1] * 256.0f);
    accum += float(wb[1] & 0xf0u) * xt[2];
    accum += float(wb[2] & 0x03u) * (xt[2] * 256.0f);
    accum += float(wb[2] & 0xfcu) * xt[3];
  }
  return scale * accum + sum * bias;
}

template <int VP>
inline float q4_kquant_qdot_q8(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  if constexpr (VP == 8) {
    const uint2 w2 = *reinterpret_cast<const device uint2*>(w);
    const uchar4 lo = as_type<uchar4>(w2.x);
    const uchar4 hi = as_type<uchar4>(w2.y);
    accum += x_thread[0] * float(lo.x);
    accum += x_thread[1] * float(lo.y);
    accum += x_thread[2] * float(lo.z);
    accum += x_thread[3] * float(lo.w);
    accum += x_thread[4] * float(hi.x);
    accum += x_thread[5] * float(hi.y);
    accum += x_thread[6] * float(hi.z);
    accum += x_thread[7] * float(hi.w);
  } else if constexpr (VP == 4) {
    const uchar4 lo = as_type<uchar4>(*reinterpret_cast<const device uint*>(w));
    accum += x_thread[0] * float(lo.x);
    accum += x_thread[1] * float(lo.y);
    accum += x_thread[2] * float(lo.z);
    accum += x_thread[3] * float(lo.w);
  } else {
#pragma unroll
    for (int i = 0; i < VP; ++i) {
      accum += x_thread[i] * float(w[i]);
    }
  }
  return scale * accum + sum * bias;
}

// Vectorized fast-path Gate/Up + SwiGLU for Q4_K / Q5_K / Q6_K + Shared Q8_0.
// Uses aligned uint4/uint/uint2 group-32 loads, float4 dot() ALU, overlapped
// gate+up loads, zero barriers, and zero threadgroup memory.
// - `gu_k16` (p.flags & 8, M=1, K>=512): 16 k-lanes x 2 rows/SG = 8 rows/TG
//   (576 TGs for 35B I=512, top_k=8 -> saturates 40-core M5 Max!).
// - general (!gu_k16): 8 k-lanes x 4 rows/SG = 16 rows/TG, outer-K loop sharing
//   weight loads across up to 4 rows per chunk.
template <int GateBits>
inline void qwen4_moe_col_gu_fast_vec_run(
    device const bfloat* x,
    device const uint* routes,
    device const bfloat* sigmoid_table,
    uint expert,
    uint n_rows,
    uint slot_base,
    bool is_shared,
    bool direct_m1,
    bool gu_k16,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    uint2 group,
    uint lane,
    uint sg) {
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  if (direct_m1 && gu_k16) {
    const uint k_lane = lane & 15u;
    const uint r_id = lane >> 4u; // 0..1
    const uint col = group.x * 8u + sg * 2u + r_id;
    if (col >= I) return;

    float ag = 0.0f, au = 0.0f;
    if (is_shared) {
      const device uint4* gw_u4 =
          reinterpret_cast<device const uint4*>(sg_w + ulong(col) * ulong(K >> 2u));
      const device uint4* uw_u4 =
          reinterpret_cast<device const uint4*>(su_w + ulong(col) * ulong(K >> 2u));
      const device half* gs_row = sg_s + ulong(col) * ulong(n_groups);
      const device half* gb_row = sg_b + ulong(col) * ulong(n_groups);
      const device half* us_row = su_s + ulong(col) * ulong(n_groups);
      const device half* ub_row = su_b + ulong(col) * ulong(n_groups);
      for (uint g = k_lane; g < n_groups; g += 16u) {
        const uint4 gp0 = gw_u4[g * 2u];
        const uint4 gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u];
        const uint4 up1 = uw_u4[g * 2u + 1u];
        const float gs = float(gs_row[g]);
        const float gb = float(gb_row[g]);
        const float us = float(us_row[g]);
        const float ub = float(ub_row[g]);
        float4 x0[4], x1[4];
        moe_load_bf16_32(x + (g << 5u), x0, x1);
        const float xsum = q4_sum_bf16_32(x0, x1);
        ag += fma(gs, q4_dot_q8_32_u4(gp0, gp1, x0, x1), gb * xsum);
        au += fma(us, q4_dot_q8_32_u4(up0, up1, x0, x1), ub * xsum);
      }
    } else {
      const ulong row_idx = ulong(expert) * I + col;
      const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
      const device uint* gw_row = rg_w + row_idx * row_w_words;
      const device uint* uw_row = ru_w + row_idx * row_w_words;
      const device uchar2* gs_row =
          reinterpret_cast<device const uchar2*>(rg_s) + row_idx * ulong(n_groups);
      const device uchar2* us_row =
          reinterpret_cast<device const uchar2*>(ru_s) + row_idx * ulong(n_groups);
      if constexpr (GateBits == 4) {
        const device uint4* gw_u4 = reinterpret_cast<device const uint4*>(gw_row);
        const device uint4* uw_u4 = reinterpret_cast<device const uint4*>(uw_row);
        const device half2* gb_row =
            reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);
        const device half2* ub_row =
            reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 16u) {
          const uint sb = g >> 3u;
          const uint4 gp = gw_u4[g];
          const uint4 up = uw_u4[g];
          const half2 gdm = gb_row[sb];
          const half2 udm = ub_row[sb];
          const uchar2 gsm = gs_row[g];
          const uchar2 usm = us_row[g];
          const float gs = float(gdm.x) * float(gsm.x);
          const float gb = -(float(gdm.y) * float(gsm.y));
          const float us = float(udm.x) * float(usm.x);
          const float ub = -(float(udm.y) * float(usm.y));
          float4 xe[4], xo[4];
          const float xsum = q4_load_bf16_32_eo(x + (g << 5u), xe, xo);
          ag += fma(gs, q4_dot_q4_32_eo(gp, xe, xo), gb * xsum);
          au += fma(us, q4_dot_q4_32_eo(up, xe, xo), ub * xsum);
        }
      } else if constexpr (GateBits == 5) {
        const device half2* gb_row =
            reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);
        const device half2* ub_row =
            reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 16u) {
          const uint sb = g >> 3u;
          const device uint* gp = gw_row + ulong(g) * 5ul;
          const device uint* up = uw_row + ulong(g) * 5ul;
          const uint g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3], g4 = gp[4];
          const uint u0 = up[0], u1 = up[1], u2 = up[2], u3 = up[3], u4 = up[4];
          const half2 gdm = gb_row[sb];
          const half2 udm = ub_row[sb];
          const uchar2 gsm = gs_row[g];
          const uchar2 usm = us_row[g];
          const float gs = float(gdm.x) * float(gsm.x);
          const float gb = -(float(gdm.y) * float(gsm.y));
          const float us = float(udm.x) * float(usm.x);
          const float ub = -(float(udm.y) * float(usm.y));
          float4 x0[4], x1[4];
          moe_load_bf16_32(x + (g << 5u), x0, x1);
          const float xsum = q4_sum_bf16_32(x0, x1);
          uchar4 cw[8];
          q4_decode_q5_32_from_words(g0, g1, g2, g3, g4, cw);
          ag += fma(gs, q4_dot_u8_32_regs(cw, x0, x1), gb * xsum);
          q4_decode_q5_32_from_words(u0, u1, u2, u3, u4, cw);
          au += fma(us, q4_dot_u8_32_regs(cw, x0, x1), ub * xsum);
        }
      } else {
        const device uint2* gw_u2 = reinterpret_cast<device const uint2*>(gw_row);
        const device uint2* uw_u2 = reinterpret_cast<device const uint2*>(uw_row);
        const device half* gb_row = rg_b + row_idx * ulong(n_super);
        const device half* ub_row = ru_b + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 16u) {
          const uint sb = g >> 3u;
          const ulong woff = ulong(g) * 3ul;
          const uint2 gp0 = gw_u2[woff], gp1 = gw_u2[woff + 1ul], gp2 = gw_u2[woff + 2ul];
          const uint2 up0 = uw_u2[woff], up1 = uw_u2[woff + 1ul], up2 = uw_u2[woff + 2ul];
          const float gdf = float(gb_row[sb]);
          const float udf = float(ub_row[sb]);
          const uchar2 gsc_u = gs_row[g];
          const uchar2 usc_u = us_row[g];
          const float gsc0 = gdf * float(as_type<char>(gsc_u.x));
          const float gsc1 = gdf * float(as_type<char>(gsc_u.y));
          const float usc0 = udf * float(as_type<char>(usc_u.x));
          const float usc1 = udf * float(as_type<char>(usc_u.y));
          float4 x0[4], x1[4];
          moe_load_bf16_32(x + (g << 5u), x0, x1);
          uchar4 cw[8];
          q4_unpack_q6_32(gp0, gp1, gp2, cw);
          ag += fma(gsc0, q4_dot_q6_16_signed(cw, x0), gsc1 * q4_dot_q6_16_signed(cw + 4, x1));
          q4_unpack_q6_32(up0, up1, up2, cw);
          au += fma(usc0, q4_dot_q6_16_signed(cw, x0), usc1 * q4_dot_q6_16_signed(cw + 4, x1));
        }
      }
    }
    ag = moe_reduce_k_lanes<16>(ag);
    au = moe_reduce_k_lanes<16>(au);
    if (k_lane == 0u) {
      hidden[ulong(slot_base) * I + col] = is_shared
          ? q4_shared_swiglu(ag, au, sigmoid_table)
          : q4_routed_swiglu(ag, au);
    }
    return;
  }

  // General fast-vec path (M >= 2 or K == 256): k_lanes = 8, 4 rows/SG = 16 rows/TG,
  // streaming expert weights ONCE per 4-row chunk.
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 16u + sg * 4u + r_id;
  if (col >= I) return;

  for (uint rb = 0u; rb < n_rows; rb += 4u) {
    const uint nr = min(4u, n_rows - rb);
    const device bfloat* xps[4];
#pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint r_idx = (i < nr) ? (rb + i) : rb;
      const uint tok = direct_m1 ? 0u : routes[slot_base + r_idx];
      xps[i] = x + ulong(tok) * K;
    }
    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    if (is_shared) {
      const device uint4* gw_u4 =
          reinterpret_cast<device const uint4*>(sg_w + ulong(col) * ulong(K >> 2u));
      const device uint4* uw_u4 =
          reinterpret_cast<device const uint4*>(su_w + ulong(col) * ulong(K >> 2u));
      const device half* gs_row = sg_s + ulong(col) * ulong(n_groups);
      const device half* gb_row = sg_b + ulong(col) * ulong(n_groups);
      const device half* us_row = su_s + ulong(col) * ulong(n_groups);
      const device half* ub_row = su_b + ulong(col) * ulong(n_groups);
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 gp0 = gw_u4[g * 2u], gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u], up1 = uw_u4[g * 2u + 1u];
        const float gs = float(gs_row[g]), gb = float(gb_row[g]);
        const float us = float(us_row[g]), ub = float(ub_row[g]);
        const uint k0 = g << 5u;
        for (uint i = 0u; i < nr; ++i) {
          float4 x0[4], x1[4];
          moe_load_bf16_32(xps[i] + k0, x0, x1);
          const float xsum = q4_sum_bf16_32(x0, x1);
          ag[i] += fma(gs, q4_dot_q8_32_u4(gp0, gp1, x0, x1), gb * xsum);
          au[i] += fma(us, q4_dot_q8_32_u4(up0, up1, x0, x1), ub * xsum);
        }
      }
    } else {
      const ulong row_idx = ulong(expert) * I + col;
      const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
      const device uint* gw_row = rg_w + row_idx * row_w_words;
      const device uint* uw_row = ru_w + row_idx * row_w_words;
      const device uchar2* gs_row =
          reinterpret_cast<device const uchar2*>(rg_s) + row_idx * ulong(n_groups);
      const device uchar2* us_row =
          reinterpret_cast<device const uchar2*>(ru_s) + row_idx * ulong(n_groups);
      if constexpr (GateBits == 4) {
        const device uint4* gw_u4 = reinterpret_cast<device const uint4*>(gw_row);
        const device uint4* uw_u4 = reinterpret_cast<device const uint4*>(uw_row);
        const device half2* gb_row =
            reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);
        const device half2* ub_row =
            reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const uint sb = g >> 3u;
          const uint4 gp = gw_u4[g], up = uw_u4[g];
          const half2 gdm = gb_row[sb], udm = ub_row[sb];
          const uchar2 gsm = gs_row[g], usm = us_row[g];
          const float gs = float(gdm.x) * float(gsm.x), gb = -(float(gdm.y) * float(gsm.y));
          const float us = float(udm.x) * float(usm.x), ub = -(float(udm.y) * float(usm.y));
          const uint k0 = g << 5u;
          for (uint i = 0u; i < nr; ++i) {
            float4 xe[4], xo[4];
            const float xsum = q4_load_bf16_32_eo(xps[i] + k0, xe, xo);
            ag[i] += fma(gs, q4_dot_q4_32_eo(gp, xe, xo), gb * xsum);
            au[i] += fma(us, q4_dot_q4_32_eo(up, xe, xo), ub * xsum);
          }
        }
      } else if constexpr (GateBits == 5) {
        const device half2* gb_row =
            reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);
        const device half2* ub_row =
            reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const uint sb = g >> 3u;
          uchar4 gw[8], uw[8];
          moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
          moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
          const half2 gdm = gb_row[sb], udm = ub_row[sb];
          const uchar2 gsm = gs_row[g], usm = us_row[g];
          const float gs = float(gdm.x) * float(gsm.x), gb = -(float(gdm.y) * float(gsm.y));
          const float us = float(udm.x) * float(usm.x), ub = -(float(udm.y) * float(usm.y));
          const uint k0 = g << 5u;
          q4_u8_accum_dual_4rows(
              gw, uw, gs, gb, us, ub,
              xps[0] + k0, xps[1] + k0, xps[2] + k0, xps[3] + k0, nr, ag, au);
        }
      } else {
        const device uint2* gw_u2 = reinterpret_cast<device const uint2*>(gw_row);
        const device uint2* uw_u2 = reinterpret_cast<device const uint2*>(uw_row);
        const device half* gb_row = rg_b + row_idx * ulong(n_super);
        const device half* ub_row = ru_b + row_idx * ulong(n_super);
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const uint sb = g >> 3u;
          const ulong woff = ulong(g) * 3ul;
          uchar4 gw[8], uw[8];
          q4_unpack_q6_32(gw_u2[woff], gw_u2[woff + 1ul], gw_u2[woff + 2ul], gw);
          q4_unpack_q6_32(uw_u2[woff], uw_u2[woff + 1ul], uw_u2[woff + 2ul], uw);
          const float gdf = float(gb_row[sb]), udf = float(ub_row[sb]);
          const uchar2 gsc_u = gs_row[g], usc_u = us_row[g];
          const float gsc0 = gdf * float(as_type<char>(gsc_u.x));
          const float gsc1 = gdf * float(as_type<char>(gsc_u.y));
          const float usc0 = udf * float(as_type<char>(usc_u.x));
          const float usc1 = udf * float(as_type<char>(usc_u.y));
          const uint k0 = g << 5u;
          q4_q6_accum_dual_4rows(
              gw, uw, gsc0, gsc1, usc0, usc1,
              xps[0] + k0, xps[1] + k0, xps[2] + k0, xps[3] + k0, nr, ag, au);
        }
      }
    }

    for (uint i = 0u; i < nr; ++i) {
      const float gv = moe_reduce_k_lanes<8>(ag[i]);
      const float uv = moe_reduce_k_lanes<8>(au[i]);
      if (k_lane == 0u) {
        hidden[ulong(slot_base + rb + i) * I + col] = is_shared
            ? q4_shared_swiglu(gv, uv, sigmoid_table)
            : q4_routed_swiglu(gv, uv);
      }
    }
  }
}

// Shared Q8_0 Gate/Up + SwiGLU matching Tiled64's 32 cols/TG grid (8 cols/SG = 2 cols/thread,
// 8 k-lanes per col, reusing x across 2 gate+up pairs = 4 dots per x load!).
inline void qwen4_moe_col_gu_shared32_run(
    device const bfloat* x,
    device const uint* routes,
    device const bfloat* sigmoid_table,
    uint n_rows,
    uint slot_base,
    bool direct_m1,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    uint2 group,
    uint lane,
    uint sg) {
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3 -> 2 cols/thread = 8 cols/SG = 32 cols/TG
  const uint col0 = group.x * 32u + sg * 8u + r_id * 2u;
  if (col0 >= I) return;
  const uint col1 = col0 + 1u;
  const uint n_groups = K >> 5u;
  const ulong row_u4 = ulong(K >> 4u);

  const device uint4* gw0 = reinterpret_cast<device const uint4*>(sg_w) + ulong(col0) * row_u4;
  const device uint4* gw1 = reinterpret_cast<device const uint4*>(sg_w) + ulong(col1) * row_u4;
  const device uint4* uw0 = reinterpret_cast<device const uint4*>(su_w) + ulong(col0) * row_u4;
  const device uint4* uw1 = reinterpret_cast<device const uint4*>(su_w) + ulong(col1) * row_u4;
  const device half* gs0 = sg_s + ulong(col0) * ulong(n_groups);
  const device half* gb0 = sg_b + ulong(col0) * ulong(n_groups);
  const device half* gs1 = sg_s + ulong(col1) * ulong(n_groups);
  const device half* gb1 = sg_b + ulong(col1) * ulong(n_groups);
  const device half* us0 = su_s + ulong(col0) * ulong(n_groups);
  const device half* ub0 = su_b + ulong(col0) * ulong(n_groups);
  const device half* us1 = su_s + ulong(col1) * ulong(n_groups);
  const device half* ub1 = su_b + ulong(col1) * ulong(n_groups);

  if (direct_m1) {
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 8u) {
      float4 x0[4], x1[4];
      moe_load_bf16_32(x + (g << 5u), x0, x1);
      const float xsum = q4_sum_bf16_32(x0, x1);
      ag0 += fma(float(gs0[g]), q4_dot_q8_32_u4(gw0[g * 2u], gw0[g * 2u + 1u], x0, x1), float(gb0[g]) * xsum);
      au0 += fma(float(us0[g]), q4_dot_q8_32_u4(uw0[g * 2u], uw0[g * 2u + 1u], x0, x1), float(ub0[g]) * xsum);
      ag1 += fma(float(gs1[g]), q4_dot_q8_32_u4(gw1[g * 2u], gw1[g * 2u + 1u], x0, x1), float(gb1[g]) * xsum);
      au1 += fma(float(us1[g]), q4_dot_q8_32_u4(uw1[g * 2u], uw1[g * 2u + 1u], x0, x1), float(ub1[g]) * xsum);
    }
    ag0 = moe_reduce_k_lanes<8>(ag0);
    au0 = moe_reduce_k_lanes<8>(au0);
    ag1 = moe_reduce_k_lanes<8>(ag1);
    au1 = moe_reduce_k_lanes<8>(au1);
    if (k_lane == 0u) {
      *reinterpret_cast<device bfloat2*>(hidden + ulong(slot_base) * I + col0) = bfloat2(
          q4_shared_swiglu(ag0, au0, sigmoid_table),
          q4_shared_swiglu(ag1, au1, sigmoid_table));
    }
    return;
  }

  for (uint rb = 0u; rb < n_rows; rb += 2u) {
    const uint nr = min(2u, n_rows - rb);
    const device bfloat* xp0 = x + ulong(routes[slot_base + rb]) * K;
    const device bfloat* xp1 = x + ulong(routes[slot_base + rb + (nr > 1u ? 1u : 0u)]) * K;
    float g0_0 = 0.0f, u0_0 = 0.0f, g1_0 = 0.0f, u1_0 = 0.0f;
    float g0_1 = 0.0f, u0_1 = 0.0f, g1_1 = 0.0f, u1_1 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 8u) {
      const uint4 g0a = gw0[g * 2u], g0b = gw0[g * 2u + 1u];
      const uint4 u0a = uw0[g * 2u], u0b = uw0[g * 2u + 1u];
      const uint4 g1a = gw1[g * 2u], g1b = gw1[g * 2u + 1u];
      const uint4 u1a = uw1[g * 2u], u1b = uw1[g * 2u + 1u];
      const float s_g0 = float(gs0[g]), b_g0 = float(gb0[g]);
      const float s_u0 = float(us0[g]), b_u0 = float(ub0[g]);
      const float s_g1 = float(gs1[g]), b_g1 = float(gb1[g]);
      const float s_u1 = float(us1[g]), b_u1 = float(ub1[g]);
      const uint k0 = g << 5u;
      float4 x0[4], x1[4];
      moe_load_bf16_32(xp0 + k0, x0, x1);
      float xsum = q4_sum_bf16_32(x0, x1);
      g0_0 += fma(s_g0, q4_dot_q8_32_u4(g0a, g0b, x0, x1), b_g0 * xsum);
      u0_0 += fma(s_u0, q4_dot_q8_32_u4(u0a, u0b, x0, x1), b_u0 * xsum);
      g1_0 += fma(s_g1, q4_dot_q8_32_u4(g1a, g1b, x0, x1), b_g1 * xsum);
      u1_0 += fma(s_u1, q4_dot_q8_32_u4(u1a, u1b, x0, x1), b_u1 * xsum);
      if (nr > 1u) {
        moe_load_bf16_32(xp1 + k0, x0, x1);
        xsum = q4_sum_bf16_32(x0, x1);
        g0_1 += fma(s_g0, q4_dot_q8_32_u4(g0a, g0b, x0, x1), b_g0 * xsum);
        u0_1 += fma(s_u0, q4_dot_q8_32_u4(u0a, u0b, x0, x1), b_u0 * xsum);
        g1_1 += fma(s_g1, q4_dot_q8_32_u4(g1a, g1b, x0, x1), b_g1 * xsum);
        u1_1 += fma(s_u1, q4_dot_q8_32_u4(u1a, u1b, x0, x1), b_u1 * xsum);
      }
    }
    {
      const float g0v = moe_reduce_k_lanes<8>(g0_0);
      const float u0v = moe_reduce_k_lanes<8>(u0_0);
      const float g1v = moe_reduce_k_lanes<8>(g1_0);
      const float u1v = moe_reduce_k_lanes<8>(u1_0);
      if (k_lane == 0u) {
        *reinterpret_cast<device bfloat2*>(hidden + ulong(slot_base + rb) * I + col0) = bfloat2(
            q4_shared_swiglu(g0v, u0v, sigmoid_table),
            q4_shared_swiglu(g1v, u1v, sigmoid_table));
      }
    }
    if (nr > 1u) {
      const float g0v = moe_reduce_k_lanes<8>(g0_1);
      const float u0v = moe_reduce_k_lanes<8>(u0_1);
      const float g1v = moe_reduce_k_lanes<8>(g1_1);
      const float u1v = moe_reduce_k_lanes<8>(u1_1);
      if (k_lane == 0u) {
        *reinterpret_cast<device bfloat2*>(hidden + ulong(slot_base + rb + 1u) * I + col0) = bfloat2(
            q4_shared_swiglu(g0v, u0v, sigmoid_table),
            q4_shared_swiglu(g1v, u1v, sigmoid_table));
      }
    }
  }
}

// Coalesced Tiled64 COL Gate/Up + SwiGLU for Q4_K / Q5_K / Q6_K (cand4: 32 cols/TG, 4 SGs split-K).
// All 32 lanes in every SG map to 32 contiguous rows within ONE Tiled64 tile
// (`rr = (origin & 32) + lane`): 4 exact 128B cache lines for weights & scales, 1 exact
// 128B cache line for biases, Gate+Up overlapped in parallel per K-step (476 GB/s on M5 Max!).
template <int GateBits>
inline void qwen4_moe_col_gu_t64_run(
    device const bfloat* x,
    device const uint* routes,
    uint expert,
    uint n_rows,
    uint slot_base,
    bool direct_m1,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    threadgroup float (*parts)[4][32],
    uint2 group,
    uint lane,
    uint sg) {
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const uint col = origin + lane;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  const ulong tile = ulong(expert) * ulong(I >> 6u) + ulong(origin >> 6u);
  const uint rr = (origin & 32u) + lane;
  const ulong w_tile_base = tile * ulong(n_groups);
  const ulong sb_tile_base = tile * ulong(n_super);

  // Q6_K light tiles (`n_rows == 1` during concurrent `nax_gu || col_gu`) use
  // the lower-register-pressure split Gate/Up multi-row loop below to avoid
  // concurrent DRAM/register contention with `nax_gu`; `direct_m1` and
  // Q4_K/Q5_K `n_rows == 1` stay on the fused 4-SG path.
  if (direct_m1 || (n_rows == 1u && GateBits != 6)) {
    const device bfloat* xp = direct_m1 ? x : (x + ulong(routes[slot_base]) * K);
    const uint g_begin = (sg * n_groups) / 4u;
    const uint g_end = ((sg + 1u) * n_groups) / 4u;
    const device uint4* gs_u4 = reinterpret_cast<device const uint4*>(rg_s);
    const device uint4* us_u4 = reinterpret_cast<device const uint4*>(ru_s);
    float ag = 0.0f, au = 0.0f;
    uint4 g_s = uint4(0u), u_s = uint4(0u);
    half2 g_dm = half2(0.0h), u_dm = half2(0.0h);
    float g_df = 0.0f, u_df = 0.0f;
    for (uint g = g_begin; g < g_end; ++g) {
      if (g == g_begin || (g & 7u) == 0u) {
        const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
        g_s = gs_u4[sb_off];
        u_s = us_u4[sb_off];
        if constexpr (GateBits == 6) {
          g_df = float(rg_b[sb_off]);
          u_df = float(ru_b[sb_off]);
        } else {
          g_dm = reinterpret_cast<device const half2*>(rg_b)[sb_off];
          u_dm = reinterpret_cast<device const half2*>(ru_b)[sb_off];
        }
      }
      const uchar2 gsm = q4_t64_extract_pair(g_s, g & 7u);
      const uchar2 usm = q4_t64_extract_pair(u_s, g & 7u);
      const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
      const uint k0 = g << 5u;
      if constexpr (GateBits == 4) {
        const uint4 gp = reinterpret_cast<device const uint4*>(rg_w)[w_elem];
        const uint4 up = reinterpret_cast<device const uint4*>(ru_w)[w_elem];
        const float gs = float(g_dm.x) * float(gsm.x), gb = -(float(g_dm.y) * float(gsm.y));
        const float us = float(u_dm.x) * float(usm.x), ub = -(float(u_dm.y) * float(usm.y));
        float4 xe[4], xo[4];
        const float xsum = q4_load_bf16_32_eo(xp + k0, xe, xo);
        ag += fma(gs, q4_dot_q4_32_eo(gp, xe, xo), gb * xsum);
        au += fma(us, q4_dot_q4_32_eo(up, xe, xo), ub * xsum);
      } else if constexpr (GateBits == 5) {
        const device uint* gp = rg_w + w_elem * 5ul;
        const device uint* up = ru_w + w_elem * 5ul;
        const uint g0 = gp[0], g1 = gp[1], g2 = gp[2], g3 = gp[3], g4 = gp[4];
        const uint u0 = up[0], u1 = up[1], u2 = up[2], u3 = up[3], u4 = up[4];
        const float gs = float(g_dm.x) * float(gsm.x), gb = -(float(g_dm.y) * float(gsm.y));
        const float us = float(u_dm.x) * float(usm.x), ub = -(float(u_dm.y) * float(usm.y));
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp + k0, x0, x1);
        const float xsum = q4_sum_bf16_32(x0, x1);
        uchar4 cw[8];
        q4_decode_q5_32_from_words(g0, g1, g2, g3, g4, cw);
        ag += fma(gs, q4_dot_u8_32_regs(cw, x0, x1), gb * xsum);
        q4_decode_q5_32_from_words(u0, u1, u2, u3, u4, cw);
        au += fma(us, q4_dot_u8_32_regs(cw, x0, x1), ub * xsum);
      } else {
        const device uint2* gw2 = reinterpret_cast<device const uint2*>(rg_w);
        const device uint2* uw2 = reinterpret_cast<device const uint2*>(ru_w);
        const ulong woff = w_elem * 3ul;
        const uint2 gp0 = gw2[woff], gp1 = gw2[woff + 1ul], gp2 = gw2[woff + 2ul];
        const uint2 up0 = uw2[woff], up1 = uw2[woff + 1ul], up2 = uw2[woff + 2ul];
        const float gsc0 = g_df * float(as_type<char>(gsm.x));
        const float gsc1 = g_df * float(as_type<char>(gsm.y));
        const float usc0 = u_df * float(as_type<char>(usm.x));
        const float usc1 = u_df * float(as_type<char>(usm.y));
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp + k0, x0, x1);
        uchar4 cw[8];
        q4_unpack_q6_32(gp0, gp1, gp2, cw);
        ag += fma(gsc0, q4_dot_q6_16_signed(cw, x0), gsc1 * q4_dot_q6_16_signed(cw + 4, x1));
        q4_unpack_q6_32(up0, up1, up2, cw);
        au += fma(usc0, q4_dot_q6_16_signed(cw, x0), usc1 * q4_dot_q6_16_signed(cw + 4, x1));
      }
    }
    parts[sg][0][lane] = ag;
    parts[sg][1][lane] = au;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const float gv = (parts[0][0][lane] + parts[1][0][lane]) +
                       (parts[2][0][lane] + parts[3][0][lane]);
      const float uv = (parts[0][1][lane] + parts[1][1][lane]) +
                       (parts[2][1][lane] + parts[3][1][lane]);
      hidden[ulong(slot_base) * I + col] = q4_routed_swiglu(gv, uv);
    }
    return;
  }

  // Multi-row Tiled64 COL Gate/Up: sg 0,2 = Gate (K-split 2), sg 1,3 = Up (K-split 2).
  // Halves register pressure vs fused Gate+Up and cuts TG memory in half (2048 B)!
  const bool is_up = (sg & 1u) != 0u;
  const uint part = sg >> 1u;
  const uint g_begin = (part * n_groups) / 2u;
  const uint g_end = ((part + 1u) * n_groups) / 2u;
  const device uint* rw_base = is_up ? ru_w : rg_w;
  const device uint4* rs_u4 = reinterpret_cast<device const uint4*>(is_up ? ru_s : rg_s);
  const device half* rb_ptr = is_up ? ru_b : rg_b;

  // Dedicated Q6_K `n_rows == 1u` fast path inside split Gate/Up: eliminates
  // 3 dead row pointers/accumulators and 384 runtime `if (nr > ...)` branches/SG.
  if constexpr (GateBits == 6) {
    if (n_rows == 1u) {
      const device bfloat* xp = x + ulong(routes[slot_base]) * K;
      const device uint2* rw2 = reinterpret_cast<device const uint2*>(rw_base);
      float a0 = 0.0f;
      uint4 sb_s = uint4(0u);
      float sb_df = 0.0f;
      for (uint g = g_begin; g < g_end; ++g) {
        if (g == g_begin || (g & 7u) == 0u) {
          const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
          sb_s = rs_u4[sb_off];
          sb_df = float(rb_ptr[sb_off]);
        }
        const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
        const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
        const ulong woff = w_elem * 3ul;
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp + (g << 5u), x0, x1);
        uchar4 cw[8];
        q4_unpack_q6_32(rw2[woff], rw2[woff + 1ul], rw2[woff + 2ul], cw);
        const float sc0 = sb_df * float(as_type<char>(sm.x));
        const float sc1 = sb_df * float(as_type<char>(sm.y));
        a0 += fma(sc0, q4_dot_q6_16_signed(cw, x0), sc1 * q4_dot_q6_16_signed(cw + 4, x1));
      }
      parts[sg][0][lane] = a0;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        const float gv = parts[0][0][lane] + parts[2][0][lane];
        const float uv = parts[1][0][lane] + parts[3][0][lane];
        hidden[ulong(slot_base) * I + col] = q4_routed_swiglu(gv, uv);
      }
      return;
    }
  }

  for (uint rb = 0u; rb < n_rows; rb += 4u) {
    const uint nr = min(4u, n_rows - rb);
    const device bfloat* xp0 = x + ulong(routes[slot_base + rb]) * K;
    const device bfloat* xp1 = (nr > 1u) ? (x + ulong(routes[slot_base + rb + 1u]) * K) : xp0;
    const device bfloat* xp2 = (nr > 2u) ? (x + ulong(routes[slot_base + rb + 2u]) * K) : xp0;
    const device bfloat* xp3 = (nr > 3u) ? (x + ulong(routes[slot_base + rb + 3u]) * K) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint4 sb_s = uint4(0u);
    half2 sb_dm = half2(0.0h);
    float sb_df = 0.0f;

    for (uint g = g_begin; g < g_end; ++g) {
      if (g == g_begin || (g & 7u) == 0u) {
        const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
        sb_s = rs_u4[sb_off];
        if constexpr (GateBits == 6) {
          sb_df = float(rb_ptr[sb_off]);
        } else {
          sb_dm = reinterpret_cast<device const half2*>(rb_ptr)[sb_off];
        }
      }
      const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
      const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
      const uint k0 = g << 5u;
      if constexpr (GateBits == 4) {
        const uint4 gp = reinterpret_cast<device const uint4*>(rw_base)[w_elem];
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        q4_q4_accum_4rows(
            gp, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      } else if constexpr (GateBits == 5) {
        uchar4 cw[8];
        moe_decode_q5_32_regs(rw_base + w_elem * 5ul, cw);
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        q4_u8_accum_4rows(
            cw, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      } else {
        const device uint2* rw2 = reinterpret_cast<device const uint2*>(rw_base);
        const ulong woff = w_elem * 3ul;
        uchar4 cw[8];
        q4_unpack_q6_32(rw2[woff], rw2[woff + 1ul], rw2[woff + 2ul], cw);
        const float sc0 = sb_df * float(as_type<char>(sm.x));
        const float sc1 = sb_df * float(as_type<char>(sm.y));
        q4_q6_accum_4rows(
            cw, sc0, sc1, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      }
    }
    parts[sg][0][lane] = a0;
    if (nr > 1u) parts[sg][1][lane] = a1;
    if (nr > 2u) parts[sg][2][lane] = a2;
    if (nr > 3u) parts[sg][3][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < nr) {
      const float gv = parts[0][sg][lane] + parts[2][sg][lane];
      const float uv = parts[1][sg][lane] + parts[3][sg][lane];
      hidden[ulong(slot_base + rb + sg) * I + col] = q4_routed_swiglu(gv, uv);
    }
    if (rb + 4u < n_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <int GateBits>
inline void qwen4_moe_col_gu_unified_run(
    device const bfloat* x,
    device const uint* routes,
    device const bfloat* sigmoid_table,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    threadgroup float (*parts)[4][32],
    uint2 group,
    uint lane,
    uint sg) {
  const bool direct_m1 = (p.flags & 2u) != 0u;
  const bool fast_vec = (p.flags & 4u) != 0u;
  const bool gu_t64 = (p.flags & 16u) != 0u;
  const bool gu_k16 = ((p.flags & 8u) != 0u) && !gu_t64;

  Q4MoeTile t;
  if (direct_m1) {
    if (group.y > p.top_k) return;
    // Launch the heavier Q8_0 shared expert FIRST (`group.y == 0`) so it
    // overlaps with routed experts instead of creating a tail straggler!
    const bool shared_slot = (group.y == 0u);
    const uint slot = shared_slot ? p.top_k : (group.y - 1u);
    const uint eid = shared_slot ? p.experts : routes[slot];
    if (!shared_slot && eid >= p.experts) return;
    t = {eid, 1u, slot, slot};
  } else if ((p.flags & 64u) != 0u) {
    if (group.y >= count->col_tiles) return;
    t = tiles[tile_lists[count->nax_tiles + group.y]];
  } else {
    if (group.y >= count->total_tiles) return;
    t = tiles[tile_lists[group.y]];
  }
  const bool is_shared = (t.expert == p.experts);

  if (gu_t64) {
    if (is_shared) {
      qwen4_moe_col_gu_shared32_run(
          x, routes, sigmoid_table, t.rows, t.slot_base, direct_m1,
          sg_w, sg_s, sg_b, su_w, su_s, su_b, hidden, p, group, lane, sg);
    } else {
      qwen4_moe_col_gu_t64_run<GateBits>(
          x, routes, t.expert, t.rows, t.slot_base, direct_m1,
          rg_w, rg_s, rg_b, ru_w, ru_s, ru_b, hidden, p,
          parts, group, lane, sg);
    }
    return;
  }

  if (fast_vec) {
    qwen4_moe_col_gu_fast_vec_run<GateBits>(
        x, routes, sigmoid_table, t.expert, t.rows, t.slot_base, is_shared,
        direct_m1, gu_k16, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b, hidden, p,
        sg_w, sg_s, sg_b, su_w, su_s, su_b, group, lane, sg);
    return;
  }

  const uint I = p.intermediate;
  const uint first = group.x * 16u + sg * 4u;
  if (first >= I) return;

  const uint K = p.hidden;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  if (is_shared) {
    const device uint8_t* gw_bytes = reinterpret_cast<const device uint8_t*>(sg_w);
    const device uint8_t* uw_bytes = reinterpret_cast<const device uint8_t*>(su_w);
    for (uint row_i = 0u; row_i < t.rows; ++row_i) {
      const uint tok = direct_m1 ? 0u : routes[t.slot_base + row_i];
      const device bfloat* xp = x + ulong(tok) * K;
      float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint base = 0u; base < K; base += 256u) {
        const uint col = base + lane * 8u;
        float values[8];
        const float sum = q4_kquant_load_vec_q8<8>(xp + col, values);
        const uint grp = col >> 5u;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
          const ulong wrow = ulong(first + r);
          const ulong side = wrow * ulong(n_groups) + ulong(grp);
          const ulong woff = wrow * ulong(K) + ulong(col);
          g_acc[r] += q4_kquant_qdot_q8<8>(
              gw_bytes + woff, values, float(sg_s[side]), float(sg_b[side]), sum);
          u_acc[r] += q4_kquant_qdot_q8<8>(
              uw_bytes + woff, values, float(su_s[side]), float(su_b[side]), sum);
        }
      }
      device bfloat* dst = hidden + ulong(t.slot_base + row_i) * I + first;
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0u) {
          dst[r] = q4_shared_swiglu(gv, uv, sigmoid_table);
        }
      }
    }
    return;
  }

  // Routed Q4_K / Q5_K: VP = 16, BLOCK = 512 (bit-exact match to `quantized_expert_gate_up`).
  constexpr ulong kBP = (GateBits == 4) ? 4ul : 5ul;
  const ulong row_bytes = ulong(K) * kBP / 8ul;
  const ulong base_wrow = ulong(t.expert) * ulong(I) + ulong(first);
  const device uint8_t* gw_base =
      reinterpret_cast<const device uint8_t*>(rg_w) + base_wrow * row_bytes;
  const device uint8_t* uw_base =
      reinterpret_cast<const device uint8_t*>(ru_w) + base_wrow * row_bytes;
  const device uchar2* gs_base =
      reinterpret_cast<const device uchar2*>(rg_s) + base_wrow * ulong(n_groups);
  const device uchar2* us_base =
      reinterpret_cast<const device uchar2*>(ru_s) + base_wrow * ulong(n_groups);
  const device half2* gb_base =
      reinterpret_cast<const device half2*>(rg_b) + base_wrow * ulong(n_super);
  const device half2* ub_base =
      reinterpret_cast<const device half2*>(ru_b) + base_wrow * ulong(n_super);

  for (uint row_i = 0u; row_i < t.rows; ++row_i) {
    const uint tok = direct_m1 ? 0u : routes[t.slot_base + row_i];
    const device bfloat* xp = x + ulong(tok) * K;
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint base = 0u; base < K; base += 512u) {
      const uint col = base + lane * 16u;
      if (col < K) {
        float values[16];
        float sum;
        if constexpr (GateBits == 4) {
          sum = q4_kquant_load_vec_bf16_q4(xp + col, values);
        } else {
          sum = q4_kquant_load_vec_bf16_q5(xp + col, values);
        }
        const uint grp = col >> 5u;
        const uint sb = grp >> 3u;
        const ulong col_bytes = ulong(col) * kBP / 8ul;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
          const half2 gdm = gb_base[ulong(r) * ulong(n_super) + ulong(sb)];
          const uchar2 gsm = gs_base[ulong(r) * ulong(n_groups) + ulong(grp)];
          const float gscale = float(gdm.x) * float(gsm.x);
          const float gbias = -(float(gdm.y) * float(gsm.y));

          const half2 udm = ub_base[ulong(r) * ulong(n_super) + ulong(sb)];
          const uchar2 usm = us_base[ulong(r) * ulong(n_groups) + ulong(grp)];
          const float uscale = float(udm.x) * float(usm.x);
          const float ubias = -(float(udm.y) * float(usm.y));

          const device uint8_t* gw_ptr = gw_base + ulong(r) * row_bytes + col_bytes;
          const device uint8_t* uw_ptr = uw_base + ulong(r) * row_bytes + col_bytes;
          if constexpr (GateBits == 4) {
            g_acc[r] += q4_kquant_qdot_q4<16>(gw_ptr, values, gscale, gbias, sum);
            u_acc[r] += q4_kquant_qdot_q4<16>(uw_ptr, values, uscale, ubias, sum);
          } else {
            g_acc[r] += q4_kquant_qdot_q5<16>(gw_ptr, values, gscale, gbias, sum);
            u_acc[r] += q4_kquant_qdot_q5<16>(uw_ptr, values, uscale, ubias, sum);
          }
        }
      }
    }
    device bfloat* dst = hidden + ulong(t.slot_base + row_i) * I + first;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float gv = simd_sum(g_acc[r]);
      const float uv = simd_sum(u_acc[r]);
      if (lane == 0u) {
        dst[r] = q4_routed_swiglu(gv, uv);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_gu_q4k_unified(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4MoeTile* tiles [[buffer(3)]],
    device const uint* tile_lists [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const half* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const half* ru_b [[buffer(10)]],
    device const Q4MoeTileCount* count [[buffer(11)]],
    device bfloat* hidden [[buffer(12)]],
    constant Q4MoeParams& p [[buffer(13)]],
    device const uint* sg_w [[buffer(14)]],
    device const half* sg_s [[buffer(15)]],
    device const half* sg_b [[buffer(16)]],
    device const uint* su_w [[buffer(17)]],
    device const half* su_s [[buffer(18)]],
    device const half* su_b [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[4][4][32];
  qwen4_moe_col_gu_unified_run<4>(
      x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,
      ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      parts, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_gu_q5k_unified(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4MoeTile* tiles [[buffer(3)]],
    device const uint* tile_lists [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const half* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const half* ru_b [[buffer(10)]],
    device const Q4MoeTileCount* count [[buffer(11)]],
    device bfloat* hidden [[buffer(12)]],
    constant Q4MoeParams& p [[buffer(13)]],
    device const uint* sg_w [[buffer(14)]],
    device const half* sg_s [[buffer(15)]],
    device const half* sg_b [[buffer(16)]],
    device const uint* su_w [[buffer(17)]],
    device const half* su_s [[buffer(18)]],
    device const half* su_b [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[4][4][32];
  qwen4_moe_col_gu_unified_run<5>(
      x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,
      ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      parts, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_gu_q6k_unified(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4MoeTile* tiles [[buffer(3)]],
    device const uint* tile_lists [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const half* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const half* ru_b [[buffer(10)]],
    device const Q4MoeTileCount* count [[buffer(11)]],
    device bfloat* hidden [[buffer(12)]],
    constant Q4MoeParams& p [[buffer(13)]],
    device const uint* sg_w [[buffer(14)]],
    device const half* sg_s [[buffer(15)]],
    device const half* sg_b [[buffer(16)]],
    device const uint* su_w [[buffer(17)]],
    device const half* su_s [[buffer(18)]],
    device const half* su_b [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float parts[4][4][32];
  const bool direct_m1 = (p.flags & 2u) != 0u;
  const bool gu_t64 = (p.flags & 16u) != 0u;
  const bool gu_k16 = ((p.flags & 8u) != 0u) && !gu_t64;
  Q4MoeTile t;
  if (direct_m1) {
    if (group.y > p.top_k) return;
    const bool shared_slot = (group.y == 0u);
    const uint slot = shared_slot ? p.top_k : (group.y - 1u);
    const uint eid = shared_slot ? p.experts : routes[slot];
    if (!shared_slot && eid >= p.experts) return;
    t = {eid, 1u, slot, slot};
  } else if ((p.flags & 64u) != 0u) {
    if (group.y >= count->col_tiles) return;
    t = tiles[tile_lists[count->nax_tiles + group.y]];
  } else {
    if (group.y >= count->total_tiles) return;
    t = tiles[tile_lists[group.y]];
  }
  const bool is_shared = (t.expert == p.experts);
  if (gu_t64) {
    if (is_shared) {
      qwen4_moe_col_gu_shared32_run(
          x, routes, sigmoid_table, t.rows, t.slot_base, direct_m1,
          sg_w, sg_s, sg_b, su_w, su_s, su_b, hidden, p, group, lane, sg);
    } else {
      qwen4_moe_col_gu_t64_run<6>(
          x, routes, t.expert, t.rows, t.slot_base, direct_m1,
          rg_w, rg_s, rg_b, ru_w, ru_s, ru_b, hidden, p,
          parts, group, lane, sg);
    }
    return;
  }
  qwen4_moe_col_gu_fast_vec_run<6>(
      x, routes, sigmoid_table, t.expert, t.rows, t.slot_base,
      is_shared, direct_m1, gu_k16,
      rg_w, rg_s, rg_b, ru_w, ru_s, ru_b, hidden, p,
      sg_w, sg_s, sg_b, su_w, su_s, su_b, group, lane, sg);
}

template <int DownBits>
inline void qwen4_moe_col_dn_unified_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    uint2 group,
    uint lane,
    uint sg) {
  const bool direct_m1 = (p.flags & 2u) != 0u;
  Q4MoeTile t;
  if (direct_m1) {
    if (group.y > p.top_k) return;
    const bool shared_slot = (group.y == 0u);
    const uint slot = shared_slot ? p.top_k : (group.y - 1u);
    const uint eid = shared_slot ? p.experts : tile_lists[slot];
    if (!shared_slot && eid >= p.experts) return;
    t = {eid, 1u, slot, slot};
  } else if ((p.flags & 64u) != 0u) {
    if (group.y >= count->col_tiles) return;
    t = tiles[tile_lists[count->nax_tiles + group.y]];
  } else {
    if (group.y >= count->total_tiles) return;
    t = tiles[tile_lists[group.y]];
  }

  const uint D = p.hidden;
  const uint first8 = group.x * 32u + sg * 8u;
  if (first8 >= D) return;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const bool is_shared = (t.expert == p.experts);

  if (is_shared) {
    const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(sd_w);
    for (uint row_i = 0u; row_i < t.rows; ++row_i) {
      const device bfloat* xp = hidden + ulong(t.slot_base + row_i) * K;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint base = 0u; base < K; base += 128u) {
        const uint col = base + lane * 4u;
        if (col < K) {
          float values[4];
          const float sum = q4_kquant_load_vec_q8<4>(xp + col, values);
          const uint grp = col >> 5u;
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong wrow = ulong(first8 + r);
            const ulong side = wrow * ulong(n_groups) + ulong(grp);
            const ulong woff = wrow * ulong(K) + ulong(col);
            acc[r] += q4_kquant_qdot_q8<4>(
                w_bytes + woff, values, float(sd_s[side]), float(sd_b[side]), sum);
          }
        }
      }
      device bfloat* dst = projected + ulong(t.slot_base + row_i) * D + first8;
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const bfloat v = bfloat(simd_sum(acc[r]));
        if (lane == 0u) {
          dst[r] = v;
        }
      }
    }
    return;
  }

  // Routed Affine Q5_1 (VP=8, BLOCK=256) or Q8_0 (VP=4, BLOCK=128).
  constexpr uint kVP = (DownBits == 5) ? 8u : 4u;
  constexpr ulong kBP = (DownBits == 5) ? 5ul : 4ul;
  constexpr uint kBlock = kVP * 32u;
  const ulong row_bytes = ulong(K) * kBP / ulong(kVP);
  const ulong base_wrow = ulong(t.expert) * ulong(D) + ulong(first8);
  const device uint8_t* w_base =
      reinterpret_cast<const device uint8_t*>(rd_w) + base_wrow * row_bytes;
  const device half* s_base = rd_s + base_wrow * ulong(n_groups);
  const device half* b_base = rd_b + base_wrow * ulong(n_groups);

  for (uint row_i = 0u; row_i < t.rows; ++row_i) {
    const device bfloat* xp = hidden + ulong(t.slot_base + row_i) * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint base = 0u; base < K; base += kBlock) {
      const uint col = base + lane * kVP;
      if (col < K) {
        const uint grp = col >> 5u;
        const ulong col_bytes = ulong(col) * kBP / ulong(kVP);
        if constexpr (DownBits == 5) {
          float values[8];
          const float sum = q4_kquant_load_vec_f32_q5(xp + col, values);
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong side = ulong(r) * ulong(n_groups) + ulong(grp);
            acc[r] += q4_kquant_qdot_q5<8>(
                w_base + ulong(r) * row_bytes + col_bytes,
                values,
                float(s_base[side]),
                float(b_base[side]),
                sum);
          }
        } else {
          float values[4];
          const float sum = q4_kquant_load_vec_q8<4>(xp + col, values);
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong side = ulong(r) * ulong(n_groups) + ulong(grp);
            acc[r] += q4_kquant_qdot_q8<4>(
                w_base + ulong(r) * row_bytes + col_bytes,
                values,
                float(s_base[side]),
                float(b_base[side]),
                sum);
          }
        }
      }
    }
    device bfloat* dst = projected + ulong(t.slot_base + row_i) * D + first8;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const bfloat v = bfloat(simd_sum(acc[r]));
      if (lane == 0u) {
        dst[r] = v;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_a5_unified(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_unified_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_a8_unified(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_unified_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, group, lane, sg);
}

// Coalesced Tiled64 COL Down for Q4_K / Q5_K / Q6_K:
//   - `bn64` (`p.flags & 128`, when `D % 64 == 0 && n_super >= 2`): 64 cols/TG
//     (1 complete Tiled64 tile per TG, `sg 0,1` = cols 0..31 w/ `k_splits=2`,
//     `sg 2,3` = cols 32..63 w/ `k_splits=2` -> 0 redundant superblock loads,
//     half the TGs and half the `hidden` activation reads).
//   - Otherwise: 32 cols/TG, 4 SGs split-K (`k_splits=4`).
template <int DownBits>
inline void qwen4_moe_col_dn_t64_run(
    device const bfloat* hidden,
    uint expert,
    uint n_rows,
    uint slot_base,
    bool direct_m1,
    device const uint* rd_w,
    device const uchar* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    threadgroup float (*parts)[4][32],
    uint2 group,
    uint lane,
    uint sg) {
  const bool bn64 = (p.flags & 128u) != 0u;
  const uint D = p.hidden;
  const uint origin = bn64 ? (group.x * 64u) : (group.x * 32u);
  if (origin >= D) return;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;
  const uint half_id = sg >> 1u;
  const uint part = sg & 1u;
  const uint g_begin = bn64 ? ((part * n_groups) / 2u) : ((sg * n_groups) / 4u);
  const uint g_end = bn64 ? (((part + 1u) * n_groups) / 2u) : (((sg + 1u) * n_groups) / 4u);

  const ulong tile = ulong(expert) * ulong(D >> 6u) + ulong(origin >> 6u);
  const uint rr = (bn64 ? (half_id * 32u) : (origin & 32u)) + lane;
  const uint out_col = origin + (bn64 ? rr : lane);
  const ulong w_tile_base = tile * ulong(n_groups);
  const ulong sb_tile_base = tile * ulong(n_super);
  const device uint4* s_u4 = reinterpret_cast<device const uint4*>(rd_s);

  if (direct_m1 || n_rows == 1u) {
    const device bfloat* xp = hidden + ulong(slot_base) * K;
    float acc = 0.0f;
    uint4 sb_s = uint4(0u);
    half2 sb_dm = half2(0.0h);
    float sb_df = 0.0f;
    for (uint g = g_begin; g < g_end; ++g) {
      if (g == g_begin || (g & 7u) == 0u) {
        const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
        sb_s = s_u4[sb_off];
        if constexpr (DownBits == 6) {
          sb_df = float(rd_b[sb_off]);
        } else {
          sb_dm = reinterpret_cast<device const half2*>(rd_b)[sb_off];
        }
      }
      const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
      const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
      const uint k0 = g << 5u;
      if constexpr (DownBits == 4) {
        const uint4 gp = reinterpret_cast<device const uint4*>(rd_w)[w_elem];
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        float4 xe[4], xo[4];
        const float xsum = q4_load_bf16_32_eo(xp + k0, xe, xo);
        acc += fma(sc, q4_dot_q4_32_eo(gp, xe, xo), bi * xsum);
      } else if constexpr (DownBits == 5) {
        const device uint* wp = rd_w + w_elem * 5ul;
        const uint a0 = wp[0], a1 = wp[1], a2 = wp[2], a3 = wp[3], a4 = wp[4];
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp + k0, x0, x1);
        const float xsum = q4_sum_bf16_32(x0, x1);
        uchar4 cw[8];
        q4_decode_q5_32_from_words(a0, a1, a2, a3, a4, cw);
        acc += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * xsum);
      } else {
        const device uint2* w2 = reinterpret_cast<device const uint2*>(rd_w);
        const ulong woff = w_elem * 3ul;
        const uint2 p0 = w2[woff], p1 = w2[woff + 1ul], p2 = w2[woff + 2ul];
        const float sc0 = sb_df * float(as_type<char>(sm.x));
        const float sc1 = sb_df * float(as_type<char>(sm.y));
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp + k0, x0, x1);
        uchar4 cw[8];
        q4_unpack_q6_32(p0, p1, p2, cw);
        acc += fma(sc0, q4_dot_q6_16_signed(cw, x0), sc1 * q4_dot_q6_16_signed(cw + 4, x1));
      }
    }
    parts[sg][0][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bn64) {
      if (part == 0u) {
        const float v = parts[half_id * 2u][0][lane] + parts[half_id * 2u + 1u][0][lane];
        projected[ulong(slot_base) * D + out_col] = bfloat(v);
      }
    } else if (sg == 0u) {
      const float v = (parts[0][0][lane] + parts[1][0][lane]) +
                      (parts[2][0][lane] + parts[3][0][lane]);
      projected[ulong(slot_base) * D + out_col] = bfloat(v);
    }
    return;
  }

  // Multi-row Tiled64 COL Down: stream weights ONCE per 4-row chunk (scalar regs, 0 stack spills).
  for (uint rb = 0u; rb < n_rows; rb += 4u) {
    const uint nr = min(4u, n_rows - rb);
    const device bfloat* xp0 = hidden + ulong(slot_base + rb) * K;
    const device bfloat* xp1 = (nr > 1u) ? (hidden + ulong(slot_base + rb + 1u) * K) : xp0;
    const device bfloat* xp2 = (nr > 2u) ? (hidden + ulong(slot_base + rb + 2u) * K) : xp0;
    const device bfloat* xp3 = (nr > 3u) ? (hidden + ulong(slot_base + rb + 3u) * K) : xp0;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint4 sb_s = uint4(0u);
    half2 sb_dm = half2(0.0h);
    float sb_df = 0.0f;

    for (uint g = g_begin; g < g_end; ++g) {
      if (g == g_begin || (g & 7u) == 0u) {
        const ulong sb_off = (sb_tile_base + ulong(g >> 3u)) * 64ul + ulong(rr);
        sb_s = s_u4[sb_off];
        if constexpr (DownBits == 6) {
          sb_df = float(rd_b[sb_off]);
        } else {
          sb_dm = reinterpret_cast<device const half2*>(rd_b)[sb_off];
        }
      }
      const uchar2 sm = q4_t64_extract_pair(sb_s, g & 7u);
      const ulong w_elem = (w_tile_base + ulong(g)) * 64ul + ulong(rr);
      const uint k0 = g << 5u;
      if constexpr (DownBits == 4) {
        const uint4 gp = reinterpret_cast<device const uint4*>(rd_w)[w_elem];
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        q4_q4_accum_4rows(
            gp, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      } else if constexpr (DownBits == 5) {
        uchar4 cw[8];
        moe_decode_q5_32_regs(rd_w + w_elem * 5ul, cw);
        const float sc = float(sb_dm.x) * float(sm.x);
        const float bi = -(float(sb_dm.y) * float(sm.y));
        q4_u8_accum_4rows(
            cw, sc, bi, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      } else {
        const device uint2* w2 = reinterpret_cast<device const uint2*>(rd_w);
        const ulong woff = w_elem * 3ul;
        uchar4 cw[8];
        q4_unpack_q6_32(w2[woff], w2[woff + 1ul], w2[woff + 2ul], cw);
        const float sc0 = sb_df * float(as_type<char>(sm.x));
        const float sc1 = sb_df * float(as_type<char>(sm.y));
        q4_q6_accum_4rows(
            cw, sc0, sc1, xp0 + k0, xp1 + k0, xp2 + k0, xp3 + k0, nr, a0, a1, a2, a3);
      }
    }
    parts[sg][0][lane] = a0;
    if (nr > 1u) parts[sg][1][lane] = a1;
    if (nr > 2u) parts[sg][2][lane] = a2;
    if (nr > 3u) parts[sg][3][lane] = a3;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (bn64) {
      for (uint r = part; r < nr; r += 2u) {
        const float v = parts[half_id * 2u][r][lane] + parts[half_id * 2u + 1u][r][lane];
        projected[ulong(slot_base + rb + r) * D + out_col] = bfloat(v);
      }
    } else if (sg < nr) {
      const float v = (parts[0][sg][lane] + parts[1][sg][lane]) +
                      (parts[2][sg][lane] + parts[3][sg][lane]);
      projected[ulong(slot_base + rb + sg) * D + out_col] = bfloat(v);
    }
    if (rb + 4u < n_rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// Vectorized Direct-Gather COL Down for K-quants (Q4_K, Q5_K, Q6_K; RowMajor or Tiled64) +
// unified shared Q8_0.
template <int DownBits>
inline void qwen4_moe_col_dn_kquant_unified_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const uchar* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    threadgroup float (*t64_parts)[4][32],
    uint2 group,
    uint lane,
    uint sg) {
  const bool direct_m1 = (p.flags & 2u) != 0u;
  const bool dn_t64 = (p.flags & 32u) != 0u;
  Q4MoeTile t;
  if (direct_m1) {
    if (group.y > p.top_k) return;
    const bool shared_slot = (group.y == 0u);
    const uint slot = shared_slot ? p.top_k : (group.y - 1u);
    const uint eid = shared_slot ? p.experts : tile_lists[slot];
    if (!shared_slot && eid >= p.experts) return;
    t = {eid, 1u, slot, slot};
  } else if ((p.flags & 64u) != 0u) {
    if (group.y >= count->col_tiles) return;
    t = tiles[tile_lists[count->nax_tiles + group.y]];
  } else {
    if (group.y >= count->total_tiles) return;
    t = tiles[tile_lists[group.y]];
  }

  const bool is_shared = (t.expert == p.experts);
  if (dn_t64 && !is_shared) {
    qwen4_moe_col_dn_t64_run<DownBits>(
        hidden, t.expert, t.rows, t.slot_base, direct_m1,
        rd_w, rd_s, rd_b, projected, p, t64_parts, group, lane, sg);
    return;
  }

  const bool dn_bn64 = (p.flags & 128u) != 0u;
  const uint n_sub = dn_bn64 ? 2u : 1u;
  const uint D = p.hidden;
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3 -> 2 cols/thread = 8 cols/SG = 32 cols/TG
  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  for (uint sub = 0u; sub < n_sub; ++sub) {
    const uint col0 = (dn_bn64 ? (group.x * 64u + sub * 32u) : (group.x * 32u)) +
                      sg * 8u + r_id * 2u;
    if (col0 >= D) break;
    const uint col1 = col0 + 1u;

    if (direct_m1) {
      const device bfloat* xp = hidden + ulong(t.slot_base) * K;
      float acc0 = 0.0f, acc1 = 0.0f;
      if (is_shared) {
        const ulong row_u4 = ulong(K >> 4u);
        const device uint4* w0_u4 =
            reinterpret_cast<device const uint4*>(sd_w) + ulong(col0) * row_u4;
        const device uint4* w1_u4 =
            reinterpret_cast<device const uint4*>(sd_w) + ulong(col1) * row_u4;
        const device half* s0_row = sd_s + ulong(col0) * ulong(n_groups);
        const device half* b0_row = sd_b + ulong(col0) * ulong(n_groups);
        const device half* s1_row = sd_s + ulong(col1) * ulong(n_groups);
        const device half* b1_row = sd_b + ulong(col1) * ulong(n_groups);
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const uint4 p00 = w0_u4[g * 2u], p01 = w0_u4[g * 2u + 1u];
          const uint4 p10 = w1_u4[g * 2u], p11 = w1_u4[g * 2u + 1u];
          const float s0 = float(s0_row[g]), b0 = float(b0_row[g]);
          const float s1 = float(s1_row[g]), b1 = float(b1_row[g]);
          float4 x0[4], x1[4];
          moe_load_bf16_32(xp + (g << 5u), x0, x1);
          const float xsum = q4_sum_bf16_32(x0, x1);
          acc0 += fma(s0, q4_dot_q8_32_u4(p00, p01, x0, x1), b0 * xsum);
          acc1 += fma(s1, q4_dot_q8_32_u4(p10, p11, x0, x1), b1 * xsum);
        }
      } else {
        const ulong row0 = ulong(t.expert) * D + col0;
        const ulong row1 = row0 + 1ul;
        const ulong row_w_words = ulong(n_groups) * ulong(DownBits);
        const device uint* w0_row = rd_w + row0 * row_w_words;
        const device uint* w1_row = rd_w + row1 * row_w_words;
        const device uchar2* s0_row =
            reinterpret_cast<device const uchar2*>(rd_s) + row0 * ulong(n_groups);
        const device uchar2* s1_row =
            reinterpret_cast<device const uchar2*>(rd_s) + row1 * ulong(n_groups);
        if constexpr (DownBits == 4) {
          const device uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0_row);
          const device uint4* w1_u4 = reinterpret_cast<device const uint4*>(w1_row);
          const device half2* b0_row =
              reinterpret_cast<device const half2*>(rd_b) + row0 * ulong(n_super);
          const device half2* b1_row =
              reinterpret_cast<device const half2*>(rd_b) + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const uint4 p0 = w0_u4[g], p1 = w1_u4[g];
            const half2 dm0 = b0_row[sb], dm1 = b1_row[sb];
            const uchar2 sm0 = s0_row[g], sm1 = s1_row[g];
            const float sc0 = float(dm0.x) * float(sm0.x), bi0 = -(float(dm0.y) * float(sm0.y));
            const float sc1 = float(dm1.x) * float(sm1.x), bi1 = -(float(dm1.y) * float(sm1.y));
            float4 xe[4], xo[4];
            const float xsum = q4_load_bf16_32_eo(xp + (g << 5u), xe, xo);
            acc0 += fma(sc0, q4_dot_q4_32_eo(p0, xe, xo), bi0 * xsum);
            acc1 += fma(sc1, q4_dot_q4_32_eo(p1, xe, xo), bi1 * xsum);
          }
        } else if constexpr (DownBits == 5) {
          const device half2* b0_row =
              reinterpret_cast<device const half2*>(rd_b) + row0 * ulong(n_super);
          const device half2* b1_row =
              reinterpret_cast<device const half2*>(rd_b) + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const device uint* p0 = w0_row + ulong(g) * 5ul;
            const device uint* p1 = w1_row + ulong(g) * 5ul;
            const uint a0 = p0[0], a1 = p0[1], a2 = p0[2], a3 = p0[3], a4 = p0[4];
            const uint b0 = p1[0], b1 = p1[1], b2 = p1[2], b3 = p1[3], b4 = p1[4];
            const half2 dm0 = b0_row[sb], dm1 = b1_row[sb];
            const uchar2 sm0 = s0_row[g], sm1 = s1_row[g];
            const float sc0 = float(dm0.x) * float(sm0.x), bi0 = -(float(dm0.y) * float(sm0.y));
            const float sc1 = float(dm1.x) * float(sm1.x), bi1 = -(float(dm1.y) * float(sm1.y));
            float4 x0[4], x1[4];
            moe_load_bf16_32(xp + (g << 5u), x0, x1);
            const float xsum = q4_sum_bf16_32(x0, x1);
            uchar4 cw[8];
            q4_decode_q5_32_from_words(a0, a1, a2, a3, a4, cw);
            acc0 += fma(sc0, q4_dot_u8_32_regs(cw, x0, x1), bi0 * xsum);
            q4_decode_q5_32_from_words(b0, b1, b2, b3, b4, cw);
            acc1 += fma(sc1, q4_dot_u8_32_regs(cw, x0, x1), bi1 * xsum);
          }
        } else {
          const device uint2* w0_u2 = reinterpret_cast<device const uint2*>(w0_row);
          const device uint2* w1_u2 = reinterpret_cast<device const uint2*>(w1_row);
          const device half* b0_row = rd_b + row0 * ulong(n_super);
          const device half* b1_row = rd_b + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const ulong woff = ulong(g) * 3ul;
            const uint2 p00 = w0_u2[woff], p01 = w0_u2[woff + 1ul], p02 = w0_u2[woff + 2ul];
            const uint2 p10 = w1_u2[woff], p11 = w1_u2[woff + 1ul], p12 = w1_u2[woff + 2ul];
            const float df0 = float(b0_row[sb]), df1 = float(b1_row[sb]);
            const uchar2 sc0_u = s0_row[g], sc1_u = s1_row[g];
            const float s00 = df0 * float(as_type<char>(sc0_u.x));
            const float s01 = df0 * float(as_type<char>(sc0_u.y));
            const float s10 = df1 * float(as_type<char>(sc1_u.x));
            const float s11 = df1 * float(as_type<char>(sc1_u.y));
            float4 x0[4], x1[4];
            moe_load_bf16_32(xp + (g << 5u), x0, x1);
            uchar4 cw[8];
            q4_unpack_q6_32(p00, p01, p02, cw);
            acc0 += fma(s00, q4_dot_q6_16_signed(cw, x0), s01 * q4_dot_q6_16_signed(cw + 4, x1));
            q4_unpack_q6_32(p10, p11, p12, cw);
            acc1 += fma(s10, q4_dot_q6_16_signed(cw, x0), s11 * q4_dot_q6_16_signed(cw + 4, x1));
          }
        }
      }
      acc0 = moe_reduce_k_lanes<8>(acc0);
      acc1 = moe_reduce_k_lanes<8>(acc1);
      if (k_lane == 0u) {
        *reinterpret_cast<device bfloat2*>(projected + ulong(t.slot_base) * D + col0) =
            bfloat2(bfloat(acc0), bfloat(acc1));
      }
      continue;
    }

    // Multi-row path (M >= 2, non-NAX or light tiles): stream weights ONCE per 2-row chunk.
    for (uint rb = 0u; rb < t.rows; rb += 2u) {
      const uint nr = min(2u, t.rows - rb);
      const device bfloat* xp0 = hidden + ulong(t.slot_base + rb) * K;
      const device bfloat* xp1 = hidden + ulong(t.slot_base + rb + (nr > 1u ? 1u : 0u)) * K;
      float acc0[2] = {0.0f, 0.0f};
      float acc1[2] = {0.0f, 0.0f};

      if (is_shared) {
        const ulong row_u4 = ulong(K >> 4u);
        const device uint4* w0_u4 =
            reinterpret_cast<device const uint4*>(sd_w) + ulong(col0) * row_u4;
        const device uint4* w1_u4 =
            reinterpret_cast<device const uint4*>(sd_w) + ulong(col1) * row_u4;
        const device half* s0_row = sd_s + ulong(col0) * ulong(n_groups);
        const device half* b0_row = sd_b + ulong(col0) * ulong(n_groups);
        const device half* s1_row = sd_s + ulong(col1) * ulong(n_groups);
        const device half* b1_row = sd_b + ulong(col1) * ulong(n_groups);
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const uint4 p00 = w0_u4[g * 2u], p01 = w0_u4[g * 2u + 1u];
          const uint4 p10 = w1_u4[g * 2u], p11 = w1_u4[g * 2u + 1u];
          const float s0 = float(s0_row[g]), b0 = float(b0_row[g]);
          const float s1 = float(s1_row[g]), b1 = float(b1_row[g]);
          const uint k0 = g << 5u;
          float4 x0[4], x1[4];
          moe_load_bf16_32(xp0 + k0, x0, x1);
          float xsum = q4_sum_bf16_32(x0, x1);
          acc0[0] += fma(s0, q4_dot_q8_32_u4(p00, p01, x0, x1), b0 * xsum);
          acc1[0] += fma(s1, q4_dot_q8_32_u4(p10, p11, x0, x1), b1 * xsum);
          if (nr > 1u) {
            moe_load_bf16_32(xp1 + k0, x0, x1);
            xsum = q4_sum_bf16_32(x0, x1);
            acc0[1] += fma(s0, q4_dot_q8_32_u4(p00, p01, x0, x1), b0 * xsum);
            acc1[1] += fma(s1, q4_dot_q8_32_u4(p10, p11, x0, x1), b1 * xsum);
          }
        }
      } else {
        const ulong row0 = ulong(t.expert) * D + col0;
        const ulong row1 = row0 + 1ul;
        const ulong row_w_words = ulong(n_groups) * ulong(DownBits);
        const device uint* w0_row = rd_w + row0 * row_w_words;
        const device uint* w1_row = rd_w + row1 * row_w_words;
        const device uchar2* s0_row =
            reinterpret_cast<device const uchar2*>(rd_s) + row0 * ulong(n_groups);
        const device uchar2* s1_row =
            reinterpret_cast<device const uchar2*>(rd_s) + row1 * ulong(n_groups);
        if constexpr (DownBits == 4) {
          const device uint4* w0_u4 = reinterpret_cast<device const uint4*>(w0_row);
          const device uint4* w1_u4 = reinterpret_cast<device const uint4*>(w1_row);
          const device half2* b0_row =
              reinterpret_cast<device const half2*>(rd_b) + row0 * ulong(n_super);
          const device half2* b1_row =
              reinterpret_cast<device const half2*>(rd_b) + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const uint4 p0 = w0_u4[g], p1 = w1_u4[g];
            const half2 dm0 = b0_row[sb], dm1 = b1_row[sb];
            const uchar2 sm0 = s0_row[g], sm1 = s1_row[g];
            const float sc0 = float(dm0.x) * float(sm0.x), bi0 = -(float(dm0.y) * float(sm0.y));
            const float sc1 = float(dm1.x) * float(sm1.x), bi1 = -(float(dm1.y) * float(sm1.y));
            const uint k0 = g << 5u;
            float4 xe[4], xo[4];
            float xsum = q4_load_bf16_32_eo(xp0 + k0, xe, xo);
            acc0[0] += fma(sc0, q4_dot_q4_32_eo(p0, xe, xo), bi0 * xsum);
            acc1[0] += fma(sc1, q4_dot_q4_32_eo(p1, xe, xo), bi1 * xsum);
            if (nr > 1u) {
              xsum = q4_load_bf16_32_eo(xp1 + k0, xe, xo);
              acc0[1] += fma(sc0, q4_dot_q4_32_eo(p0, xe, xo), bi0 * xsum);
              acc1[1] += fma(sc1, q4_dot_q4_32_eo(p1, xe, xo), bi1 * xsum);
            }
          }
        } else if constexpr (DownBits == 5) {
          const device half2* b0_row =
              reinterpret_cast<device const half2*>(rd_b) + row0 * ulong(n_super);
          const device half2* b1_row =
              reinterpret_cast<device const half2*>(rd_b) + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            uchar4 cw0[8], cw1[8];
            moe_decode_q5_32_regs(w0_row + ulong(g) * 5ul, cw0);
            moe_decode_q5_32_regs(w1_row + ulong(g) * 5ul, cw1);
            const half2 dm0 = b0_row[sb], dm1 = b1_row[sb];
            const uchar2 sm0 = s0_row[g], sm1 = s1_row[g];
            const float sc0 = float(dm0.x) * float(sm0.x), bi0 = -(float(dm0.y) * float(sm0.y));
            const float sc1 = float(dm1.x) * float(sm1.x), bi1 = -(float(dm1.y) * float(sm1.y));
            const uint k0 = g << 5u;
            q4_u8_accum_dual_2rows(
                cw0, cw1, sc0, bi0, sc1, bi1, xp0 + k0, xp1 + k0, nr, acc0, acc1);
          }
        } else {
          const device uint2* w0_u2 = reinterpret_cast<device const uint2*>(w0_row);
          const device uint2* w1_u2 = reinterpret_cast<device const uint2*>(w1_row);
          const device half* b0_row = rd_b + row0 * ulong(n_super);
          const device half* b1_row = rd_b + row1 * ulong(n_super);
          for (uint sb = 0u; sb < n_super; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const ulong woff = ulong(g) * 3ul;
            uchar4 cw0[8], cw1[8];
            q4_unpack_q6_32(w0_u2[woff], w0_u2[woff + 1ul], w0_u2[woff + 2ul], cw0);
            q4_unpack_q6_32(w1_u2[woff], w1_u2[woff + 1ul], w1_u2[woff + 2ul], cw1);
            const float df0 = float(b0_row[sb]), df1 = float(b1_row[sb]);
            const uchar2 sc0_u = s0_row[g], sc1_u = s1_row[g];
            const float s00 = df0 * float(as_type<char>(sc0_u.x));
            const float s01 = df0 * float(as_type<char>(sc0_u.y));
            const float s10 = df1 * float(as_type<char>(sc1_u.x));
            const float s11 = df1 * float(as_type<char>(sc1_u.y));
            const uint k0 = g << 5u;
            q4_q6_accum_dual_2rows(
                cw0, cw1, s00, s01, s10, s11, xp0 + k0, xp1 + k0, nr, acc0, acc1);
          }
        }
      }
      for (uint i = 0u; i < nr; ++i) {
        const float v0 = moe_reduce_k_lanes<8>(acc0[i]);
        const float v1 = moe_reduce_k_lanes<8>(acc1[i]);
        if (k_lane == 0u) {
          *reinterpret_cast<device bfloat2*>(projected + ulong(t.slot_base + rb + i) * D + col0) =
              bfloat2(bfloat(v0), bfloat(v1));
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_q4k_v2_unified(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const uchar* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float t64_parts[4][4][32];
  qwen4_moe_col_dn_kquant_unified_run<4>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, t64_parts, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_q5k_v2_unified(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const uchar* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float t64_parts[4][4][32];
  qwen4_moe_col_dn_kquant_unified_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, t64_parts, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_q6k_v2_unified(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const uchar* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float t64_parts[4][4][32];
  qwen4_moe_col_dn_kquant_unified_run<6>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, t64_parts, group, lane, sg);
}
