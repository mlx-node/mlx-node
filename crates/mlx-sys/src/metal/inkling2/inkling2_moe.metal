// Grouped & Fused NVFP4 / Q8_0 MoE Metal kernels for Inkling-2-Mini on Apple Silicon
// (M5 Max NAX tensor ops + coalesced SIMD multi-row QMV + zero-gather M=1 fused kernels).
// Compiled into paged_attn.metallib with -fno-fast-math.
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "inkling2_moe_abi.h"
#include "../common/moe_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

// Exact 0-ULP branchless FP4 E2M1 decode WITHOUT the 16384.0h factor (2^14 hoisted ONCE
// per 16-elem group into FP32 `scale * 16384.0f` -> 0-ULP bit-identical while eliminating
// 4 vector half4 multiplies per 16 weights!).
// Matches mlx/backend/metal/kernels/fp4.h bit-for-bit for ALL 16 nibble values 0..15:
//   nib=0..7  -> (+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0) * 2^-14
//   nib=8..15 -> (-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0) * 2^-14
inline half4 decode_nvfp4_4_half_unscaled(uint packed16) {
  const ushort4 sh = ushort4(
      ushort(packed16),
      ushort(packed16 >> 4u),
      ushort(packed16 >> 8u),
      ushort(packed16 >> 12u));
  const ushort4 bits = ((sh & ushort4(7u)) << 9u) | ((sh & ushort4(8u)) << 12u);
  return as_type<half4>(bits);
}

inline void decode_nvfp4_16_half_unscaled(uint2 packed, thread half4 (&w)[4]) {
  w[0] = decode_nvfp4_4_half_unscaled(packed.x);
  w[1] = decode_nvfp4_4_half_unscaled(packed.x >> 16u);
  w[2] = decode_nvfp4_4_half_unscaled(packed.y);
  w[3] = decode_nvfp4_4_half_unscaled(packed.y >> 16u);
}

inline float inkling2_decode_fp8_e4m3_x16384(uint8_t bits) {
  const uint16_t v = bits & 127u;
  const uint16_t sign_bit = uint16_t((bits >> 7u) & 1u) << 15u;
  const uint16_t u = (v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit;
  return float(as_type<half>(u) * 256.0h) * 16384.0f;
}

inline float dot_4x4_half(const thread half4 (&w)[4], const thread float4 (&x)[4]) {
  return (dot(float4(w[0]), x[0]) + dot(float4(w[1]), x[1])) +
         (dot(float4(w[2]), x[2]) + dot(float4(w[3]), x[3]));
}

// Raw uint4 x-load (8 regs vs 16 regs) + explicit FMA dot for 16 unscaled FP4 half4 weights.
inline float dot_4x4_half_u4_fma(const thread half4 (&w)[4], uint4 xa, uint4 xb) {
  float4 d = float4(w[0]) * float4(as_type<bfloat4>(xa.xy));
  d = fma(float4(w[1]), float4(as_type<bfloat4>(xa.zw)), d);
  d = fma(float4(w[2]), float4(as_type<bfloat4>(xb.xy)), d);
  d = fma(float4(w[3]), float4(as_type<bfloat4>(xb.zw)), d);
  return (d.x + d.y) + (d.z + d.w);
}

// Exact FP8 E4M3FN decode (matches mlx/backend/metal/kernels/fp8.h bit-for-bit).
inline float inkling2_decode_fp8_e4m3(uint8_t bits) {
  const uint16_t v = bits & 127u;
  const uint16_t sign_bit = uint16_t((bits >> 7u) & 1u) << 15u;
  const uint16_t u = (v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit;
  return float(as_type<half>(u) * 256.0h);
}

// Exact vectorized 4x FP8 E4M3FN decode WITHOUT the 256.0h factor (hoisted ONCE per 32-elem
// group in FP32: bit-identical to 4x inkling2_decode_fp8_e4m3 while saving 8 vector half muls!).
inline half4 decode_fp8_e4m3_4_half_unscaled(uint packed) {
  const ushort4 b = ushort4(as_type<uchar4>(packed));
  const ushort4 v = b & ushort4(127u);
  const ushort4 sign_bit = (b & ushort4(128u)) << 8u;
  const ushort4 u = (v << 7u) | (((v + 1u) >> 7u) << 14u) | sign_bit;
  return as_type<half4>(u);
}

inline void decode_mxfp8_32_half_unscaled(const device uint4 *w_u4, thread half4 (&w)[8]) {
  const uint4 p0 = w_u4[0];
  const uint4 p1 = w_u4[1];
  w[0] = decode_fp8_e4m3_4_half_unscaled(p0.x);
  w[1] = decode_fp8_e4m3_4_half_unscaled(p0.y);
  w[2] = decode_fp8_e4m3_4_half_unscaled(p0.z);
  w[3] = decode_fp8_e4m3_4_half_unscaled(p0.w);
  w[4] = decode_fp8_e4m3_4_half_unscaled(p1.x);
  w[5] = decode_fp8_e4m3_4_half_unscaled(p1.y);
  w[6] = decode_fp8_e4m3_4_half_unscaled(p1.z);
  w[7] = decode_fp8_e4m3_4_half_unscaled(p1.w);
}

inline float dot_mxfp8_32_regs(
    const thread half4 (&w)[8],
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(w[0]), x0[0]);
  acc += dot(float4(w[1]), x0[1]);
  acc += dot(float4(w[2]), x0[2]);
  acc += dot(float4(w[3]), x0[3]);
  acc += dot(float4(w[4]), x1[0]);
  acc += dot(float4(w[5]), x1[1]);
  acc += dot(float4(w[6]), x1[2]);
  acc += dot(float4(w[7]), x1[3]);
  return acc * 256.0f;
}

// Exact FP8 UE8M0 scale decode (matches mlx/backend/metal/kernels/fp8.h bit-for-bit).
inline float inkling2_decode_fp8_e8m0(uint8_t bits) {
  const uint u = (bits == 0u) ? 0x400000u : (uint(bits) << 23u);
  return as_type<float>(u);
}

inline float inkling2_read_sidecar(device const uchar *ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<device const float *>(ptr)[idx];
  }
  return float(reinterpret_cast<device const bfloat *>(ptr)[idx]);
}

inline float inkling2_read_f16_scale(device const uchar *ptr, ulong idx) {
  return float(reinterpret_cast<device const half *>(ptr)[idx]);
}

inline float inkling2_moe_sigmoid(float x) {
  return 1.0f / (1.0f + exp(-x));
}

inline float inkling2_moe_softcap(float x, float cap) {
  if (cap <= 0.0f) {
    return x;
  }
  return cap * tanh(clamp(x / cap, -20.0f, 20.0f));
}

inline bfloat inkling2_moe_situ_epilogue(
    float gate_v,
    float up_v,
    float outer_scale,
    float gate_cap,
    float up_cap,
    bool round_bf16) {
  if (round_bf16) {
    gate_v = float(bfloat(gate_v));
    up_v = float(bfloat(up_v));
  }
  gate_v = gate_v * outer_scale;
  up_v = up_v * outer_scale;
  const float g_sc = inkling2_moe_softcap(gate_v, gate_cap);
  const float u_sc = inkling2_moe_softcap(up_v, up_cap);
  const float g_sig = inkling2_moe_sigmoid(gate_v);
  return bfloat(g_sc * g_sig * u_sc);
}

// Load 16 BF16 activations into 4 float4 registers using 2 x 128-bit uint4 loads.
inline void load_bf16_16(device const bfloat *src, thread float4 (&x)[4]) {
  const device uint4 *p = reinterpret_cast<device const uint4 *>(src);
  const uint4 a = p[0];
  const uint4 b = p[1];
  x[0] = float4(as_type<bfloat4>(a.xy));
  x[1] = float4(as_type<bfloat4>(a.zw));
  x[2] = float4(as_type<bfloat4>(b.xy));
  x[3] = float4(as_type<bfloat4>(b.zw));
}

// Accumulate dot of 16 uint8 affine Q8_0 weights (preloaded in uint4 p) against 4 float4 activations.
inline float dot_q8_16_accum(float acc, uint4 p, const thread float4 (&x)[4]) {
  acc += dot(float4(as_type<uchar4>(p.x)), x[0]);
  acc += dot(float4(as_type<uchar4>(p.y)), x[1]);
  acc += dot(float4(as_type<uchar4>(p.z)), x[2]);
  acc += dot(float4(as_type<uchar4>(p.w)), x[3]);
  return acc;
}

// Accumulate dot of 16 symmetric Q8_0 weights (`int8(u8 ^ 0x80)`, exact 0-ULP to `u8 - 128`).
inline float dot_q8_sym_16_accum(float acc, uint4 p, const thread float4 (&x)[4]) {
  acc += dot(float4(as_type<char4>(p.x ^ 0x80808080u)), x[0]);
  acc += dot(float4(as_type<char4>(p.y ^ 0x80808080u)), x[1]);
  acc += dot(float4(as_type<char4>(p.z ^ 0x80808080u)), x[2]);
  acc += dot(float4(as_type<char4>(p.w ^ 0x80808080u)), x[3]);
  return acc;
}

// Explicit-FMA dot of 32 symmetric Q8_0 weights against 4 preloaded uint4 BF16 packs.
inline float dot_q8_sym_32_regs_fma(
    uint4 p0,
    uint4 p1,
    uint4 x01,
    uint4 x23,
    uint4 x45,
    uint4 x67) {
  float4 d = float4(as_type<char4>(p0.x ^ 0x80808080u)) * float4(as_type<bfloat4>(x01.xy));
  d = fma(float4(as_type<char4>(p0.y ^ 0x80808080u)), float4(as_type<bfloat4>(x01.zw)), d);
  d = fma(float4(as_type<char4>(p0.z ^ 0x80808080u)), float4(as_type<bfloat4>(x23.xy)), d);
  d = fma(float4(as_type<char4>(p0.w ^ 0x80808080u)), float4(as_type<bfloat4>(x23.zw)), d);
  d = fma(float4(as_type<char4>(p1.x ^ 0x80808080u)), float4(as_type<bfloat4>(x45.xy)), d);
  d = fma(float4(as_type<char4>(p1.y ^ 0x80808080u)), float4(as_type<bfloat4>(x45.zw)), d);
  d = fma(float4(as_type<char4>(p1.z ^ 0x80808080u)), float4(as_type<bfloat4>(x67.xy)), d);
  d = fma(float4(as_type<char4>(p1.w ^ 0x80808080u)), float4(as_type<bfloat4>(x67.zw)), d);
  return (d.x + d.y) + (d.z + d.w);
}

inline float dot_q5k_32_regs(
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

inline float4 sum_bf16_16_v4(const thread float4 (&x)[4]) {
  return (x[0] + x[1]) + (x[2] + x[3]);
}

// ============================================================================
// 1. M=1 Zero-Gather Fused Kernels (NVFP4 & Q8_0)
// ============================================================================

// Grid: (ceil(I / 4), top_k, 1), TG: (64, 1, 1) -> 2 SGs x 2 cols/SG = 4 cols/TG.
// k_lanes = 16 -> 16 consecutive lanes read 16 * 8 = 128 bytes (1 full cacheline) per uint2 load,
// 0-ULP unscaled branchless ALU FP4 decode, exact same FP32 reduction order as simd_gate_up_situ_nvfp4!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_gate_up_situ_nvfp4(
    device const bfloat *x [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const uchar *gu_w [[buffer(2)]],
    device const uint8_t *gu_s [[buffer(3)]],
    device const float *gu_outer [[buffer(4)]],
    device bfloat *act_out [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 16u;
  const uint slot = group.y;
  if (slot >= p.top_k) return;

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 4u; // 0..1
  const uint col = group.x * 4u + sg * 2u + r_id;
  if (col >= p.intermediate) return;

  const uint expert = uint(indices[slot]);
  const uint K = p.hidden;
  const uint N2 = p.intermediate * 2u;
  const uint n_groups = K >> 4u;
  const ulong row_w_stride = ulong(K >> 1u);
  const ulong row_s_stride = ulong(n_groups);
  const ulong exp_row_base = ulong(expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (p.intermediate + col);

  const device uint2 *gw_u2 = reinterpret_cast<device const uint2 *>(
      gu_w + (exp_row_base + g_row) * row_w_stride);
  const device uint8_t *gs_row = gu_s + (exp_row_base + g_row) * row_s_stride;
  const device uint2 *uw_u2 = reinterpret_cast<device const uint2 *>(
      gu_w + (exp_row_base + u_row) * row_w_stride);
  const device uint8_t *us_row = gu_s + (exp_row_base + u_row) * row_s_stride;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    float4 xv[4];
    load_bf16_16(x + (g << 4u), xv);

    half4 wv[4];
    decode_nvfp4_16_half_unscaled(gw_u2[g], wv);
    acc_g += inkling2_decode_fp8_e4m3_x16384(gs_row[g]) * dot_4x4_half(wv, xv);

    decode_nvfp4_16_half_unscaled(uw_u2[g], wv);
    acc_u += inkling2_decode_fp8_e4m3_x16384(us_row[g]) * dot_4x4_half(wv, xv);
  }

  acc_g = moe_reduce_k_lanes<16>(acc_g);
  acc_u = moe_reduce_k_lanes<16>(acc_u);
  if (k_lane == 0u) {
    const float outer_s = (p.flags & 2u) ? gu_outer[expert] : 1.0f;
    const bool round_bf16 = (p.flags & 8u) != 0u;
    act_out[ulong(slot) * p.intermediate + col] = inkling2_moe_situ_epilogue(
        acc_g, acc_u, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
  }
}

// Grid: (ceil(I / 8), top_k, 1), TG: (64, 1, 1) -> 2 SGs x 4 cols/SG = 8 cols/TG.
// k_lanes = 8 -> 8 consecutive lanes read 8 * 32 = 256 bytes (2 full cachelines) per load!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_gate_up_situ_q8(
    device const bfloat *x [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const uchar *gu_w [[buffer(2)]],
    device const uchar *gu_s [[buffer(3)]],
    device const uchar *gu_b [[buffer(4)]],
    device bfloat *act_out [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 8u;
  const uint slot = group.y;
  if (slot >= p.top_k) return;

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.intermediate) return;

  const uint expert = uint(indices[slot]);
  const uint K = p.hidden;
  const uint N2 = p.intermediate * 2u;
  const uint n_groups = K >> 5u;
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;
  const ulong exp_row_base = ulong(expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (p.intermediate + col);

  const device uint4 *gw_u4 = reinterpret_cast<device const uint4 *>(
      gu_w + (exp_row_base + g_row) * ulong(K));
  const ulong gs_base = (exp_row_base + g_row) * ulong(n_groups);
  const device uint4 *uw_u4 = reinterpret_cast<device const uint4 *>(
      gu_w + (exp_row_base + u_row) * ulong(K));
  const ulong us_base = (exp_row_base + u_row) * ulong(n_groups);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  if (sym_q8) {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_read_f16_scale(gu_s, gs_base + g);
      const float us = inkling2_read_f16_scale(gu_s, us_base + g);
      const uint4 gp0 = gw_u4[g * 2u];
      const uint4 gp1 = gw_u4[g * 2u + 1u];
      const uint4 up0 = uw_u4[g * 2u];
      const uint4 up1 = uw_u4[g * 2u + 1u];
      float4 x0[4], x1[4];
      moe_load_bf16_32(x + (g << 5u), x0, x1);
      const float gd = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, gp0, x0), gp1, x1);
      const float ud = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, up0, x0), up1, x1);
      acc_g += gs * gd;
      acc_u += us * ud;
    }
  } else {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_read_sidecar(gu_s, gs_base + g, sidecar_f32);
      const float gb = inkling2_read_sidecar(gu_b, gs_base + g, sidecar_f32);
      const float us = inkling2_read_sidecar(gu_s, us_base + g, sidecar_f32);
      const float ub = inkling2_read_sidecar(gu_b, us_base + g, sidecar_f32);
      const uint4 gp0 = gw_u4[g * 2u];
      const uint4 gp1 = gw_u4[g * 2u + 1u];
      const uint4 up0 = uw_u4[g * 2u];
      const uint4 up1 = uw_u4[g * 2u + 1u];
      float4 x0[4], x1[4];
      moe_load_bf16_32(x + (g << 5u), x0, x1);
      const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
      const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
      const float gd = dot_q8_16_accum(dot_q8_16_accum(0.0f, gp0, x0), gp1, x1);
      const float ud = dot_q8_16_accum(dot_q8_16_accum(0.0f, up0, x0), up1, x1);
      acc_g += gs * gd + gb * x_sum;
      acc_u += us * ud + ub * x_sum;
    }
  }

  acc_g = moe_reduce_k_lanes<8>(acc_g);
  acc_u = moe_reduce_k_lanes<8>(acc_u);
  if (k_lane == 0u) {
    const bool round_bf16 = (p.flags & 8u) != 0u;
    act_out[ulong(slot) * p.intermediate + col] = inkling2_moe_situ_epilogue(
        acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
  }
}

// Grid: (ceil(I / 8), top_k, 1), TG: (64, 1, 1) -> 2 SGs x 4 cols/SG = 8 cols/TG.
// Native MXFP8 (E4M3FN weights + UE8M0 scales, group_size=32): k_lanes = 8 -> 256B coalesced loads!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_gate_up_situ_mxfp8(
    device const bfloat *x [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const uchar *gu_w [[buffer(2)]],
    device const uint8_t *gu_s [[buffer(3)]],
    device bfloat *act_out [[buffer(4)]],
    constant Inkling2MoeParams &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 8u;
  const uint slot = group.y;
  if (slot >= p.top_k) return;

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.intermediate) return;

  const uint expert = uint(indices[slot]);
  const uint K = p.hidden;
  const uint N2 = p.intermediate * 2u;
  const uint n_groups = K >> 5u;
  const ulong exp_row_base = ulong(expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (p.intermediate + col);

  const device uchar *gw_row = gu_w + (exp_row_base + g_row) * ulong(K);
  const device uint8_t *gs_row = gu_s + (exp_row_base + g_row) * ulong(n_groups);
  const device uchar *uw_row = gu_w + (exp_row_base + u_row) * ulong(K);
  const device uint8_t *us_row = gu_s + (exp_row_base + u_row) * ulong(n_groups);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const float gs = inkling2_decode_fp8_e8m0(gs_row[g]);
    const float us = inkling2_decode_fp8_e8m0(us_row[g]);
    half4 gw[8], uw[8];
    decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(gw_row + ulong(g) * 32ul), gw);
    decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(uw_row + ulong(g) * 32ul), uw);
    float4 x0[4], x1[4];
    moe_load_bf16_32(x + (g << 5u), x0, x1);
    acc_g += gs * dot_mxfp8_32_regs(gw, x0, x1);
    acc_u += us * dot_mxfp8_32_regs(uw, x0, x1);
  }

  acc_g = moe_reduce_k_lanes<8>(acc_g);
  acc_u = moe_reduce_k_lanes<8>(acc_u);
  if (k_lane == 0u) {
    const bool round_bf16 = (p.flags & 8u) != 0u;
    act_out[ulong(slot) * p.intermediate + col] = inkling2_moe_situ_epilogue(
        acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
  }
}

// Grid: (ceil(I / 8), top_k, 1), TG: (64, 1, 1) -> 2 SGs x 4 cols/SG = 8 cols/TG.
// RowMajor Q5_K (256-elem super-blocks = 8 sub-blocks of 32): k_lanes = 8 maps the 8 lanes
// 1:1 onto the 8 sub-blocks of each super-block (shared uniform half2 (d, dmin), 16B coalesced
// uchar2 (sc, m), 160B contiguous 5-bit weights). Exact same FP32 reduction order as
// `inkling2_moe_simd_gate_up_situ_q5k` -> 0-ULP bit-exact M=1..32!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_gate_up_situ_q5k(
    device const bfloat *x [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const uint *gu_w [[buffer(2)]],
    device const uchar *gu_s [[buffer(3)]],
    device const half *gu_b [[buffer(4)]],
    device bfloat *act_out [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 8u;
  const uint slot = group.y;
  if (slot >= p.top_k) return;

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.intermediate) return;

  const uint expert = uint(indices[slot]);
  const uint K = p.hidden;
  const uint N2 = p.intermediate * 2u;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;
  const ulong row_w_words = ulong(n_groups) * 5ul;
  const ulong exp_row_base = ulong(expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (p.intermediate + col);

  const device uint *gw_row = gu_w + (exp_row_base + g_row) * row_w_words;
  const device uchar2 *gs_row =
      reinterpret_cast<device const uchar2 *>(gu_s) + (exp_row_base + g_row) * ulong(n_groups);
  const device half2 *gb_row =
      reinterpret_cast<device const half2 *>(gu_b) + (exp_row_base + g_row) * ulong(n_super);

  const device uint *uw_row = gu_w + (exp_row_base + u_row) * row_w_words;
  const device uchar2 *us_row =
      reinterpret_cast<device const uchar2 *>(gu_s) + (exp_row_base + u_row) * ulong(n_groups);
  const device half2 *ub_row =
      reinterpret_cast<device const half2 *>(gu_b) + (exp_row_base + u_row) * ulong(n_super);

  float acc_g = 0.0f;
  float acc_u = 0.0f;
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
    moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
    moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
    float4 x0[4], x1[4];
    moe_load_bf16_32(x + (g << 5u), x0, x1);
    const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
    const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
    acc_g += gs * dot_q5k_32_regs(gw, x0, x1) + gb * x_sum;
    acc_u += us * dot_q5k_32_regs(uw, x0, x1) + ub * x_sum;
  }

  acc_g = moe_reduce_k_lanes<8>(acc_g);
  acc_u = moe_reduce_k_lanes<8>(acc_u);
  if (k_lane == 0u) {
    const bool round_bf16 = (p.flags & 8u) != 0u;
    act_out[ulong(slot) * p.intermediate + col] = inkling2_moe_situ_epilogue(
        acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
  }
}

// Grid: (ceil(D / 4), 1, 1), TG: (64, 1, 1).
// k_lanes = 8 with uint2 loads -> 72 / 8 = 9 exact iters (0% divergence!), 0-ULP unscaled
// branchless ALU FP4 decode, exact same FP32 reduction order as simd_down_nvfp4 -> 0-ULP M=1..32!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_nvfp4(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uint8_t *dn_s [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 8u;
  threadgroup float slot_vals[16][4];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group_x * 4u + r_id;
  const bool valid_col = col < p.hidden;

  const uint K = p.intermediate;
  const uint n_groups = K >> 4u;
  const ulong row_w_stride = ulong(K >> 1u);
  const ulong row_s_stride = ulong(n_groups);

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(p.hidden) + col;
      const device uint2 *w_u2 = reinterpret_cast<device const uint2 *>(
          dn_w + row_idx * row_w_stride);
      const device uint8_t *s_row = dn_s + row_idx * row_s_stride;
      const device bfloat *a_row = act + ulong(slot) * K;
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        float4 xv[4];
        half4 wv[4];
        load_bf16_16(a_row + (g << 4u), xv);
        decode_nvfp4_16_half_unscaled(w_u2[g], wv);
        acc += inkling2_decode_fp8_e4m3_x16384(s_row[g]) * dot_4x4_half(wv, xv);
      }
    }
    acc = moe_reduce_k_lanes<8>(acc);
    if (k_lane == 0u) {
      // Preserve exact BF16 boundary of down_proj before gamma-weighted FP32 combine!
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    out[col] = bfloat(sum);
  }
}

// Fused M=1 NVFP4 down_proj + combine + static post_conv (k=4) + optional FP32 residual + hist_out.
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_sconv_nvfp4(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uint8_t *dn_s [[buffer(4)]],
    device const uchar *post_w [[buffer(5)]],
    device const uchar *hist_in [[buffer(6)]],
    device const uchar *res_raw [[buffer(7)]],
    device bfloat *out [[buffer(8)]],
    device bfloat *hist_out [[buffer(9)]],
    device bfloat *tape_out [[buffer(10)]],
    constant Inkling2MoeParams &p [[buffer(11)]],
    constant Inkling2MoePostConvParams &pc [[buffer(12)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 8u;
  threadgroup float slot_vals[16][4];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group_x * 4u + r_id;
  const uint D = p.hidden;
  const bool valid_col = col < D;

  const uint K = p.intermediate;
  const uint n_groups = K >> 4u;
  const ulong row_w_stride = ulong(K >> 1u);
  const ulong row_s_stride = ulong(n_groups);

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(D) + col;
      const device uint2 *w_u2 = reinterpret_cast<device const uint2 *>(
          dn_w + row_idx * row_w_stride);
      const device uint8_t *s_row = dn_s + row_idx * row_s_stride;
      const device bfloat *a_row = act + ulong(slot) * K;
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        float4 xv[4];
        half4 wv[4];
        load_bf16_16(a_row + (g << 4u), xv);
        decode_nvfp4_16_half_unscaled(w_u2[g], wv);
        acc += inkling2_decode_fp8_e4m3_x16384(s_row[g]) * dot_4x4_half(wv, xv);
      }
    }
    acc = moe_reduce_k_lanes<8>(acc);
    if (k_lane == 0u) {
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    const bfloat moe_b = bfloat(sum);
    if ((pc.flags & 8u) != 0u) {
      tape_out[col] = moe_b;
    }
    const float x0 = float(moe_b);
    const uint h_f32 = pc.hist_f32_mask & 1u;
    const float x3 = moe_read_f32(hist_in, 0ul * ulong(D) + col, h_f32);
    const float x2 = moe_read_f32(hist_in, 1ul * ulong(D) + col, h_f32);
    const float x1 = moe_read_f32(hist_in, 2ul * ulong(D) + col, h_f32);

    const uint w_f32 = pc.flags & 1u;
    const ulong wb = ulong(col) * 4ul;
    const float w3 = moe_read_f32(post_w, wb + 0ul, w_f32);
    const float w2 = moe_read_f32(post_w, wb + 1ul, w_f32);
    const float w1 = moe_read_f32(post_w, wb + 2ul, w_f32);
    const float w0 = moe_read_f32(post_w, wb + 3ul, w_f32);

    const float scale = 0.44721359549995793f;
    const float conv_acc = x0 + w3 * x3 + w2 * x2 + w1 * x1 + w0 * x0;
    const bfloat conv_val = bfloat(conv_acc * scale);
    if ((pc.flags & 2u) != 0u) {
      const uint r_f32 = (pc.flags >> 2u) & 1u;
      const float rv = moe_read_f32(res_raw, ulong(col), r_f32);
      out[col] = bfloat(rv + float(conv_val));
    } else {
      out[col] = conv_val;
    }
    hist_out[0ul * ulong(D) + col] = bfloat(x2);
    hist_out[1ul * ulong(D) + col] = bfloat(x1);
    hist_out[2ul * ulong(D) + col] = moe_b;
  }
}

// Grid: (ceil(D / 8), 1, 1), TG: (64, 1, 1).
// k_lanes = 4 (4 * 32 = 128B full cacheline!), 8 output cols per TG, 2 SGs split top_k slots.
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_q8(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uchar *dn_s [[buffer(4)]],
    device const uchar *dn_b [[buffer(5)]],
    device bfloat *out [[buffer(6)]],
    constant Inkling2MoeParams &p [[buffer(7)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 4u;
  threadgroup float slot_vals[16][8];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group_x * 8u + r_id;
  const bool valid_col = col < p.hidden;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(p.hidden) + col;
      const device uint4 *w_u4 = reinterpret_cast<device const uint4 *>(dn_w + row_idx * ulong(K));
      const ulong s_base = row_idx * ulong(n_groups);
      const device bfloat *a_row = act + ulong(slot) * K;
      if (sym_q8) {
        for (uint g = k_lane; g < n_groups; g += kLanes) {
          const float sc = inkling2_read_f16_scale(dn_s, s_base + g);
          const uint4 p0 = w_u4[g * 2u];
          const uint4 p1 = w_u4[g * 2u + 1u];
          float4 x0[4], x1[4];
          moe_load_bf16_32(a_row + (g << 5u), x0, x1);
          const float dp = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, p0, x0), p1, x1);
          acc += sc * dp;
        }
      } else {
        for (uint g = k_lane; g < n_groups; g += kLanes) {
          const float sc = inkling2_read_sidecar(dn_s, s_base + g, sidecar_f32);
          const float bi = inkling2_read_sidecar(dn_b, s_base + g, sidecar_f32);
          const uint4 p0 = w_u4[g * 2u];
          const uint4 p1 = w_u4[g * 2u + 1u];
          float4 x0[4], x1[4];
          moe_load_bf16_32(a_row + (g << 5u), x0, x1);
          const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
          const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
          const float dp = dot_q8_16_accum(dot_q8_16_accum(0.0f, p0, x0), p1, x1);
          acc += sc * dp + bi * x_sum;
        }
      }
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    out[col] = bfloat(sum);
  }
}

// Fused M=1 Q8_0 down_proj + combine + static post_conv (k=4) + optional FP32 residual + hist_out.
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_sconv_q8(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uchar *dn_s [[buffer(4)]],
    device const uchar *dn_b [[buffer(5)]],
    device const uchar *post_w [[buffer(6)]],
    device const uchar *hist_in [[buffer(7)]],
    device const uchar *res_raw [[buffer(8)]],
    device bfloat *out [[buffer(9)]],
    device bfloat *hist_out [[buffer(10)]],
    device bfloat *tape_out [[buffer(11)]],
    constant Inkling2MoeParams &p [[buffer(12)]],
    constant Inkling2MoePostConvParams &pc [[buffer(13)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 4u;
  threadgroup float slot_vals[16][8];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group_x * 8u + r_id;
  const uint D = p.hidden;
  const bool valid_col = col < D;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(D) + col;
      const device uint4 *w_u4 = reinterpret_cast<device const uint4 *>(dn_w + row_idx * ulong(K));
      const ulong s_base = row_idx * ulong(n_groups);
      const device bfloat *a_row = act + ulong(slot) * K;
      if (sym_q8) {
        for (uint g = k_lane; g < n_groups; g += kLanes) {
          const float sc = inkling2_read_f16_scale(dn_s, s_base + g);
          const uint4 p0 = w_u4[g * 2u];
          const uint4 p1 = w_u4[g * 2u + 1u];
          float4 x0[4], x1[4];
          moe_load_bf16_32(a_row + (g << 5u), x0, x1);
          const float dp = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, p0, x0), p1, x1);
          acc += sc * dp;
        }
      } else {
        for (uint g = k_lane; g < n_groups; g += kLanes) {
          const float sc = inkling2_read_sidecar(dn_s, s_base + g, sidecar_f32);
          const float bi = inkling2_read_sidecar(dn_b, s_base + g, sidecar_f32);
          const uint4 p0 = w_u4[g * 2u];
          const uint4 p1 = w_u4[g * 2u + 1u];
          float4 x0[4], x1[4];
          moe_load_bf16_32(a_row + (g << 5u), x0, x1);
          const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
          const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
          const float dp = dot_q8_16_accum(dot_q8_16_accum(0.0f, p0, x0), p1, x1);
          acc += sc * dp + bi * x_sum;
        }
      }
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    const bfloat moe_b = bfloat(sum);
    if ((pc.flags & 8u) != 0u) {
      tape_out[col] = moe_b;
    }
    const float x0 = float(moe_b);
    const uint h_f32 = pc.hist_f32_mask & 1u;
    const float x3 = moe_read_f32(hist_in, 0ul * ulong(D) + col, h_f32);
    const float x2 = moe_read_f32(hist_in, 1ul * ulong(D) + col, h_f32);
    const float x1 = moe_read_f32(hist_in, 2ul * ulong(D) + col, h_f32);

    const uint w_f32 = pc.flags & 1u;
    const ulong wb = ulong(col) * 4ul;
    const float w3 = moe_read_f32(post_w, wb + 0ul, w_f32);
    const float w2 = moe_read_f32(post_w, wb + 1ul, w_f32);
    const float w1 = moe_read_f32(post_w, wb + 2ul, w_f32);
    const float w0 = moe_read_f32(post_w, wb + 3ul, w_f32);

    const float scale = 0.44721359549995793f;
    const float conv_acc = x0 + w3 * x3 + w2 * x2 + w1 * x1 + w0 * x0;
    const bfloat conv_val = bfloat(conv_acc * scale);
    if ((pc.flags & 2u) != 0u) {
      const uint r_f32 = (pc.flags >> 2u) & 1u;
      const float rv = moe_read_f32(res_raw, ulong(col), r_f32);
      out[col] = bfloat(rv + float(conv_val));
    } else {
      out[col] = conv_val;
    }
    hist_out[0ul * ulong(D) + col] = bfloat(x2);
    hist_out[1ul * ulong(D) + col] = bfloat(x1);
    hist_out[2ul * ulong(D) + col] = moe_b;
  }
}

// Grid: (ceil(D / 8), 1, 1), TG: (64, 1, 1).
// Native MXFP8 M=1 down_proj + weighted combine (k_lanes = 4 -> 128B full cacheline!).
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_mxfp8(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uint8_t *dn_s [[buffer(4)]],
    device bfloat *out [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 4u;
  threadgroup float slot_vals[16][8];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group_x * 8u + r_id;
  const bool valid_col = col < p.hidden;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(p.hidden) + col;
      const device uchar *w_row = dn_w + row_idx * ulong(K);
      const device uint8_t *s_row = dn_s + row_idx * ulong(n_groups);
      const device bfloat *a_row = act + ulong(slot) * K;
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_decode_fp8_e8m0(s_row[g]);
        half4 w[8];
        decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(w_row + ulong(g) * 32ul), w);
        float4 x0[4], x1[4];
        moe_load_bf16_32(a_row + (g << 5u), x0, x1);
        acc += sc * dot_mxfp8_32_regs(w, x0, x1);
      }
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    out[col] = bfloat(sum);
  }
}

// Fused M=1 MXFP8 down_proj + combine + static post_conv (k=4) + optional FP32 residual + hist_out.
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_m1_down_combine_sconv_mxfp8(
    device const bfloat *act [[buffer(0)]],
    device const int32_t *indices [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *dn_w [[buffer(3)]],
    device const uint8_t *dn_s [[buffer(4)]],
    device const uchar *post_w [[buffer(5)]],
    device const uchar *hist_in [[buffer(6)]],
    device const uchar *res_raw [[buffer(7)]],
    device bfloat *out [[buffer(8)]],
    device bfloat *hist_out [[buffer(9)]],
    device bfloat *tape_out [[buffer(10)]],
    constant Inkling2MoeParams &p [[buffer(11)]],
    constant Inkling2MoePostConvParams &pc [[buffer(12)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kLanes = 4u;
  threadgroup float slot_vals[16][8];

  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group_x * 8u + r_id;
  const uint D = p.hidden;
  const bool valid_col = col < D;

  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;

  for (uint slot = sg; slot < p.top_k; slot += 2u) {
    float acc = 0.0f;
    if (valid_col) {
      const uint expert = uint(indices[slot]);
      const ulong row_idx = ulong(expert) * ulong(D) + col;
      const device uchar *w_row = dn_w + row_idx * ulong(K);
      const device uint8_t *s_row = dn_s + row_idx * ulong(n_groups);
      const device bfloat *a_row = act + ulong(slot) * K;
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_decode_fp8_e8m0(s_row[g]);
        half4 w[8];
        decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(w_row + ulong(g) * 32ul), w);
        float4 x0[4], x1[4];
        moe_load_bf16_32(a_row + (g << 5u), x0, x1);
        acc += sc * dot_mxfp8_32_regs(w, x0, x1);
      }
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      slot_vals[slot][r_id] = float(bfloat(acc));
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && k_lane == 0u && valid_col) {
    float sum = 0.0f;
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      sum += gamma[slot] * slot_vals[slot][r_id];
    }
    const bfloat moe_b = bfloat(sum);
    if ((pc.flags & 8u) != 0u) {
      tape_out[col] = moe_b;
    }
    const float x0 = float(moe_b);
    const uint h_f32 = pc.hist_f32_mask & 1u;
    const float x3 = moe_read_f32(hist_in, 0ul * ulong(D) + col, h_f32);
    const float x2 = moe_read_f32(hist_in, 1ul * ulong(D) + col, h_f32);
    const float x1 = moe_read_f32(hist_in, 2ul * ulong(D) + col, h_f32);

    const uint w_f32 = pc.flags & 1u;
    const ulong wb = ulong(col) * 4ul;
    const float w3 = moe_read_f32(post_w, wb + 0ul, w_f32);
    const float w2 = moe_read_f32(post_w, wb + 1ul, w_f32);
    const float w1 = moe_read_f32(post_w, wb + 2ul, w_f32);
    const float w0 = moe_read_f32(post_w, wb + 3ul, w_f32);

    const float scale = 0.44721359549995793f;
    const float conv_acc = x0 + w3 * x3 + w2 * x2 + w1 * x1 + w0 * x0;
    const bfloat conv_val = bfloat(conv_acc * scale);
    if ((pc.flags & 2u) != 0u) {
      const uint r_f32 = (pc.flags >> 2u) & 1u;
      const float rv = moe_read_f32(res_raw, ulong(col), r_f32);
      out[col] = bfloat(rv + float(conv_val));
    } else {
      out[col] = conv_val;
    }
    hist_out[0ul * ulong(D) + col] = bfloat(x2);
    hist_out[1ul * ulong(D) + col] = bfloat(x1);
    hist_out[2ul * ulong(D) + col] = moe_b;
  }
}

// ============================================================================
// 2. Fast Split-K Router Projection + Grouped Indirect-Dispatch Infrastructure
// ============================================================================

struct Inkling2MoeRouterProjParamsV2 {
  uint rows;        // T
  uint dim;         // D (multiple of 4)
  uint num_experts; // E
  uint x_stride;    // row stride of x in elements
  uint x_is_f32;    // 0 = BF16, 1 = F32
  uint _pad0;
  uint _pad1;
  uint _pad2;
};

// Fast 2-SG split-K exact-FP32 router projection (`Grid = (E, ceil(T/8), 1)`, `TG = 64`).
// Saturates all 40 M5 Max cores (`128` TGs for T<=8, `256` TGs for T=16), uses pure scalar
// accumulators `a0..a7` + explicit `fma()` (ZERO dynamic `acc[16]` stack spill!).
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_router_proj_f32_v2(
    device const uchar *x_raw [[buffer(0)]],
    device const float *w_f32 [[buffer(1)]],
    device float *logits [[buffer(2)]],
    constant Inkling2MoeRouterProjParamsV2 &params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint expert = tgid.x;
  if (expert >= params.num_experts) return;
  const uint row0 = tgid.y * 8u;
  if (row0 >= params.rows) return;
  const uint n_rows = min(8u, params.rows - row0);
  const uint dim4 = params.dim >> 2u;
  const uint half_d = (dim4 + 1u) >> 1u;
  const uint i_start = (sg == 0u ? 0u : half_d) + lane;
  const uint i_end = (sg == 0u) ? half_d : dim4;
  const device float4 *w4 = reinterpret_cast<device const float4 *>(
      w_f32 + ulong(expert) * ulong(params.dim));
  const ulong x_stride = ulong(params.x_stride);

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

#define ROUTER_V2_ACC_BF16(R, ACC) \
  { \
    const float4 xv = float4(*reinterpret_cast<device const bfloat4 *>(xb + ulong(R) * x_stride + col)); \
    (ACC) = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, (ACC))))); \
  }

#define ROUTER_V2_ACC_F32(R, ACC) \
  { \
    const float4 xv = *reinterpret_cast<device const float4 *>(xf + ulong(R) * x_stride + col); \
    (ACC) = fma(wv.x, xv.x, fma(wv.y, xv.y, fma(wv.z, xv.z, fma(wv.w, xv.w, (ACC))))); \
  }

  if (params.x_is_f32 == 0u) {
    const device bfloat *xb =
        reinterpret_cast<device const bfloat *>(x_raw) + ulong(row0) * x_stride;
    if (n_rows == 8u) {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_BF16(0u, a0);
        ROUTER_V2_ACC_BF16(1u, a1);
        ROUTER_V2_ACC_BF16(2u, a2);
        ROUTER_V2_ACC_BF16(3u, a3);
        ROUTER_V2_ACC_BF16(4u, a4);
        ROUTER_V2_ACC_BF16(5u, a5);
        ROUTER_V2_ACC_BF16(6u, a6);
        ROUTER_V2_ACC_BF16(7u, a7);
      }
    } else if (n_rows == 1u) {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_BF16(0u, a0);
      }
    } else {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_BF16(0u, a0);
        ROUTER_V2_ACC_BF16(1u, a1);
        if (n_rows > 2u) ROUTER_V2_ACC_BF16(2u, a2);
        if (n_rows > 3u) ROUTER_V2_ACC_BF16(3u, a3);
        if (n_rows > 4u) ROUTER_V2_ACC_BF16(4u, a4);
        if (n_rows > 5u) ROUTER_V2_ACC_BF16(5u, a5);
        if (n_rows > 6u) ROUTER_V2_ACC_BF16(6u, a6);
      }
    }
  } else {
    const device float *xf =
        reinterpret_cast<device const float *>(x_raw) + ulong(row0) * x_stride;
    if (n_rows == 8u) {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_F32(0u, a0);
        ROUTER_V2_ACC_F32(1u, a1);
        ROUTER_V2_ACC_F32(2u, a2);
        ROUTER_V2_ACC_F32(3u, a3);
        ROUTER_V2_ACC_F32(4u, a4);
        ROUTER_V2_ACC_F32(5u, a5);
        ROUTER_V2_ACC_F32(6u, a6);
        ROUTER_V2_ACC_F32(7u, a7);
      }
    } else if (n_rows == 1u) {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_F32(0u, a0);
      }
    } else {
      for (uint i = i_start; i < i_end; i += 32u) {
        const float4 wv = w4[i];
        const ulong col = ulong(i << 2u);
        ROUTER_V2_ACC_F32(0u, a0);
        ROUTER_V2_ACC_F32(1u, a1);
        if (n_rows > 2u) ROUTER_V2_ACC_F32(2u, a2);
        if (n_rows > 3u) ROUTER_V2_ACC_F32(3u, a3);
        if (n_rows > 4u) ROUTER_V2_ACC_F32(4u, a4);
        if (n_rows > 5u) ROUTER_V2_ACC_F32(5u, a5);
        if (n_rows > 6u) ROUTER_V2_ACC_F32(6u, a6);
      }
    }
  }

#undef ROUTER_V2_ACC_BF16
#undef ROUTER_V2_ACC_F32

  threadgroup float part[2][8];
  const float s0 = simd_sum(a0);
  if (lane == 0u) part[sg][0] = s0;
  if (n_rows > 1u) { const float s1 = simd_sum(a1); if (lane == 0u) part[sg][1] = s1; }
  if (n_rows > 2u) { const float s2 = simd_sum(a2); if (lane == 0u) part[sg][2] = s2; }
  if (n_rows > 3u) { const float s3 = simd_sum(a3); if (lane == 0u) part[sg][3] = s3; }
  if (n_rows > 4u) { const float s4 = simd_sum(a4); if (lane == 0u) part[sg][4] = s4; }
  if (n_rows > 5u) { const float s5 = simd_sum(a5); if (lane == 0u) part[sg][5] = s5; }
  if (n_rows > 6u) { const float s6 = simd_sum(a6); if (lane == 0u) part[sg][6] = s6; }
  if (n_rows > 7u) { const float s7 = simd_sum(a7); if (lane == 0u) part[sg][7] = s7; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < n_rows) {
    logits[ulong(row0 + lane) * ulong(params.num_experts) + expert] =
        part[0][lane] + part[1][lane];
  }
}

// Shared zero-atomic tile-table + LPT/SIMD/NAX bucket + deterministic scatter + indirect grid
// emission between `inkling2_moe_group` and `inkling2_moe_route_group_small`.
template <bool AlwaysTgSel>
inline void inkling2_moe_emit_tiles_and_grids(
    device const int32_t *selected,
    bool use_tg_sel,
    uint my_cnt,
    threadgroup const uint16_t (&tg_sel)[512],
    threadgroup uint (&sg_sum_t)[8],
    threadgroup uint (&sg_sum_a)[8],
    threadgroup uint (&sg_sum_b)[8],
    threadgroup uint (&sg_totals)[3],
    device Inkling2MoeTile *tiles,
    device Inkling2MoeTileCount *tile_count,
    device uint *routes,
    device uint *inverse,
    device uint *tile_lists,
    uint rows,
    uint hidden,
    uint intermediate,
    uint experts,
    uint top_k,
    uint tile_rows,
    uint col_cutoff,
    uint max_tiles,
    uint flags,
    uint tid,
    uint lane,
    uint sg) {
  const bool unified_m16 = (flags & 256u) != 0u;
  const uint my_tiles = (my_cnt + tile_rows - 1u) / tile_rows;
  uint my_a = 0u;
  uint my_b = 0u;
  if (unified_m16) {
    // LPT (Longest Processing Time First): heavy tiles (`rows >= 4`) before light (`rows <= 3`).
    if (my_tiles > 0u) {
      const uint last_live = my_cnt - (my_tiles - 1u) * tile_rows;
      my_b = (last_live <= 3u) ? 1u : 0u; // light count
      my_a = my_tiles - my_b;             // heavy count
    }
  } else {
    // Decide SIMD vs NAX per expert (not per tile) so multi-tile experts never split.
    if (my_cnt <= col_cutoff) {
      my_a = my_tiles;
    } else {
      my_b = my_tiles;
    }
  }

  uint t_off = simd_prefix_exclusive_sum(my_tiles);
  uint a_off = simd_prefix_exclusive_sum(my_a);
  uint b_off = simd_prefix_exclusive_sum(my_b);
  if (lane == 31u) {
    sg_sum_t[sg] = t_off + my_tiles;
    sg_sum_a[sg] = a_off + my_a;
    sg_sum_b[sg] = b_off + my_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint vt = (lane < 8u) ? sg_sum_t[lane] : 0u;
    const uint va = (lane < 8u) ? sg_sum_a[lane] : 0u;
    const uint vb = (lane < 8u) ? sg_sum_b[lane] : 0u;
    const uint pt = simd_prefix_exclusive_sum(vt);
    const uint pa = simd_prefix_exclusive_sum(va);
    const uint pb = simd_prefix_exclusive_sum(vb);
    if (lane < 8u) {
      sg_sum_t[lane] = pt;
      sg_sum_a[lane] = pa;
      sg_sum_b[lane] = pb;
    }
    if (lane == 7u) {
      sg_totals[0] = pt + vt;
      sg_totals[1] = pa + va;
      sg_totals[2] = pb + vb;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  t_off += sg_sum_t[sg];
  a_off += sg_sum_a[sg];
  b_off += sg_sum_b[sg];

  const uint live_tiles = sg_totals[0];
  const uint total_a = sg_totals[1];
  const uint total_b = sg_totals[2];

  if (tid < experts && my_tiles > 0u) {
    for (uint t = 0u; t < my_tiles; ++t) {
      const uint tile_idx = t_off + t;
      const uint live = min(tile_rows, my_cnt - t * tile_rows);
      tiles[tile_idx] = {tid, live};
    }
    if (unified_m16) {
      for (uint t = 0u; t < my_a; ++t) {
        tile_lists[a_off + t] = t_off + t;
      }
      if (my_b != 0u) {
        tile_lists[total_a + b_off] = t_off + my_tiles - 1u;
      }
    } else if (my_cnt <= col_cutoff) {
      for (uint t = 0u; t < my_tiles; ++t) {
        tile_lists[a_off + t] = t_off + t;
      }
    } else {
      for (uint t = 0u; t < my_tiles; ++t) {
        tile_lists[max_tiles + b_off + t] = t_off + t;
      }
    }

    const uint last = t_off + my_tiles - 1u;
    const uint live = my_cnt - (my_tiles - 1u) * tile_rows;
    const uint pad_end = last * tile_rows + moe_matmul_rows(live, tile_rows);
    for (uint r = t_off * tile_rows + my_cnt; r < pad_end; ++r) {
      routes[r] = ~0u;
    }

    // 100% deterministic in-order route scatter per expert (zero atomics!).
    // Store token index directly in `routes[pos]` so downstream gather/direct-gather needs no udiv.
    const uint total_routes = rows * top_k;
    const bool k_is_8 = (top_k == 8u);
    uint slot = 0u;
    const uint base_pos = t_off * tile_rows;
    if constexpr (AlwaysTgSel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = base_pos + slot;
          routes[pos] = k_is_8 ? (r >> 3u) : (r / top_k);
          inverse[r] = pos;
          ++slot;
        }
      }
    } else if (use_tg_sel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = base_pos + slot;
          routes[pos] = k_is_8 ? (r >> 3u) : (r / top_k);
          inverse[r] = pos;
          ++slot;
        }
      }
    } else {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(selected[r]) == tid) {
          const uint pos = base_pos + slot;
          routes[pos] = k_is_8 ? (r >> 3u) : (r / top_k);
          inverse[r] = pos;
          ++slot;
        }
      }
    }
  }

  if (tid == 0u) {
    tile_count->total_tiles = live_tiles;
    tile_count->gather_grid[0] = live_tiles;
    tile_count->gather_grid[1] = (hidden + 255u) / 256u;
    tile_count->gather_grid[2] = 1u;

    if (unified_m16) {
      tile_count->simd_tiles = live_tiles;
      tile_count->nax_tiles = 0u;

      tile_count->simd_gu_grid[0] = live_tiles > 0u ? (intermediate / 16u) : 0u;
      tile_count->simd_gu_grid[1] = live_tiles;
      tile_count->simd_gu_grid[2] = 1u;

      tile_count->simd_dn_grid[0] = live_tiles > 0u ? (hidden / 16u) : 0u;
      tile_count->simd_dn_grid[1] = live_tiles;
      tile_count->simd_dn_grid[2] = 1u;

      tile_count->nax_gu_grid[0] = 0u;
      tile_count->nax_gu_grid[1] = 0u;
      tile_count->nax_gu_grid[2] = 1u;

      tile_count->nax_dn_grid[0] = 0u;
      tile_count->nax_dn_grid[1] = 0u;
      tile_count->nax_dn_grid[2] = 1u;
    } else {
      const uint s_tiles = total_a;
      const uint n_tiles = total_b;
      const bool gu_8col = (flags & 1u) != 0u;
      const bool dn_16col = (flags & 64u) != 0u;
      const bool nax_gu_16col = (flags & 512u) != 0u;
      const bool nax_dn_16col = (flags & 1024u) != 0u;

      tile_count->simd_tiles = s_tiles;
      tile_count->nax_tiles = n_tiles;

      const uint simd_gu_x = gu_8col ? (intermediate / 8u) : (intermediate / 4u);
      const uint simd_dn_x = dn_16col ? (hidden / 16u) : (hidden / 8u);
      tile_count->simd_gu_grid[0] = s_tiles > 0u ? simd_gu_x : 0u;
      tile_count->simd_gu_grid[1] = s_tiles;
      tile_count->simd_gu_grid[2] = 1u;

      tile_count->simd_dn_grid[0] = s_tiles > 0u ? simd_dn_x : 0u;
      tile_count->simd_dn_grid[1] = s_tiles;
      tile_count->simd_dn_grid[2] = 1u;

      const uint nax_gu_x = nax_gu_16col ? (intermediate / 16u) : (intermediate / 32u);
      const uint nax_dn_x = nax_dn_16col ? (hidden / 16u) : (hidden / 64u);
      tile_count->nax_gu_grid[0] = n_tiles > 0u ? nax_gu_x : 0u;
      tile_count->nax_gu_grid[1] = n_tiles;
      tile_count->nax_gu_grid[2] = 1u;

      tile_count->nax_dn_grid[0] = n_tiles > 0u ? nax_dn_x : 0u;
      tile_count->nax_dn_grid[1] = n_tiles;
      tile_count->nax_dn_grid[2] = 1u;
    }
  }
}

// Single-threadgroup GPU histogram + zero-atomic prefix sum + tile table + route scatter +
// LPT/SIMD/NAX indirect dispatch grids. Zero host sync!
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_moe_group(
    device const int32_t *selected [[buffer(0)]],
    device Inkling2MoeTile *tiles [[buffer(1)]],
    device Inkling2MoeTileCount *tile_count [[buffer(2)]],
    device uint *routes [[buffer(3)]],
    device uint *inverse [[buffer(4)]],
    device uint *tile_lists [[buffer(5)]],
    constant Inkling2MoeParams &p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[256];
  threadgroup uint16_t tg_sel[512];
  threadgroup uint sg_sum_t[8];
  threadgroup uint sg_sum_a[8];
  threadgroup uint sg_sum_b[8];
  threadgroup uint sg_totals[3];

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool use_tg_sel = total_routes <= 512u;
  for (uint r = tid; r < total_routes; r += 256u) {
    const uint e = uint(selected[r]);
    if (use_tg_sel) {
      tg_sel[r] = uint16_t(e);
    }
    if (e < p.experts) {
      atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint my_cnt =
      tid < p.experts ? atomic_load_explicit(counts + tid, memory_order_relaxed) : 0u;
  inkling2_moe_emit_tiles_and_grids<false>(
      selected, use_tg_sel, my_cnt, tg_sel,
      sg_sum_t, sg_sum_a, sg_sum_b, sg_totals,
      tiles, tile_count, routes, inverse, tile_lists,
      p.rows, p.hidden, p.intermediate, p.experts, p.top_k, p.tile_rows,
      p.col_cutoff, p.max_tiles, p.flags, tid, lane, sg);
}

// Single-threadgroup ZERO-ATOMIC fused `route + group` for T <= 32 (T*K <= 512, E <= 256).
// 8 SGs (256 threads) compute exact top-K sigmoid+bias routing for rows t = sg, sg+8, ...
// in pure registers (for E <= 128, zero stack spill, exact smaller-expert-id tie-break) with
// parallel lane<K writes to `out_gamma` + `tg_sel[512]`, then zero-atomic per-expert count,
// prefix sum, LPT/SIMD/NAX tile emission, deterministic route scatter, and indirect grids!
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_moe_route_group_small(
    device const uchar *logits_raw [[buffer(0)]],
    device const uchar *bias_raw [[buffer(1)]],
    device const uchar *down_scale_raw [[buffer(2)]],
    device float *out_gamma [[buffer(3)]],
    device Inkling2MoeTile *tiles [[buffer(4)]],
    device Inkling2MoeTileCount *tile_count [[buffer(5)]],
    device uint *routes [[buffer(6)]],
    device uint *inverse [[buffer(7)]],
    device uint *tile_lists [[buffer(8)]],
    constant Inkling2MoeRouteGroupParams &rp [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint16_t tg_sel[512];
  threadgroup uint sg_sum_t[8];
  threadgroup uint sg_sum_a[8];
  threadgroup uint sg_sum_b[8];
  threadgroup uint sg_totals[3];

  const uint E = rp.experts;
  const uint K = rp.top_k;
  const uint T = rp.rows;
  const uint logits_f32 = (rp.flags >> 1u) & 1u;
  const bool has_bias = ((rp.flags >> 2u) & 1u) != 0u;
  const uint bias_f32 = (rp.flags >> 3u) & 1u;
  const bool has_down_scale = ((rp.flags >> 4u) & 1u) != 0u;
  const uint ds_f32 = (rp.flags >> 5u) & 1u;

  if (E <= 128u) {
    // Register-resident 4-scalar fast path (ZERO local array spill!).
    for (uint row = sg; row < T; row += 8u) {
      const ulong row_base = ulong(row) * ulong(rp.logits_stride);
      const uint e0 = lane;
      const uint e1 = lane + 32u;
      const uint e2 = lane + 64u;
      const uint e3 = lane + 96u;

      float s0 = -INFINITY, s1 = -INFINITY, s2 = -INFINITY, s3 = -INFINITY;
      float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
      uint id0 = 0xFFFFFFFFu, id1 = 0xFFFFFFFFu, id2 = 0xFFFFFFFFu, id3 = 0xFFFFFFFFu;

      if (e0 < E) {
        const float lv = moe_read_f32(logits_raw, row_base + e0, logits_f32);
        p0 = 1.0f / (1.0f + exp(-lv));
        s0 = has_bias ? (p0 + moe_read_f32(bias_raw, ulong(e0), bias_f32)) : p0;
        id0 = e0;
      }
      if (e1 < E) {
        const float lv = moe_read_f32(logits_raw, row_base + e1, logits_f32);
        p1 = 1.0f / (1.0f + exp(-lv));
        s1 = has_bias ? (p1 + moe_read_f32(bias_raw, ulong(e1), bias_f32)) : p1;
        id1 = e1;
      }
      if (e2 < E) {
        const float lv = moe_read_f32(logits_raw, row_base + e2, logits_f32);
        p2 = 1.0f / (1.0f + exp(-lv));
        s2 = has_bias ? (p2 + moe_read_f32(bias_raw, ulong(e2), bias_f32)) : p2;
        id2 = e2;
      }
      if (e3 < E) {
        const float lv = moe_read_f32(logits_raw, row_base + e3, logits_f32);
        p3 = 1.0f / (1.0f + exp(-lv));
        s3 = has_bias ? (p3 + moe_read_f32(bias_raw, ulong(e3), bias_f32)) : p3;
        id3 = e3;
      }

      uint my_e = 0u;
      float my_p = 0.0f;
      float sum_p = 0.0f;
      for (uint k = 0u; k < K; ++k) {
        float best_s = s0;
        float best_p = p0;
        uint best_e = id0;
        if (id1 != 0xFFFFFFFFu &&
            (best_e == 0xFFFFFFFFu || s1 > best_s || (s1 == best_s && id1 < best_e))) {
          best_s = s1; best_p = p1; best_e = id1;
        }
        if (id2 != 0xFFFFFFFFu &&
            (best_e == 0xFFFFFFFFu || s2 > best_s || (s2 == best_s && id2 < best_e))) {
          best_s = s2; best_p = p2; best_e = id2;
        }
        if (id3 != 0xFFFFFFFFu &&
            (best_e == 0xFFFFFFFFu || s3 > best_s || (s3 == best_s && id3 < best_e))) {
          best_s = s3; best_p = p3; best_e = id3;
        }

        // 5-step butterfly simdgroup reduction with exact smaller-expert-id tie-break.
        #pragma unroll
        for (ushort off = 16; off >= 1; off >>= 1) {
          const float os = simd_shuffle_xor(best_s, off);
          const float op = simd_shuffle_xor(best_p, off);
          const uint oe = simd_shuffle_xor(best_e, off);
          if (oe != 0xFFFFFFFFu &&
              (best_e == 0xFFFFFFFFu || os > best_s || (os == best_s && oe < best_e))) {
            best_s = os; best_p = op; best_e = oe;
          }
        }

        if (id0 == best_e) {
          id0 = 0xFFFFFFFFu;
          s0 = -INFINITY;
        } else if (id1 == best_e) {
          id1 = 0xFFFFFFFFu;
          s1 = -INFINITY;
        } else if (id2 == best_e) {
          id2 = 0xFFFFFFFFu;
          s2 = -INFINITY;
        } else if (id3 == best_e) {
          id3 = 0xFFFFFFFFu;
          s3 = -INFINITY;
        }

        if (lane == k) {
          my_e = best_e;
          my_p = best_p;
        }
        sum_p += best_p;
      }

      if (lane < K) {
        const uint rbase = row * K;
        const float denom = sum_p + 1e-20f;
        float w = (my_p / denom) * rp.route_scale;
        if (has_down_scale) {
          w *= moe_read_f32(down_scale_raw, ulong(my_e), ds_f32);
        }
        out_gamma[rbase + lane] = w;
        tg_sel[rbase + lane] = uint16_t(my_e);
      }
    }
  } else {
    // Safe fallback for 128 < E <= 256.
    for (uint row = sg; row < T; row += 8u) {
      const ulong row_base = ulong(row) * ulong(rp.logits_stride);
      const uint out_base = row * K;
      moe_sigmoid_bias_topk_row<8u, true>(
          logits_raw, row_base, bias_raw, down_scale_raw,
          E, K, rp.route_scale, logits_f32, has_bias, bias_f32,
          has_down_scale, ds_f32, lane,
          [&](uint k, int32_t eid_i, float w) {
            out_gamma[out_base + k] = w;
            tg_sel[out_base + k] = uint16_t(uint(eid_i));
          });
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Zero-atomic per-expert route count (1 thread per expert scanning threadgroup `tg_sel`).
  const uint total_routes = T * K;
  uint my_cnt = 0u;
  if (tid < E) {
    for (uint r = 0u; r < total_routes; ++r) {
      if (uint(tg_sel[r]) == tid) {
        ++my_cnt;
      }
    }
  }

  inkling2_moe_emit_tiles_and_grids<true>(
      nullptr, true, my_cnt, tg_sel,
      sg_sum_t, sg_sum_a, sg_sum_b, sg_totals,
      tiles, tile_count, routes, inverse, tile_lists,
      T, rp.hidden, rp.intermediate, E, K, rp.tile_rows,
      rp.col_cutoff, rp.max_tiles, rp.flags, tid, lane, sg);
}

// Indirectly dispatched 128-bit vectorized gather into grouped tile layout.
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_moe_gather(
    device const bfloat *x [[buffer(0)]],
    device const uint *routes [[buffer(1)]],
    device const Inkling2MoeTile *tiles [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device bfloat *out [[buffer(4)]],
    constant Inkling2MoeParams &p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (group.x >= count->total_tiles) return;
  const uint live = tiles[group.x].rows;
  // Always zero-pad up to the NAX tile height so multi-tile tail tiles routed to NAX see clean zeros.
  const uint rows = moe_matmul_rows(live, p.tile_rows);
  const uint col = group.y * 256u + (tid & 31u) * 8u;
  if (col >= p.hidden) return;
  for (uint i = tid >> 5u; i < rows; i += 8u) {
    const uint dst_row = group.x * p.tile_rows + i;
    const uint tok = routes[dst_row];
    *reinterpret_cast<device uint4 *>(out + ulong(dst_row) * p.hidden + col) =
        tok == ~0u
            ? uint4(0u)
            : *reinterpret_cast<device const uint4 *>(
                  x + ulong(tok) * p.hidden + col);
  }
}

// ============================================================================
// 3. Coalesced SIMD Multi-Row Kernels (1..8 rows/expert)
//    - Direct-gather from L1-resident `x` via `routes` (zero udiv, 32B tg_rx smem)
//    - 0-ULP branchless half4 ALU FP4 decode, single x-load for ALL n_rows=1..8
//    - Hoisted weight loads + parallel 4x uint4 activation loads for Q8_0 & MXFP8
//    - Exact same FP32 reduction order as M=1 -> 0-ULP bit-exact M=1..32!
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_gate_up_situ_nvfp4(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uchar *gu_w [[buffer(5)]],
    device const uint8_t *gu_s [[buffer(6)]],
    device const float *gu_outer [[buffer(7)]],
    device bfloat *hidden [[buffer(8)]],
    constant Inkling2MoeParams &p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const bool direct_gather = (p.flags & 16u) != 0u;

  threadgroup uint tg_rx[8];
  if (n_rows > 1u) {
    const uint tid = sg * 32u + lane;
    if (tid < n_rows) {
      tg_rx[tid] = direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr uint kLanes = 16u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 4u; // 0..1
  const uint col = group.x * 4u + sg * 2u + r_id;
  if (col >= I) return;

  const uint N2 = I * 2u;
  const uint n_groups = K >> 4u;
  const ulong row_w_stride = ulong(K >> 1u);
  const ulong row_s_stride = ulong(n_groups);
  const ulong exp_row_base = ulong(t.expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (I + col);

  const device uint2 *gw_u2 = reinterpret_cast<device const uint2 *>(
      gu_w + (exp_row_base + g_row) * row_w_stride);
  const device uint8_t *gs_row = gu_s + (exp_row_base + g_row) * row_s_stride;
  const device uint2 *uw_u2 = reinterpret_cast<device const uint2 *>(
      gu_w + (exp_row_base + u_row) * row_w_stride);
  const device uint8_t *us_row = gu_s + (exp_row_base + u_row) * row_s_stride;

  const ulong out_tile_base = ulong(tile_row_base) * I;
  const float outer_s = (p.flags & 2u) ? gu_outer[t.expert] : 1.0f;
  const bool round_bf16 = (p.flags & 8u) != 0u;

  if (n_rows == 1u) {
    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device bfloat *xp0 = x + ulong(rx0) * K;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      float4 xv[4];
      load_bf16_16(xp0 + (g << 4u), xv);

      half4 wv[4];
      decode_nvfp4_16_half_unscaled(gw_u2[g], wv);
      acc_g += inkling2_decode_fp8_e4m3_x16384(gs_row[g]) * dot_4x4_half(wv, xv);

      decode_nvfp4_16_half_unscaled(uw_u2[g], wv);
      acc_u += inkling2_decode_fp8_e4m3_x16384(us_row[g]) * dot_4x4_half(wv, xv);
    }
    acc_g = moe_reduce_k_lanes<16>(acc_g);
    acc_u = moe_reduce_k_lanes<16>(acc_u);
    if (k_lane == 0u) {
      hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
          acc_g, acc_u, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
    }
    return;
  }

#define NVFP4_GU_ROW_UNCOND(IDX, AG, AU) \
  { \
    float4 xv[4]; \
    load_bf16_16(x + ulong(tg_rx[(IDX)]) * K + k0, xv); \
    (AG) += gs * dot_4x4_half(wg, xv); \
    (AU) += us * dot_4x4_half(wu, xv); \
  }

#define NVFP4_GU_ROW(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    NVFP4_GU_ROW_UNCOND((IDX), (AG), (AU)); \
  }

#define NVFP4_GU_STORE(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    const float g_sum = moe_reduce_k_lanes<16>((AG)); \
    const float u_sum = moe_reduce_k_lanes<16>((AU)); \
    if (k_lane == 0u) { \
      hidden[out_tile_base + ulong(IDX) * I + col] = inkling2_moe_situ_epilogue( \
          g_sum, u_sum, outer_s, p.gate_softcap, p.up_softcap, round_bf16); \
    } \
  }

  if (n_rows <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_decode_fp8_e4m3_x16384(gs_row[g]);
      const float us = inkling2_decode_fp8_e4m3_x16384(us_row[g]);
      half4 wg[4], wu[4];
      decode_nvfp4_16_half_unscaled(gw_u2[g], wg);
      decode_nvfp4_16_half_unscaled(uw_u2[g], wu);
      const uint k0 = g << 4u;
      NVFP4_GU_ROW_UNCOND(0u, ag0, au0);
      NVFP4_GU_ROW_UNCOND(1u, ag1, au1);
      NVFP4_GU_ROW(2u, ag2, au2);
      NVFP4_GU_ROW(3u, ag3, au3);
    }
    NVFP4_GU_STORE(0u, ag0, au0);
    NVFP4_GU_STORE(1u, ag1, au1);
    NVFP4_GU_STORE(2u, ag2, au2);
    NVFP4_GU_STORE(3u, ag3, au3);
    return;
  }

  // 5..8 rows: half4 wg[4]+wu[4] = only 16 regs total -> single x-load per row & 0 alloca!
  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const float gs = inkling2_decode_fp8_e4m3_x16384(gs_row[g]);
    const float us = inkling2_decode_fp8_e4m3_x16384(us_row[g]);
    half4 wg[4], wu[4];
    decode_nvfp4_16_half_unscaled(gw_u2[g], wg);
    decode_nvfp4_16_half_unscaled(uw_u2[g], wu);
    const uint k0 = g << 4u;
    NVFP4_GU_ROW_UNCOND(0u, ag0, au0);
    NVFP4_GU_ROW_UNCOND(1u, ag1, au1);
    NVFP4_GU_ROW_UNCOND(2u, ag2, au2);
    NVFP4_GU_ROW_UNCOND(3u, ag3, au3);
    NVFP4_GU_ROW_UNCOND(4u, ag4, au4);
    NVFP4_GU_ROW(5u, ag5, au5);
    NVFP4_GU_ROW(6u, ag6, au6);
    NVFP4_GU_ROW(7u, ag7, au7);
  }
  NVFP4_GU_STORE(0u, ag0, au0);
  NVFP4_GU_STORE(1u, ag1, au1);
  NVFP4_GU_STORE(2u, ag2, au2);
  NVFP4_GU_STORE(3u, ag3, au3);
  NVFP4_GU_STORE(4u, ag4, au4);
  NVFP4_GU_STORE(5u, ag5, au5);
  NVFP4_GU_STORE(6u, ag6, au6);
  NVFP4_GU_STORE(7u, ag7, au7);
#undef NVFP4_GU_ROW_UNCOND
#undef NVFP4_GU_ROW
#undef NVFP4_GU_STORE
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_gate_up_situ_q8(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uchar *gu_w [[buffer(5)]],
    device const uchar *gu_s [[buffer(6)]],
    device const uchar *gu_b [[buffer(7)]],
    device bfloat *hidden [[buffer(8)]],
    constant Inkling2MoeParams &p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const bool direct_gather = (p.flags & 16u) != 0u;

  threadgroup uint tg_rx[8];
  if (n_rows > 1u) {
    const uint tid = sg * 32u + lane;
    if (tid < n_rows) {
      tg_rx[tid] = direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr uint kLanes = 8u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= I) return;

  const uint N2 = I * 2u;
  const uint n_groups = K >> 5u;
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool round_bf16 = (p.flags & 8u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;
  const ulong exp_row_base = ulong(t.expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (I + col);

  const device uint4 *gw_u4 = reinterpret_cast<device const uint4 *>(
      gu_w + (exp_row_base + g_row) * ulong(K));
  const ulong gs_base = (exp_row_base + g_row) * ulong(n_groups);
  const device uint4 *uw_u4 = reinterpret_cast<device const uint4 *>(
      gu_w + (exp_row_base + u_row) * ulong(K));
  const ulong us_base = (exp_row_base + u_row) * ulong(n_groups);

  const ulong out_tile_base = ulong(tile_row_base) * I;

  if (n_rows == 1u) {
    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device bfloat *xp0 = x + ulong(rx0) * K;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    if (sym_q8) {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float gs = inkling2_read_f16_scale(gu_s, gs_base + g);
        const float us = inkling2_read_f16_scale(gu_s, us_base + g);
        const uint4 gp0 = gw_u4[g * 2u];
        const uint4 gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u];
        const uint4 up1 = uw_u4[g * 2u + 1u];
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp0 + (g << 5u), x0, x1);
        float gd = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, gp0, x0), gp1, x1);
        float ud = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, up0, x0), up1, x1);
        acc_g += gs * gd;
        acc_u += us * ud;
      }
    } else {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float gs = inkling2_read_sidecar(gu_s, gs_base + g, sidecar_f32);
        const float gb = inkling2_read_sidecar(gu_b, gs_base + g, sidecar_f32);
        const float us = inkling2_read_sidecar(gu_s, us_base + g, sidecar_f32);
        const float ub = inkling2_read_sidecar(gu_b, us_base + g, sidecar_f32);
        const uint4 gp0 = gw_u4[g * 2u];
        const uint4 gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u];
        const uint4 up1 = uw_u4[g * 2u + 1u];
        float4 x0[4], x1[4];
        moe_load_bf16_32(xp0 + (g << 5u), x0, x1);
        const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
        const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        const float gd = dot_q8_16_accum(dot_q8_16_accum(0.0f, gp0, x0), gp1, x1);
        const float ud = dot_q8_16_accum(dot_q8_16_accum(0.0f, up0, x0), up1, x1);
        acc_g += gs * gd + gb * x_sum;
        acc_u += us * ud + ub * x_sum;
      }
    }
    acc_g = moe_reduce_k_lanes<8>(acc_g);
    acc_u = moe_reduce_k_lanes<8>(acc_u);
    if (k_lane == 0u) {
      hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
          acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
    }
    return;
  }

#define Q8_GU_ROW_SYM(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x + ulong(tg_rx[(IDX)]) * K + k0, x0, x1); \
    const float gd = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, gp0, x0), gp1, x1); \
    const float ud = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, up0, x0), up1, x1); \
    (AG) += gs * gd; \
    (AU) += us * ud; \
  }

#define Q8_GU_ROW_AFF(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x + ulong(tg_rx[(IDX)]) * K + k0, x0, x1); \
    const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1); \
    const float x_sum = (s4.x + s4.y) + (s4.z + s4.w); \
    const float gd = dot_q8_16_accum(dot_q8_16_accum(0.0f, gp0, x0), gp1, x1); \
    const float ud = dot_q8_16_accum(dot_q8_16_accum(0.0f, up0, x0), up1, x1); \
    (AG) += gs * gd + gb * x_sum; \
    (AU) += us * ud + ub * x_sum; \
  }

#define Q8_GU_STORE(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    const float g_sum = moe_reduce_k_lanes<8>((AG)); \
    const float u_sum = moe_reduce_k_lanes<8>((AU)); \
    if (k_lane == 0u) { \
      hidden[out_tile_base + ulong(IDX) * I + col] = inkling2_moe_situ_epilogue( \
          g_sum, u_sum, 1.0f, p.gate_softcap, p.up_softcap, round_bf16); \
    } \
  }

  // Hoisted weight loads (`gp0, gp1, up0, up1`) + parallel 4x uint4 activation loads + 0 alloca!
  if (n_rows <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    if (sym_q8) {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float gs = inkling2_read_f16_scale(gu_s, gs_base + g);
        const float us = inkling2_read_f16_scale(gu_s, us_base + g);
        const uint4 gp0 = gw_u4[g * 2u];
        const uint4 gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u];
        const uint4 up1 = uw_u4[g * 2u + 1u];
        const uint k0 = g << 5u;
        Q8_GU_ROW_SYM(0u, ag0, au0);
        Q8_GU_ROW_SYM(1u, ag1, au1);
        Q8_GU_ROW_SYM(2u, ag2, au2);
        Q8_GU_ROW_SYM(3u, ag3, au3);
      }
    } else {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float gs = inkling2_read_sidecar(gu_s, gs_base + g, sidecar_f32);
        const float gb = inkling2_read_sidecar(gu_b, gs_base + g, sidecar_f32);
        const float us = inkling2_read_sidecar(gu_s, us_base + g, sidecar_f32);
        const float ub = inkling2_read_sidecar(gu_b, us_base + g, sidecar_f32);
        const uint4 gp0 = gw_u4[g * 2u];
        const uint4 gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u];
        const uint4 up1 = uw_u4[g * 2u + 1u];
        const uint k0 = g << 5u;
        Q8_GU_ROW_AFF(0u, ag0, au0);
        Q8_GU_ROW_AFF(1u, ag1, au1);
        Q8_GU_ROW_AFF(2u, ag2, au2);
        Q8_GU_ROW_AFF(3u, ag3, au3);
      }
    }
    Q8_GU_STORE(0u, ag0, au0);
    Q8_GU_STORE(1u, ag1, au1);
    Q8_GU_STORE(2u, ag2, au2);
    Q8_GU_STORE(3u, ag3, au3);
    return;
  }

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
  if (sym_q8) {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_read_f16_scale(gu_s, gs_base + g);
      const float us = inkling2_read_f16_scale(gu_s, us_base + g);
      const uint4 gp0 = gw_u4[g * 2u];
      const uint4 gp1 = gw_u4[g * 2u + 1u];
      const uint4 up0 = uw_u4[g * 2u];
      const uint4 up1 = uw_u4[g * 2u + 1u];
      const uint k0 = g << 5u;
      Q8_GU_ROW_SYM(0u, ag0, au0);
      Q8_GU_ROW_SYM(1u, ag1, au1);
      Q8_GU_ROW_SYM(2u, ag2, au2);
      Q8_GU_ROW_SYM(3u, ag3, au3);
      Q8_GU_ROW_SYM(4u, ag4, au4);
      Q8_GU_ROW_SYM(5u, ag5, au5);
      Q8_GU_ROW_SYM(6u, ag6, au6);
      Q8_GU_ROW_SYM(7u, ag7, au7);
    }
  } else {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_read_sidecar(gu_s, gs_base + g, sidecar_f32);
      const float gb = inkling2_read_sidecar(gu_b, gs_base + g, sidecar_f32);
      const float us = inkling2_read_sidecar(gu_s, us_base + g, sidecar_f32);
      const float ub = inkling2_read_sidecar(gu_b, us_base + g, sidecar_f32);
      const uint4 gp0 = gw_u4[g * 2u];
      const uint4 gp1 = gw_u4[g * 2u + 1u];
      const uint4 up0 = uw_u4[g * 2u];
      const uint4 up1 = uw_u4[g * 2u + 1u];
      const uint k0 = g << 5u;
      Q8_GU_ROW_AFF(0u, ag0, au0);
      Q8_GU_ROW_AFF(1u, ag1, au1);
      Q8_GU_ROW_AFF(2u, ag2, au2);
      Q8_GU_ROW_AFF(3u, ag3, au3);
      Q8_GU_ROW_AFF(4u, ag4, au4);
      Q8_GU_ROW_AFF(5u, ag5, au5);
      Q8_GU_ROW_AFF(6u, ag6, au6);
      Q8_GU_ROW_AFF(7u, ag7, au7);
    }
  }
  Q8_GU_STORE(0u, ag0, au0);
  Q8_GU_STORE(1u, ag1, au1);
  Q8_GU_STORE(2u, ag2, au2);
  Q8_GU_STORE(3u, ag3, au3);
  Q8_GU_STORE(4u, ag4, au4);
  Q8_GU_STORE(5u, ag5, au5);
  Q8_GU_STORE(6u, ag6, au6);
  Q8_GU_STORE(7u, ag7, au7);
#undef Q8_GU_ROW_SYM
#undef Q8_GU_ROW_AFF
#undef Q8_GU_STORE
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_gate_up_situ_mxfp8(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uchar *gu_w [[buffer(5)]],
    device const uint8_t *gu_s [[buffer(6)]],
    device bfloat *hidden [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const bool direct_gather = (p.flags & 16u) != 0u;

  threadgroup uint tg_rx[8];
  if (n_rows > 1u) {
    const uint tid = sg * 32u + lane;
    if (tid < n_rows) {
      tg_rx[tid] = direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr uint kLanes = 8u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= I) return;

  const uint N2 = I * 2u;
  const uint n_groups = K >> 5u;
  const bool round_bf16 = (p.flags & 8u) != 0u;
  const ulong exp_row_base = ulong(t.expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (I + col);

  const device uchar *gw_row = gu_w + (exp_row_base + g_row) * ulong(K);
  const device uint8_t *gs_row = gu_s + (exp_row_base + g_row) * ulong(n_groups);
  const device uchar *uw_row = gu_w + (exp_row_base + u_row) * ulong(K);
  const device uint8_t *us_row = gu_s + (exp_row_base + u_row) * ulong(n_groups);

  const ulong out_tile_base = ulong(tile_row_base) * I;

  if (n_rows == 1u) {
    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device bfloat *xp0 = x + ulong(rx0) * K;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_decode_fp8_e8m0(gs_row[g]);
      const float us = inkling2_decode_fp8_e8m0(us_row[g]);
      half4 gw[8], uw[8];
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(gw_row + ulong(g) * 32ul), gw);
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(uw_row + ulong(g) * 32ul), uw);
      float4 x0[4], x1[4];
      moe_load_bf16_32(xp0 + (g << 5u), x0, x1);
      acc_g += gs * dot_mxfp8_32_regs(gw, x0, x1);
      acc_u += us * dot_mxfp8_32_regs(uw, x0, x1);
    }
    acc_g = moe_reduce_k_lanes<8>(acc_g);
    acc_u = moe_reduce_k_lanes<8>(acc_u);
    if (k_lane == 0u) {
      hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
          acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
    }
    return;
  }

#define MXFP8_GU_ROW4(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x + ulong(tg_rx[(IDX)]) * K + k0, x0, x1); \
    (AG) += gs * dot_mxfp8_32_regs(gw, x0, x1); \
    (AU) += us * dot_mxfp8_32_regs(uw, x0, x1); \
  }

#define MXFP8_GU_ONE(IDX, ACC, SC) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x + ulong(tg_rx[(IDX)]) * K + k0, x0, x1); \
    (ACC) += (SC) * dot_mxfp8_32_regs(w, x0, x1); \
  }

#define MXFP8_GU_STORE(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    const float g_sum = moe_reduce_k_lanes<8>((AG)); \
    const float u_sum = moe_reduce_k_lanes<8>((AU)); \
    if (k_lane == 0u) { \
      hidden[out_tile_base + ulong(IDX) * I + col] = inkling2_moe_situ_epilogue( \
          g_sum, u_sum, 1.0f, p.gate_softcap, p.up_softcap, round_bf16); \
    } \
  }

  if (n_rows <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float gs = inkling2_decode_fp8_e8m0(gs_row[g]);
      const float us = inkling2_decode_fp8_e8m0(us_row[g]);
      half4 gw[8], uw[8];
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(gw_row + ulong(g) * 32ul), gw);
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(uw_row + ulong(g) * 32ul), uw);
      const uint k0 = g << 5u;
      MXFP8_GU_ROW4(0u, ag0, au0);
      MXFP8_GU_ROW4(1u, ag1, au1);
      MXFP8_GU_ROW4(2u, ag2, au2);
      MXFP8_GU_ROW4(3u, ag3, au3);
    }
    MXFP8_GU_STORE(0u, ag0, au0);
    MXFP8_GU_STORE(1u, ag1, au1);
    MXFP8_GU_STORE(2u, ag2, au2);
    MXFP8_GU_STORE(3u, ag3, au3);
    return;
  }

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const uint k0 = g << 5u;
    half4 w[8];
    const float gs = inkling2_decode_fp8_e8m0(gs_row[g]);
    decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(gw_row + ulong(g) * 32ul), w);
    MXFP8_GU_ONE(0u, ag0, gs);
    MXFP8_GU_ONE(1u, ag1, gs);
    MXFP8_GU_ONE(2u, ag2, gs);
    MXFP8_GU_ONE(3u, ag3, gs);
    MXFP8_GU_ONE(4u, ag4, gs);
    MXFP8_GU_ONE(5u, ag5, gs);
    MXFP8_GU_ONE(6u, ag6, gs);
    MXFP8_GU_ONE(7u, ag7, gs);

    const float us = inkling2_decode_fp8_e8m0(us_row[g]);
    decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(uw_row + ulong(g) * 32ul), w);
    MXFP8_GU_ONE(0u, au0, us);
    MXFP8_GU_ONE(1u, au1, us);
    MXFP8_GU_ONE(2u, au2, us);
    MXFP8_GU_ONE(3u, au3, us);
    MXFP8_GU_ONE(4u, au4, us);
    MXFP8_GU_ONE(5u, au5, us);
    MXFP8_GU_ONE(6u, au6, us);
    MXFP8_GU_ONE(7u, au7, us);
  }
  MXFP8_GU_STORE(0u, ag0, au0);
  MXFP8_GU_STORE(1u, ag1, au1);
  MXFP8_GU_STORE(2u, ag2, au2);
  MXFP8_GU_STORE(3u, ag3, au3);
  MXFP8_GU_STORE(4u, ag4, au4);
  MXFP8_GU_STORE(5u, ag5, au5);
  MXFP8_GU_STORE(6u, ag6, au6);
  MXFP8_GU_STORE(7u, ag7, au7);
#undef MXFP8_GU_ROW4
#undef MXFP8_GU_ONE
#undef MXFP8_GU_STORE
}

// Coalesced SIMD multi-row RowMajor Q5_K gate_up + SiTU (1..8 rows/expert, direct-gather).
// Each 256-elem super-block (8 sub-blocks across k_lane = 0..7) is loaded and unpacked ONCE
// per (expert, col_pair) OUTSIDE the row loop and dotted across all n_rows in registers!
[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_gate_up_situ_q5k(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uint *gu_w [[buffer(5)]],
    device const uchar *gu_s [[buffer(6)]],
    device const half *gu_b [[buffer(7)]],
    device bfloat *hidden [[buffer(8)]],
    constant Inkling2MoeParams &p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const bool direct_gather = (p.flags & 16u) != 0u;

  threadgroup uint tg_rx[8];
  if (n_rows > 1u) {
    const uint tid = sg * 32u + lane;
    if (tid < n_rows) {
      tg_rx[tid] = direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  constexpr uint kLanes = 8u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= I) return;

  const uint N2 = I * 2u;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;
  const ulong row_w_words = ulong(n_groups) * 5ul;
  const bool round_bf16 = (p.flags & 8u) != 0u;
  const ulong exp_row_base = ulong(t.expert) * ulong(N2);
  const bool interleaved = (p.flags & 32u) != 0u;
  const uint g_row = interleaved ? (2u * col) : col;
  const uint u_row = interleaved ? (2u * col + 1u) : (I + col);

  const device uint *gw_row = gu_w + (exp_row_base + g_row) * row_w_words;
  const device uchar2 *gs_row =
      reinterpret_cast<device const uchar2 *>(gu_s) + (exp_row_base + g_row) * ulong(n_groups);
  const device half2 *gb_row =
      reinterpret_cast<device const half2 *>(gu_b) + (exp_row_base + g_row) * ulong(n_super);

  const device uint *uw_row = gu_w + (exp_row_base + u_row) * row_w_words;
  const device uchar2 *us_row =
      reinterpret_cast<device const uchar2 *>(gu_s) + (exp_row_base + u_row) * ulong(n_groups);
  const device half2 *ub_row =
      reinterpret_cast<device const half2 *>(gu_b) + (exp_row_base + u_row) * ulong(n_super);

  const ulong out_tile_base = ulong(tile_row_base) * I;

  if (n_rows == 1u) {
    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device bfloat *xp0 = x + ulong(rx0) * K;
    float acc_g = 0.0f;
    float acc_u = 0.0f;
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
      moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
      moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
      float4 x0[4], x1[4];
      moe_load_bf16_32(xp0 + (g << 5u), x0, x1);
      const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
      const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
      acc_g += gs * dot_q5k_32_regs(gw, x0, x1) + gb * x_sum;
      acc_u += us * dot_q5k_32_regs(uw, x0, x1) + ub * x_sum;
    }
    acc_g = moe_reduce_k_lanes<8>(acc_g);
    acc_u = moe_reduce_k_lanes<8>(acc_u);
    if (k_lane == 0u) {
      hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
          acc_g, acc_u, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
    }
    return;
  }

#define Q5K_GU_ROW(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x + ulong(tg_rx[(IDX)]) * K + k0, x0, x1); \
    const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1); \
    const float x_sum = (s4.x + s4.y) + (s4.z + s4.w); \
    (AG) += gs * dot_q5k_32_regs(gw, x0, x1) + gb * x_sum; \
    (AU) += us * dot_q5k_32_regs(uw, x0, x1) + ub * x_sum; \
  }

#define Q5K_GU_STORE(IDX, AG, AU) \
  if ((IDX) < n_rows) { \
    const float g_sum = moe_reduce_k_lanes<8>((AG)); \
    const float u_sum = moe_reduce_k_lanes<8>((AU)); \
    if (k_lane == 0u) { \
      hidden[out_tile_base + ulong(IDX) * I + col] = inkling2_moe_situ_epilogue( \
          g_sum, u_sum, 1.0f, p.gate_softcap, p.up_softcap, round_bf16); \
    } \
  }

  if (n_rows <= 4u) {
    float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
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
      moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
      moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
      const uint k0 = g << 5u;
      Q5K_GU_ROW(0u, ag0, au0);
      Q5K_GU_ROW(1u, ag1, au1);
      Q5K_GU_ROW(2u, ag2, au2);
      Q5K_GU_ROW(3u, ag3, au3);
    }
    Q5K_GU_STORE(0u, ag0, au0);
    Q5K_GU_STORE(1u, ag1, au1);
    Q5K_GU_STORE(2u, ag2, au2);
    Q5K_GU_STORE(3u, ag3, au3);
    return;
  }

  float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
  float ag4 = 0.0f, ag5 = 0.0f, ag6 = 0.0f, ag7 = 0.0f;
  float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
  float au4 = 0.0f, au5 = 0.0f, au6 = 0.0f, au7 = 0.0f;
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
    moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
    moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
    const uint k0 = g << 5u;
    Q5K_GU_ROW(0u, ag0, au0);
    Q5K_GU_ROW(1u, ag1, au1);
    Q5K_GU_ROW(2u, ag2, au2);
    Q5K_GU_ROW(3u, ag3, au3);
    Q5K_GU_ROW(4u, ag4, au4);
    Q5K_GU_ROW(5u, ag5, au5);
    Q5K_GU_ROW(6u, ag6, au6);
    Q5K_GU_ROW(7u, ag7, au7);
  }
  Q5K_GU_STORE(0u, ag0, au0);
  Q5K_GU_STORE(1u, ag1, au1);
  Q5K_GU_STORE(2u, ag2, au2);
  Q5K_GU_STORE(3u, ag3, au3);
  Q5K_GU_STORE(4u, ag4, au4);
  Q5K_GU_STORE(5u, ag5, au5);
  Q5K_GU_STORE(6u, ag6, au6);
  Q5K_GU_STORE(7u, ag7, au7);
#undef Q5K_GU_ROW
#undef Q5K_GU_STORE
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_down_nvfp4(
    device const bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const uint8_t *dn_s [[buffer(5)]],
    device bfloat *projected [[buffer(6)]],
    constant Inkling2MoeParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  constexpr uint kLanes = 8u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.hidden) return;

  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint n_groups = K >> 4u;
  const ulong row_idx = ulong(t.expert) * ulong(D) + col;
  const device uint2 *w_u2 = reinterpret_cast<device const uint2 *>(
      dn_w + row_idx * ulong(K >> 1u));
  const device uint8_t *s_row = dn_s + row_idx * ulong(n_groups);

  const device bfloat *x_tile = hidden + ulong(tile_idx) * p.tile_rows * K;
  const ulong out_tile_base = ulong(tile_idx) * p.tile_rows * D;

  if (n_rows == 1u) {
    const device uint4 *x_u4 = reinterpret_cast<device const uint4 *>(x_tile);
    float acc = 0.0f;
    uint g = k_lane;
    for (; g + 16u < n_groups; g += 24u) {
      const uint g1 = g + 8u;
      const uint g2 = g + 16u;
      const uint2 wp0 = w_u2[g], wp1 = w_u2[g1], wp2 = w_u2[g2];
      const uint8_t sb0 = s_row[g], sb1 = s_row[g1], sb2 = s_row[g2];
      const uint4 xa0 = x_u4[g * 2u], xb0 = x_u4[g * 2u + 1u];
      const uint4 xa1 = x_u4[g1 * 2u], xb1 = x_u4[g1 * 2u + 1u];
      const uint4 xa2 = x_u4[g2 * 2u], xb2 = x_u4[g2 * 2u + 1u];
      half4 wv[4];
      decode_nvfp4_16_half_unscaled(wp0, wv);
      acc = fma(inkling2_decode_fp8_e4m3_x16384(sb0), dot_4x4_half_u4_fma(wv, xa0, xb0), acc);
      decode_nvfp4_16_half_unscaled(wp1, wv);
      acc = fma(inkling2_decode_fp8_e4m3_x16384(sb1), dot_4x4_half_u4_fma(wv, xa1, xb1), acc);
      decode_nvfp4_16_half_unscaled(wp2, wv);
      acc = fma(inkling2_decode_fp8_e4m3_x16384(sb2), dot_4x4_half_u4_fma(wv, xa2, xb2), acc);
    }
    for (; g < n_groups; g += 8u) {
      half4 wv[4];
      decode_nvfp4_16_half_unscaled(w_u2[g], wv);
      acc = fma(
          inkling2_decode_fp8_e4m3_x16384(s_row[g]),
          dot_4x4_half_u4_fma(wv, x_u4[g * 2u], x_u4[g * 2u + 1u]),
          acc);
    }
    acc = moe_reduce_k_lanes<8>(acc);
    if (k_lane == 0u) {
      projected[out_tile_base + col] = bfloat(acc);
    }
    return;
  }

#define NVFP4_DN_ROW_UNCOND(IDX, ACC) \
  { \
    float4 xv[4]; \
    load_bf16_16(x_tile + ulong(IDX) * K + k0, xv); \
    (ACC) += sv * dot_4x4_half(wv, xv); \
  }

#define NVFP4_DN_ROW(IDX, ACC) \
  if ((IDX) < n_rows) { \
    NVFP4_DN_ROW_UNCOND((IDX), (ACC)); \
  }

#define NVFP4_DN_STORE(IDX, ACC) \
  if ((IDX) < n_rows) { \
    const float sum = moe_reduce_k_lanes<8>((ACC)); \
    if (k_lane == 0u) { \
      projected[out_tile_base + ulong(IDX) * D + col] = bfloat(sum); \
    } \
  }

  if (n_rows <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      half4 wv[4];
      decode_nvfp4_16_half_unscaled(w_u2[g], wv);
      const float sv = inkling2_decode_fp8_e4m3_x16384(s_row[g]);
      const uint k0 = g << 4u;
      NVFP4_DN_ROW_UNCOND(0u, a0);
      NVFP4_DN_ROW_UNCOND(1u, a1);
      NVFP4_DN_ROW(2u, a2);
      NVFP4_DN_ROW(3u, a3);
    }
    NVFP4_DN_STORE(0u, a0);
    NVFP4_DN_STORE(1u, a1);
    NVFP4_DN_STORE(2u, a2);
    NVFP4_DN_STORE(3u, a3);
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    half4 wv[4];
    decode_nvfp4_16_half_unscaled(w_u2[g], wv);
    const float sv = inkling2_decode_fp8_e4m3_x16384(s_row[g]);
    const uint k0 = g << 4u;
    NVFP4_DN_ROW_UNCOND(0u, a0);
    NVFP4_DN_ROW_UNCOND(1u, a1);
    NVFP4_DN_ROW_UNCOND(2u, a2);
    NVFP4_DN_ROW_UNCOND(3u, a3);
    NVFP4_DN_ROW_UNCOND(4u, a4);
    NVFP4_DN_ROW(5u, a5);
    NVFP4_DN_ROW(6u, a6);
    NVFP4_DN_ROW(7u, a7);
  }
  NVFP4_DN_STORE(0u, a0);
  NVFP4_DN_STORE(1u, a1);
  NVFP4_DN_STORE(2u, a2);
  NVFP4_DN_STORE(3u, a3);
  NVFP4_DN_STORE(4u, a4);
  NVFP4_DN_STORE(5u, a5);
  NVFP4_DN_STORE(6u, a6);
  NVFP4_DN_STORE(7u, a7);
#undef NVFP4_DN_ROW_UNCOND
#undef NVFP4_DN_ROW
#undef NVFP4_DN_STORE
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_down_q8(
    device const bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const uchar *dn_s [[buffer(5)]],
    device const uchar *dn_b [[buffer(6)]],
    device bfloat *projected [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  constexpr uint kLanes = 4u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group.x * 16u + sg * 8u + r_id;
  if (col >= p.hidden) return;

  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint n_groups = K >> 5u;
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;
  const ulong row_idx = ulong(t.expert) * ulong(D) + col;
  const device uint4 *w_u4 = reinterpret_cast<device const uint4 *>(dn_w + row_idx * ulong(K));
  const ulong s_base = row_idx * ulong(n_groups);

  const device bfloat *x_tile = hidden + ulong(tile_idx) * p.tile_rows * K;
  const ulong out_tile_base = ulong(tile_idx) * p.tile_rows * D;

  if (n_rows == 1u) {
    float acc = 0.0f;
    if (sym_q8) {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_read_f16_scale(dn_s, s_base + g);
        const uint4 p0 = w_u4[g * 2u];
        const uint4 p1 = w_u4[g * 2u + 1u];
        float4 x0[4], x1[4];
        moe_load_bf16_32(x_tile + (g << 5u), x0, x1);
        const float dp = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, p0, x0), p1, x1);
        acc += sc * dp;
      }
    } else {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_read_sidecar(dn_s, s_base + g, sidecar_f32);
        const float bi = inkling2_read_sidecar(dn_b, s_base + g, sidecar_f32);
        const uint4 p0 = w_u4[g * 2u];
        const uint4 p1 = w_u4[g * 2u + 1u];
        float4 x0[4], x1[4];
        moe_load_bf16_32(x_tile + (g << 5u), x0, x1);
        const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1);
        const float x_sum = (s4.x + s4.y) + (s4.z + s4.w);
        const float dp = dot_q8_16_accum(dot_q8_16_accum(0.0f, p0, x0), p1, x1);
        acc += sc * dp + bi * x_sum;
      }
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      projected[out_tile_base + col] = bfloat(acc);
    }
    return;
  }

  // Hoisted weight loads (`p0, p1`) + parallel 4x uint4 activation loads + 0 alloca!
#define Q8_DN_ROW_SYM(IDX, ACC) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x_tile + ulong(IDX) * K + k0, x0, x1); \
    const float dp = dot_q8_sym_16_accum(dot_q8_sym_16_accum(0.0f, p0, x0), p1, x1); \
    (ACC) += sc * dp; \
  }

#define Q8_DN_ROW_AFF(IDX, ACC) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x_tile + ulong(IDX) * K + k0, x0, x1); \
    const float4 s4 = sum_bf16_16_v4(x0) + sum_bf16_16_v4(x1); \
    const float x_sum = (s4.x + s4.y) + (s4.z + s4.w); \
    const float dp = dot_q8_16_accum(dot_q8_16_accum(0.0f, p0, x0), p1, x1); \
    (ACC) += sc * dp + bi * x_sum; \
  }

#define Q8_DN_STORE(IDX, ACC) \
  if ((IDX) < n_rows) { \
    const float sum = moe_reduce_k_lanes<4>((ACC)); \
    if (k_lane == 0u) { \
      projected[out_tile_base + ulong(IDX) * D + col] = bfloat(sum); \
    } \
  }

  if (n_rows <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (sym_q8) {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_read_f16_scale(dn_s, s_base + g);
        const uint4 p0 = w_u4[g * 2u];
        const uint4 p1 = w_u4[g * 2u + 1u];
        const uint k0 = g << 5u;
        Q8_DN_ROW_SYM(0u, a0);
        Q8_DN_ROW_SYM(1u, a1);
        Q8_DN_ROW_SYM(2u, a2);
        Q8_DN_ROW_SYM(3u, a3);
      }
    } else {
      for (uint g = k_lane; g < n_groups; g += kLanes) {
        const float sc = inkling2_read_sidecar(dn_s, s_base + g, sidecar_f32);
        const float bi = inkling2_read_sidecar(dn_b, s_base + g, sidecar_f32);
        const uint4 p0 = w_u4[g * 2u];
        const uint4 p1 = w_u4[g * 2u + 1u];
        const uint k0 = g << 5u;
        Q8_DN_ROW_AFF(0u, a0);
        Q8_DN_ROW_AFF(1u, a1);
        Q8_DN_ROW_AFF(2u, a2);
        Q8_DN_ROW_AFF(3u, a3);
      }
    }
    Q8_DN_STORE(0u, a0);
    Q8_DN_STORE(1u, a1);
    Q8_DN_STORE(2u, a2);
    Q8_DN_STORE(3u, a3);
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (sym_q8) {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float sc = inkling2_read_f16_scale(dn_s, s_base + g);
      const uint4 p0 = w_u4[g * 2u];
      const uint4 p1 = w_u4[g * 2u + 1u];
      const uint k0 = g << 5u;
      Q8_DN_ROW_SYM(0u, a0);
      Q8_DN_ROW_SYM(1u, a1);
      Q8_DN_ROW_SYM(2u, a2);
      Q8_DN_ROW_SYM(3u, a3);
      Q8_DN_ROW_SYM(4u, a4);
      Q8_DN_ROW_SYM(5u, a5);
      Q8_DN_ROW_SYM(6u, a6);
      Q8_DN_ROW_SYM(7u, a7);
    }
  } else {
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float sc = inkling2_read_sidecar(dn_s, s_base + g, sidecar_f32);
      const float bi = inkling2_read_sidecar(dn_b, s_base + g, sidecar_f32);
      const uint4 p0 = w_u4[g * 2u];
      const uint4 p1 = w_u4[g * 2u + 1u];
      const uint k0 = g << 5u;
      Q8_DN_ROW_AFF(0u, a0);
      Q8_DN_ROW_AFF(1u, a1);
      Q8_DN_ROW_AFF(2u, a2);
      Q8_DN_ROW_AFF(3u, a3);
      Q8_DN_ROW_AFF(4u, a4);
      Q8_DN_ROW_AFF(5u, a5);
      Q8_DN_ROW_AFF(6u, a6);
      Q8_DN_ROW_AFF(7u, a7);
    }
  }
  Q8_DN_STORE(0u, a0);
  Q8_DN_STORE(1u, a1);
  Q8_DN_STORE(2u, a2);
  Q8_DN_STORE(3u, a3);
  Q8_DN_STORE(4u, a4);
  Q8_DN_STORE(5u, a5);
  Q8_DN_STORE(6u, a6);
  Q8_DN_STORE(7u, a7);
#undef Q8_DN_ROW_SYM
#undef Q8_DN_ROW_AFF
#undef Q8_DN_STORE
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
inkling2_moe_simd_down_mxfp8(
    device const bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *simd_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const uint8_t *dn_s [[buffer(5)]],
    device bfloat *projected [[buffer(6)]],
    constant Inkling2MoeParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->simd_tiles) return;
  constexpr uint kLanes = 4u;
  const uint k_lane = lane & (kLanes - 1u);
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group.x * 16u + sg * 8u + r_id;
  if (col >= p.hidden) return;

  const uint tile_idx = simd_list[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint n_groups = K >> 5u;
  const ulong row_idx = ulong(t.expert) * ulong(D) + col;
  const device uchar *w_row = dn_w + row_idx * ulong(K);
  const device uint8_t *s_row = dn_s + row_idx * ulong(n_groups);

  const device bfloat *x_tile = hidden + ulong(tile_idx) * p.tile_rows * K;
  const ulong out_tile_base = ulong(tile_idx) * p.tile_rows * D;

  if (n_rows == 1u) {
    float acc = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float sc = inkling2_decode_fp8_e8m0(s_row[g]);
      half4 w[8];
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(w_row + ulong(g) * 32ul), w);
      float4 x0[4], x1[4];
      moe_load_bf16_32(x_tile + (g << 5u), x0, x1);
      acc += sc * dot_mxfp8_32_regs(w, x0, x1);
    }
    acc = moe_reduce_k_lanes<4>(acc);
    if (k_lane == 0u) {
      projected[out_tile_base + col] = bfloat(acc);
    }
    return;
  }

#define MXFP8_DN_ROW(IDX, ACC) \
  if ((IDX) < n_rows) { \
    float4 x0[4], x1[4]; \
    moe_load_bf16_32(x_tile + ulong(IDX) * K + k0, x0, x1); \
    (ACC) += sc * dot_mxfp8_32_regs(w, x0, x1); \
  }

#define MXFP8_DN_STORE(IDX, ACC) \
  if ((IDX) < n_rows) { \
    const float sum = moe_reduce_k_lanes<4>((ACC)); \
    if (k_lane == 0u) { \
      projected[out_tile_base + ulong(IDX) * D + col] = bfloat(sum); \
    } \
  }

  if (n_rows <= 4u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += kLanes) {
      const float sc = inkling2_decode_fp8_e8m0(s_row[g]);
      half4 w[8];
      decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(w_row + ulong(g) * 32ul), w);
      const uint k0 = g << 5u;
      MXFP8_DN_ROW(0u, a0);
      MXFP8_DN_ROW(1u, a1);
      MXFP8_DN_ROW(2u, a2);
      MXFP8_DN_ROW(3u, a3);
    }
    MXFP8_DN_STORE(0u, a0);
    MXFP8_DN_STORE(1u, a1);
    MXFP8_DN_STORE(2u, a2);
    MXFP8_DN_STORE(3u, a3);
    return;
  }

  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const float sc = inkling2_decode_fp8_e8m0(s_row[g]);
    half4 w[8];
    decode_mxfp8_32_half_unscaled(reinterpret_cast<device const uint4 *>(w_row + ulong(g) * 32ul), w);
    const uint k0 = g << 5u;
    MXFP8_DN_ROW(0u, a0);
    MXFP8_DN_ROW(1u, a1);
    MXFP8_DN_ROW(2u, a2);
    MXFP8_DN_ROW(3u, a3);
    MXFP8_DN_ROW(4u, a4);
    MXFP8_DN_ROW(5u, a5);
    MXFP8_DN_ROW(6u, a6);
    MXFP8_DN_ROW(7u, a7);
  }
  MXFP8_DN_STORE(0u, a0);
  MXFP8_DN_STORE(1u, a1);
  MXFP8_DN_STORE(2u, a2);
  MXFP8_DN_STORE(3u, a3);
  MXFP8_DN_STORE(4u, a4);
  MXFP8_DN_STORE(5u, a5);
  MXFP8_DN_STORE(6u, a6);
  MXFP8_DN_STORE(7u, a7);
#undef MXFP8_DN_ROW
#undef MXFP8_DN_STORE
}

// ============================================================================
// 4. M5 Max 4-SG Prefetched NAX Staged Matmul Helpers (BN=64 gate_up, BN=128 down)
// ============================================================================

template <ushort MaxRows, class Run>
inline void inkling2_live_rows(uint rows, Run run) {
  if constexpr (MaxRows > 8) {
    if (rows <= 8u) {
      run(integral_constant<ushort, 8>{});
      return;
    }
  }
  if constexpr (MaxRows > 16) {
    if (rows <= 16u) {
      run(integral_constant<ushort, 16>{});
      return;
    }
  }
  run(integral_constant<ushort, MaxRows>{});
}

inline void stage_nvfp4_32_regs(
    uint4 packed,
    float s0,
    float s1,
    threadgroup bfloat *dst) {
  threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);

  const float s0_scaled = s0 * 16384.0f;
  half4 w0[4];
  decode_nvfp4_16_half_unscaled(uint2(packed.x, packed.y), w0);
  dst4[0] = bfloat4(float4(w0[0]) * s0_scaled);
  dst4[1] = bfloat4(float4(w0[1]) * s0_scaled);
  dst4[2] = bfloat4(float4(w0[2]) * s0_scaled);
  dst4[3] = bfloat4(float4(w0[3]) * s0_scaled);

  const float s1_scaled = s1 * 16384.0f;
  half4 w1[4];
  decode_nvfp4_16_half_unscaled(uint2(packed.z, packed.w), w1);
  dst4[4] = bfloat4(float4(w1[0]) * s1_scaled);
  dst4[5] = bfloat4(float4(w1[1]) * s1_scaled);
  dst4[6] = bfloat4(float4(w1[2]) * s1_scaled);
  dst4[7] = bfloat4(float4(w1[3]) * s1_scaled);
}

inline void stage_q8_32_pair_regs(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    bool sym_q8,
    threadgroup bfloat *dst_hi,
    threadgroup bfloat *dst_lo) {
  threadgroup bfloat4 *hi4 = reinterpret_cast<threadgroup bfloat4 *>(dst_hi);
  threadgroup bfloat4 *lo4 = reinterpret_cast<threadgroup bfloat4 *>(dst_lo);

  float4 v0, v1, v2, v3, v4, v5, v6, v7;
  if (sym_q8) {
    v0 = float4(as_type<char4>(p0.x ^ 0x80808080u)) * sc;
    v1 = float4(as_type<char4>(p0.y ^ 0x80808080u)) * sc;
    v2 = float4(as_type<char4>(p0.z ^ 0x80808080u)) * sc;
    v3 = float4(as_type<char4>(p0.w ^ 0x80808080u)) * sc;
    v4 = float4(as_type<char4>(p1.x ^ 0x80808080u)) * sc;
    v5 = float4(as_type<char4>(p1.y ^ 0x80808080u)) * sc;
    v6 = float4(as_type<char4>(p1.z ^ 0x80808080u)) * sc;
    v7 = float4(as_type<char4>(p1.w ^ 0x80808080u)) * sc;
  } else {
    v0 = fma(float4(as_type<uchar4>(p0.x)), float4(sc), float4(bi));
    v1 = fma(float4(as_type<uchar4>(p0.y)), float4(sc), float4(bi));
    v2 = fma(float4(as_type<uchar4>(p0.z)), float4(sc), float4(bi));
    v3 = fma(float4(as_type<uchar4>(p0.w)), float4(sc), float4(bi));
    v4 = fma(float4(as_type<uchar4>(p1.x)), float4(sc), float4(bi));
    v5 = fma(float4(as_type<uchar4>(p1.y)), float4(sc), float4(bi));
    v6 = fma(float4(as_type<uchar4>(p1.z)), float4(sc), float4(bi));
    v7 = fma(float4(as_type<uchar4>(p1.w)), float4(sc), float4(bi));
  }

  const bfloat4 h0 = bfloat4(v0); hi4[0] = h0; lo4[0] = bfloat4(v0 - float4(h0));
  const bfloat4 h1 = bfloat4(v1); hi4[1] = h1; lo4[1] = bfloat4(v1 - float4(h1));
  const bfloat4 h2 = bfloat4(v2); hi4[2] = h2; lo4[2] = bfloat4(v2 - float4(h2));
  const bfloat4 h3 = bfloat4(v3); hi4[3] = h3; lo4[3] = bfloat4(v3 - float4(h3));
  const bfloat4 h4 = bfloat4(v4); hi4[4] = h4; lo4[4] = bfloat4(v4 - float4(h4));
  const bfloat4 h5 = bfloat4(v5); hi4[5] = h5; lo4[5] = bfloat4(v5 - float4(h5));
  const bfloat4 h6 = bfloat4(v6); hi4[6] = h6; lo4[6] = bfloat4(v6 - float4(h6));
  const bfloat4 h7 = bfloat4(v7); hi4[7] = h7; lo4[7] = bfloat4(v7 - float4(h7));
}

template <ushort Rows, bool IsQ8, class Finish>
inline void inkling2_nax_staged(
    device bfloat *x,
    uint K,
    device const uchar *w_row_base,
    device const uchar *s_raw,
    device const uchar *b_raw,
    ulong s_row_base,
    bool sidecar_f32,
    bool sym_q8,
    uint lane,
    threadgroup bfloat *stage,
    Finish finish) {
  constexpr auto desc = matmul2d_descriptor(
      Rows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x, dextents<int, 2>{int(K), Rows}, array<int, 2>{1, int(K)});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
      stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
      stage + 1024, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, Rows>(0, 0);
  auto b0 = bt0.template slice<32, 32>(0, 0);
  auto b1 = bt1.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  if constexpr (IsQ8) {
    const device uint4 *wp = reinterpret_cast<device const uint4 *>(w_row_base);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint4 p0 = wp[step * 2u];
      const uint4 p1 = wp[step * 2u + 1u];
      const float sc = sym_q8
          ? inkling2_read_f16_scale(s_raw, s_row_base + step)
          : inkling2_read_sidecar(s_raw, s_row_base + step, sidecar_f32);
      const float bi = sym_q8
          ? 0.0f
          : inkling2_read_sidecar(b_raw, s_row_base + step, sidecar_f32);
      stage_q8_32_pair_regs(
          p0, p1, sc, bi, sym_q8,
          stage + lane * 32u, stage + 1024u + lane * 32u);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, Rows>(int(step * 32u), 0);
      op.run(av, b0, acc);
      op.run(av, b1, acc);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  } else {
    device const uint8_t *s_u8 = reinterpret_cast<device const uint8_t *>(s_raw) + s_row_base;
    const device uint4 *wp = reinterpret_cast<device const uint4 *>(w_row_base);
    for (uint step = 0u; step < n_steps; ++step) {
      threadgroup bfloat *dst = stage + (step & 1u) * 1024u + lane * 32u;
      stage_nvfp4_32_regs(
          wp[step],
          inkling2_decode_fp8_e4m3(s_u8[step * 2u]),
          inkling2_decode_fp8_e4m3(s_u8[step * 2u + 1u]),
          dst);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, Rows>(int(step * 32u), 0);
      if (step & 1u) {
        op.run(av, b1, acc);
      } else {
        op.run(av, b0, acc);
      }
    }
  }

  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      auto index = acc.get_multidimensional_index(i);
      finish(uint(index[1]), uint(index[0]), float(acc[i]));
    }
  }
}

// ============================================================================
// 5. Grouped 2-SG BN=32 Fused `gate_up + outer_scale + SiTU` NAX Kernel (8 KB smem)
// ============================================================================

template <ushort TileRows, bool IsQ8>
kernel void inkling2_moe_gate_up_situ_nax(
    device bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *nax_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *gu_w [[buffer(4)]],
    device const uchar *gu_s [[buffer(5)]],
    device const uchar *gu_aux [[buffer(6)]],
    device bfloat *hidden [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  // 8 KB: 2 SGs x 2 buffers x 32x32 bfloat (reused as 32x32 FP32 gate buffer = 4 KB).
  threadgroup bfloat stage[4096];
  if (group.y >= count->nax_tiles) return;

  const uint tile_idx = nax_list[p.max_tiles + group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint N2 = I * 2u;
  const bool is_up = sg == 1u;
  const uint origin = group.x * 32u;
  device bfloat *x_tile = x + ulong(tile_idx) * TileRows * K;
  const ulong out_tile_base = ulong(tile_idx) * TileRows * I;
  const ulong exp_row_base = ulong(t.expert) * ulong(N2);
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool round_bf16 = (p.flags & 8u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;
  const float outer_s = (!IsQ8 && (p.flags & 2u))
      ? reinterpret_cast<device const float *>(gu_aux)[t.expert]
      : 1.0f;

  const bool interleaved = (p.flags & 32u) != 0u;
  const uint row_in_expert = interleaved
      ? (2u * (origin + lane) + (is_up ? 1u : 0u))
      : ((is_up ? I : 0u) + origin + lane);
  const ulong full_row_idx = exp_row_base + row_in_expert;
  const device uchar *w_row_base = gu_w + full_row_idx * ulong(IsQ8 ? K : (K >> 1u));
  const ulong s_row_base = full_row_idx * ulong(IsQ8 ? (K >> 5u) : (K >> 4u));

  inkling2_live_rows<TileRows>(t.rows, [&](auto n_const) {
    constexpr ushort LiveR = decltype(n_const)::value;
    constexpr auto desc = matmul2d_descriptor(
        LiveR, 32, 32, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
        x_tile, dextents<int, 2>{int(K), LiveR}, array<int, 2>{1, int(K)});
    threadgroup bfloat *sg_stage = stage + sg * 2048u;
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt0(
        sg_stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt1(
        sg_stage + 1024u, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
    auto a0 = at.template slice<32, LiveR>(0, 0);
    auto b0 = bt0.template slice<32, 32>(0, 0);
    auto b1 = bt1.template slice<32, 32>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      acc[i] = 0.0f;
    }

    const uint n_steps = K >> 5u;
    if constexpr (IsQ8) {
      const device uint4 *wp = reinterpret_cast<device const uint4 *>(w_row_base);
      for (uint step = 0u; step < n_steps; ++step) {
        const uint4 p0 = wp[step * 2u];
        const uint4 p1 = wp[step * 2u + 1u];
        const float sc = sym_q8
            ? inkling2_read_f16_scale(gu_s, s_row_base + step)
            : inkling2_read_sidecar(gu_s, s_row_base + step, sidecar_f32);
        const float bi = sym_q8
            ? 0.0f
            : inkling2_read_sidecar(gu_aux, s_row_base + step, sidecar_f32);
        stage_q8_32_pair_regs(
            p0, p1, sc, bi, sym_q8,
            sg_stage + lane * 32u, sg_stage + 1024u + lane * 32u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto av = at.template slice<32, LiveR>(int(step * 32u), 0);
        op.run(av, b0, acc);
        op.run(av, b1, acc);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else {
      device const uint8_t *s_u8 = reinterpret_cast<device const uint8_t *>(gu_s) + s_row_base;
      const device uint4 *wp = reinterpret_cast<device const uint4 *>(w_row_base);
      for (uint step = 0u; step < n_steps; ++step) {
        threadgroup bfloat *dst = sg_stage + (step & 1u) * 1024u + lane * 32u;
        stage_nvfp4_32_regs(
            wp[step],
            inkling2_decode_fp8_e4m3(s_u8[step * 2u]),
            inkling2_decode_fp8_e4m3(s_u8[step * 2u + 1u]),
            dst);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto av = at.template slice<32, LiveR>(int(step * 32u), 0);
        if (step & 1u) {
          op.run(av, b1, acc);
        } else {
          op.run(av, b0, acc);
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *gate_f32 = reinterpret_cast<threadgroup float *>(stage);
    if (!is_up) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto index = acc.get_multidimensional_index(i);
          gate_f32[uint(index[1]) * 32u + uint(index[0])] = float(acc[i]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up) {
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          auto index = acc.get_multidimensional_index(i);
          const uint r = uint(index[1]);
          const uint c = uint(index[0]);
          const ulong dst_idx = out_tile_base + ulong(r) * I + origin + c;
          if (r < t.rows) {
            const float g_v = gate_f32[r * 32u + c];
            const float u_v = float(acc[i]);
            hidden[dst_idx] = inkling2_moe_situ_epilogue(
                g_v, u_v, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
          } else {
            hidden[dst_idx] = bfloat(0.0f);
          }
        }
      }
    }
  });
}

// ============================================================================
// 6. Grouped 2-SG BN=64 `down_proj` NAX Kernel (8 KB smem, TileRows = 8 / 32)
// ============================================================================

template <ushort TileRows, bool IsQ8>
kernel void inkling2_moe_down_nax(
    device bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *nax_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const uchar *dn_s [[buffer(5)]],
    device const uchar *dn_b [[buffer(6)]],
    device bfloat *projected [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat stage[4096]; // 8 KB (2 SGs x 2 buffers x 32x32 bfloat)
  if (group.y >= count->nax_tiles) return;

  const uint tile_idx = nax_list[p.max_tiles + group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint origin = group.x * 64u + sg * 32u;
  if (origin >= D) return;

  device bfloat *x_tile = hidden + ulong(tile_idx) * TileRows * K;
  const ulong out_tile_base = ulong(tile_idx) * TileRows * D;
  const ulong exp_row_base = ulong(t.expert) * ulong(D);
  const bool sidecar_f32 = (p.flags & 4u) != 0u;
  const bool sym_q8 = (p.flags & 128u) != 0u;

  const ulong full_row_idx = exp_row_base + origin + lane;
  const device uchar *w_row_base = dn_w + full_row_idx * ulong(IsQ8 ? K : (K >> 1u));
  const ulong s_row_base = full_row_idx * ulong(IsQ8 ? (K >> 5u) : (K >> 4u));

  inkling2_live_rows<TileRows>(t.rows, [&](auto n_const) {
    auto finish = [&](uint r, uint c, float v) {
      if (r < t.rows) {
        projected[out_tile_base + ulong(r) * D + origin + c] = bfloat(v);
      }
    };
    inkling2_nax_staged<decltype(n_const)::value, IsQ8>(
        x_tile,
        K,
        w_row_base,
        dn_s,
        dn_b,
        s_row_base,
        sidecar_f32,
        sym_q8,
        lane,
        stage + sg * 2048u,
        finish);
  });
}

// ============================================================================
// 6. Grouped Weighted Combine Kernel (`projected[inverse[row, k]] * gamma[row, k]`)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_moe_grouped_combine_bf16(
    device const bfloat *projected [[buffer(0)]],
    device const uint *inverse [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant Inkling2MoeParams &p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row = group.x;
  const uint col = group.y * 256u + tid;
  if (row >= p.rows || col >= p.hidden) return;

  const uint base = row * p.top_k;
  float sum = 0.0f;
  for (uint k = 0u; k < p.top_k; ++k) {
    const uint pos = inverse[base + k];
    sum += gamma[base + k] * float(projected[ulong(pos) * p.hidden + col]);
  }
  out[ulong(row) * p.hidden + col] = bfloat(sum);
}

inline uint inkling2_moe_path_row(uint32_t ancestors, uint step) {
  uint32_t remaining = ancestors;
  for (uint i = 0u; i < step; ++i) {
    remaining &= (remaining - 1u);
  }
  return ctz(remaining);
}

// Fused grouped weighted combine + static post_conv (k=4, ragged multi-seq, optional verify tree)
// + optional FP32 residual + hist_out + optional pre-conv tape write (for T <= 32 decode & verify).
// Grid: (ceil(D / 32), num_seqs, 1), TG: (256, 1, 1) -> 8 SGs combine & convolve up to 8 tokens
// in parallel per chunk (or all <= 16 tree rows simultaneously in tg_moe[19][32] when has_tree!).
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_moe_grouped_combine_sconv_bf16(
    device const bfloat *projected [[buffer(0)]],
    device const uint *inverse [[buffer(1)]],
    device const float *gamma [[buffer(2)]],
    device const uchar *post_w [[buffer(3)]],
    device const int32_t *cu_seqlens [[buffer(4)]],
    device const uchar *res_raw [[buffer(5)]],
    device const uchar *h0 [[buffer(6)]],
    device const uchar *h1 [[buffer(7)]],
    device const uchar *h2 [[buffer(8)]],
    device const uchar *h3 [[buffer(9)]],
    device bfloat *y_out [[buffer(10)]],
    device bfloat *hist_out [[buffer(11)]],
    device bfloat *tape_out [[buffer(12)]],
    constant Inkling2MoePostConvParams &pc [[buffer(13)]],
    device const uint2 *tree_rows [[buffer(14)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint seq_idx = group.y;
  if (seq_idx >= pc.num_seqs) return;

  const uint col = group.x * 32u + lane;
  const uint D = pc.hidden;
  const bool valid_col = col < D;

  const uint seq_start = (pc.num_seqs == 1u) ? 0u : uint(cu_seqlens[seq_idx]);
  const uint seq_end = (pc.num_seqs == 1u) ? pc.rows : uint(cu_seqlens[seq_idx + 1u]);

  device const uchar *h_ptr;
  ulong h_base;
  uint h_f32;
  if (pc.packed_hist != 0u) {
    h_ptr = h0;
    h_base = ulong(seq_idx) * 3ul * ulong(D);
    h_f32 = pc.hist_f32_mask & 1u;
  } else {
    h_ptr = (seq_idx == 0u) ? h0 : (seq_idx == 1u) ? h1 : (seq_idx == 2u) ? h2 : h3;
    h_base = 0ul;
    h_f32 = (pc.hist_f32_mask >> seq_idx) & 1u;
  }

  // Rows 0..2 hold the 3-row carry history; rows 3..18 hold up to 16 tree rows (or 8 per linear chunk).
  threadgroup float tg_moe[19][32];
  if (sg < 3u && valid_col) {
    tg_moe[sg][lane] = moe_read_f32(h_ptr, h_base + ulong(sg) * ulong(D) + col, h_f32);
  }

  const uint w_f32 = pc.flags & 1u;
  const ulong wb = ulong(col) * 4ul;
  const float w3 = valid_col ? moe_read_f32(post_w, wb + 0ul, w_f32) : 0.0f;
  const float w2 = valid_col ? moe_read_f32(post_w, wb + 1ul, w_f32) : 0.0f;
  const float w1 = valid_col ? moe_read_f32(post_w, wb + 2ul, w_f32) : 0.0f;
  const float w0 = valid_col ? moe_read_f32(post_w, wb + 3ul, w_f32) : 0.0f;

  const bool has_res = ((pc.flags >> 1u) & 1u) != 0u;
  const uint res_f32 = (pc.flags >> 2u) & 1u;
  const bool write_tape = ((pc.flags >> 3u) & 1u) != 0u;
  const bool has_tree = ((pc.flags >> 4u) & 1u) != 0u;
  const float scale = 0.44721359549995793f;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint seq_len = seq_end - seq_start;
  if (has_tree && seq_len <= 16u) {
    // Verify-tree mode (M <= 16): keep ALL combined rows resident in tg_moe[3..3+M) so any node
    // in rows 8..15 can read ancestors back to root row 0 without chunk eviction!
    for (uint row = sg; row < seq_len; row += 8u) {
      if (valid_col) {
        const uint t = seq_start + row;
        const uint base = t * pc.top_k;
        float sum = 0.0f;
        for (uint k = 0u; k < pc.top_k; ++k) {
          const uint pos = inverse[base + k];
          sum += gamma[base + k] * float(projected[ulong(pos) * ulong(D) + col]);
        }
        const bfloat moe_b = bfloat(sum);
        if (write_tape) {
          tape_out[ulong(t) * ulong(D) + col] = moe_b;
        }
        tg_moe[3u + row][lane] = float(moe_b);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint row = sg; row < seq_len; row += 8u) {
      if (valid_col) {
        const uint t = seq_start + row;
        const uint2 trow = tree_rows[t];
        const uint32_t anc = trow.x;
        const int depth = int(trow.y >> 16u);
        const int b3 = depth - 3;
        const int b2 = depth - 2;
        const int b1 = depth - 1;
        const int s3 = (b3 >= 0) ? int(inkling2_moe_path_row(anc, uint(b3))) : b3;
        const int s2 = (b2 >= 0) ? int(inkling2_moe_path_row(anc, uint(b2))) : b2;
        const int s1 = (b1 >= 0) ? int(inkling2_moe_path_row(anc, uint(b1))) : b1;
        const float x3 = tg_moe[uint(3 + s3)][lane];
        const float x2 = tg_moe[uint(3 + s2)][lane];
        const float x1 = tg_moe[uint(3 + s1)][lane];
        const float x0 = tg_moe[3u + row][lane];
        const float conv_acc = x0 + w3 * x3 + w2 * x2 + w1 * x1 + w0 * x0;
        const bfloat conv_val = bfloat(conv_acc * scale);
        if (has_res) {
          const float rv = moe_read_f32(
              res_raw, ulong(t) * ulong(pc.res_stride) + col, res_f32);
          y_out[ulong(t) * ulong(D) + col] = bfloat(rv + float(conv_val));
        } else {
          y_out[ulong(t) * ulong(D) + col] = conv_val;
        }
      }
    }
    if (sg < 3u && valid_col) {
      const ulong ho_base = ulong(seq_idx) * 3ul * ulong(D);
      hist_out[ho_base + ulong(sg) * ulong(D) + col] = bfloat(tg_moe[seq_len + sg][lane]);
    }
    return;
  }

  uint last_chunk_len = 0u;
  for (uint chunk_start = seq_start; chunk_start < seq_end; chunk_start += 8u) {
    const uint chunk_len = min(8u, seq_end - chunk_start);
    if (sg < chunk_len && valid_col) {
      const uint t = chunk_start + sg;
      const uint base = t * pc.top_k;
      float sum = 0.0f;
      for (uint k = 0u; k < pc.top_k; ++k) {
        const uint pos = inverse[base + k];
        sum += gamma[base + k] * float(projected[ulong(pos) * ulong(D) + col]);
      }
      const bfloat moe_b = bfloat(sum);
      if (write_tape) {
        tape_out[ulong(t) * ulong(D) + col] = moe_b;
      }
      tg_moe[3u + sg][lane] = float(moe_b);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < chunk_len && valid_col) {
      const uint t = chunk_start + sg;
      const float x3 = tg_moe[sg + 0u][lane];
      const float x2 = tg_moe[sg + 1u][lane];
      const float x1 = tg_moe[sg + 2u][lane];
      const float x0 = tg_moe[sg + 3u][lane];
      const float conv_acc = x0 + w3 * x3 + w2 * x2 + w1 * x1 + w0 * x0;
      const bfloat conv_val = bfloat(conv_acc * scale);
      if (has_res) {
        const float rv = moe_read_f32(
            res_raw, ulong(t) * ulong(pc.res_stride) + col, res_f32);
        y_out[ulong(t) * ulong(D) + col] = bfloat(rv + float(conv_val));
      } else {
        y_out[ulong(t) * ulong(D) + col] = conv_val;
      }
    }

    if (chunk_start + 8u < seq_end) {
      // Stage into register before barrier so sg=0..2 never race when chunk_len < 3.
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float carry = 0.0f;
      if (sg < 3u && valid_col) {
        carry = tg_moe[chunk_len + sg][lane];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 3u && valid_col) {
        tg_moe[sg][lane] = carry;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
      last_chunk_len = chunk_len;
    }
  }

  if (sg < 3u && valid_col) {
    const ulong ho_base = ulong(seq_idx) * 3ul * ulong(D);
    hist_out[ho_base + ulong(sg) * ulong(D) + col] = bfloat(tg_moe[last_chunk_len + sg][lane]);
  }
}

// Explicit kernel instantiations for prebuilt metallib lookup.
template [[host_name("inkling2_moe_gate_up_situ_nax_nvfp4_8")]]
kernel decltype(inkling2_moe_gate_up_situ_nax<8, false>) inkling2_moe_gate_up_situ_nax<8, false>;
template [[host_name("inkling2_moe_gate_up_situ_nax_nvfp4_32")]]
kernel decltype(inkling2_moe_gate_up_situ_nax<32, false>) inkling2_moe_gate_up_situ_nax<32, false>;
template [[host_name("inkling2_moe_gate_up_situ_nax_q8_8")]]
kernel decltype(inkling2_moe_gate_up_situ_nax<8, true>) inkling2_moe_gate_up_situ_nax<8, true>;
template [[host_name("inkling2_moe_gate_up_situ_nax_q8_32")]]
kernel decltype(inkling2_moe_gate_up_situ_nax<32, true>) inkling2_moe_gate_up_situ_nax<32, true>;

template [[host_name("inkling2_moe_down_nax_nvfp4_8")]]
kernel decltype(inkling2_moe_down_nax<8, false>) inkling2_moe_down_nax<8, false>;
template [[host_name("inkling2_moe_down_nax_nvfp4_32")]]
kernel decltype(inkling2_moe_down_nax<32, false>) inkling2_moe_down_nax<32, false>;
template [[host_name("inkling2_moe_down_nax_q8_8")]]
kernel decltype(inkling2_moe_down_nax<8, true>) inkling2_moe_down_nax<8, true>;
template [[host_name("inkling2_moe_down_nax_q8_32")]]
kernel decltype(inkling2_moe_down_nax<32, true>) inkling2_moe_down_nax<32, true>;

// ============================================================================
// 7. Metal 4 / NAX Single-Dispatch Unified Hybrid `m16` (NVFP4 & Sym-Q8_0)
//    & 1-Pass 0-ULP Coalesced Prefill Sym-Q8_0 NAX (`TileRows = 32`)
// ============================================================================
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

inline void stage_nvfp4_16_bf16(uint2 packed, uint8_t sb, threadgroup bfloat *dst) {
  threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
  const float s = inkling2_decode_fp8_e4m3_x16384(sb);
  half4 w[4];
  decode_nvfp4_16_half_unscaled(packed, w);
  dst4[0] = bfloat4(float4(w[0]) * s);
  dst4[1] = bfloat4(float4(w[1]) * s);
  dst4[2] = bfloat4(float4(w[2]) * s);
  dst4[3] = bfloat4(float4(w[3]) * s);
}

inline void stage_nvfp4_32_bf16(
    uint4 packed,
    uint8_t sb0,
    uint8_t sb1,
    threadgroup bfloat *dst) {
  threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
  const float s0 = inkling2_decode_fp8_e4m3_x16384(sb0);
  half4 w0[4];
  decode_nvfp4_16_half_unscaled(uint2(packed.x, packed.y), w0);
  dst4[0] = bfloat4(float4(w0[0]) * s0);
  dst4[1] = bfloat4(float4(w0[1]) * s0);
  dst4[2] = bfloat4(float4(w0[2]) * s0);
  dst4[3] = bfloat4(float4(w0[3]) * s0);

  const float s1 = inkling2_decode_fp8_e4m3_x16384(sb1);
  half4 w1[4];
  decode_nvfp4_16_half_unscaled(uint2(packed.z, packed.w), w1);
  dst4[4] = bfloat4(float4(w1[0]) * s1);
  dst4[5] = bfloat4(float4(w1[1]) * s1);
  dst4[6] = bfloat4(float4(w1[2]) * s1);
  dst4[7] = bfloat4(float4(w1[3]) * s1);
}

// 100% bit-exact unscaled int8 (`u8 ^ 0x80`) -> bfloat4 staging for 1-pass 0-ULP Sym-Q8_0 NAX.
inline void stage_sym_q8_16_bf16(uint4 p, threadgroup bfloat *dst) {
  threadgroup bfloat4 *dst4 = reinterpret_cast<threadgroup bfloat4 *>(dst);
  dst4[0] = bfloat4(as_type<char4>(p.x ^ 0x80808080u));
  dst4[1] = bfloat4(as_type<char4>(p.y ^ 0x80808080u));
  dst4[2] = bfloat4(as_type<char4>(p.z ^ 0x80808080u));
  dst4[3] = bfloat4(as_type<char4>(p.w ^ 0x80808080u));
}

// ----------------------------------------------------------------------------
// 7A. Unified Hybrid NVFP4 gate_up + SiTU (`tile_rows = 16`, `M = 9..32`)
//     Grid: (I / 16, total_tiles, 1), TG: (128, 1, 1), LPT `tile_lists[group.y]`.
//     - n_rows <= 3: 4-SG FMA SIMD (2-col X-reuse, 128B coalesced uint2, 0 barriers)
//     - n_rows >= 4: 128B full-cacheline (8 x uint4) Direct-Gather Coalesced NAX
//                    (`TSM = 16, TSN = 16, BK = 64, KS = 4 -> K_STEP = 256`).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_unified_nax_gate_up_situ_nvfp4_m16(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *tile_lists [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uchar *gu_w [[buffer(5)]],
    device const uint8_t *gu_s [[buffer(6)]],
    device const float *gu_outer [[buffer(7)]],
    device bfloat *hidden [[buffer(8)]],
    constant Inkling2MoeParams &p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->total_tiles) return;
  const uint I = p.intermediate;
  const uint n_off = group.x * 16u;
  if (n_off >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint n_groups = K >> 4u;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const ulong exp_row_base = ulong(t.expert) * ulong(I * 2u);
  const bool direct_gather = (p.flags & 16u) != 0u;
  const bool interleaved = (p.flags & 32u) != 0u;
  const bool round_bf16 = (p.flags & 8u) != 0u;
  const float outer_s = (p.flags & 2u) ? gu_outer[t.expert] : 1.0f;

  if (n_rows <= 3u) {
    const uint k_lane = lane & 15u;
    const uint r_id = lane >> 4u; // 0..1
    const uint col0 = n_off + sg * 4u + r_id * 2u;
    const uint col1 = col0 + 1u;
    const uint g_row0 = interleaved ? (2u * col0) : col0;
    const uint u_row0 = interleaved ? (2u * col0 + 1u) : (I + col0);
    const uint g_row1 = interleaved ? (2u * col1) : col1;
    const uint u_row1 = interleaved ? (2u * col1 + 1u) : (I + col1);

    const device uint2 *gw0 = reinterpret_cast<device const uint2 *>(gu_w) +
        (exp_row_base + g_row0) * ulong(n_groups);
    const device uint8_t *gs0 = gu_s + (exp_row_base + g_row0) * ulong(n_groups);
    const device uint2 *uw0 = reinterpret_cast<device const uint2 *>(gu_w) +
        (exp_row_base + u_row0) * ulong(n_groups);
    const device uint8_t *us0 = gu_s + (exp_row_base + u_row0) * ulong(n_groups);
    const device uint2 *gw1 = reinterpret_cast<device const uint2 *>(gu_w) +
        (exp_row_base + g_row1) * ulong(n_groups);
    const device uint8_t *gs1 = gu_s + (exp_row_base + g_row1) * ulong(n_groups);
    const device uint2 *uw1 = reinterpret_cast<device const uint2 *>(gu_w) +
        (exp_row_base + u_row1) * ulong(n_groups);
    const device uint8_t *us1 = gu_s + (exp_row_base + u_row1) * ulong(n_groups);

    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device uint4 *x0 = reinterpret_cast<device const uint4 *>(x + ulong(rx0) * K);
    const ulong out_tile_base = ulong(tile_row_base) * I;

    if (n_rows == 1u) {
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 16u) {
        const uint4 xa = x0[g * 2u], xb = x0[g * 2u + 1u];
        const uint2 p_g0 = gw0[g], p_u0 = uw0[g], p_g1 = gw1[g], p_u1 = uw1[g];
        const uint8_t s_g0 = gs0[g], s_u0 = us0[g], s_g1 = gs1[g], s_u1 = us1[g];
        half4 wv[4];
        decode_nvfp4_16_half_unscaled(p_g0, wv);
        ag0 = fma(inkling2_decode_fp8_e4m3_x16384(s_g0), dot_4x4_half_u4_fma(wv, xa, xb), ag0);
        decode_nvfp4_16_half_unscaled(p_u0, wv);
        au0 = fma(inkling2_decode_fp8_e4m3_x16384(s_u0), dot_4x4_half_u4_fma(wv, xa, xb), au0);
        decode_nvfp4_16_half_unscaled(p_g1, wv);
        ag1 = fma(inkling2_decode_fp8_e4m3_x16384(s_g1), dot_4x4_half_u4_fma(wv, xa, xb), ag1);
        decode_nvfp4_16_half_unscaled(p_u1, wv);
        au1 = fma(inkling2_decode_fp8_e4m3_x16384(s_u1), dot_4x4_half_u4_fma(wv, xa, xb), au1);
      }
      ag0 = moe_reduce_k_lanes<16>(ag0);
      au0 = moe_reduce_k_lanes<16>(au0);
      ag1 = moe_reduce_k_lanes<16>(ag1);
      au1 = moe_reduce_k_lanes<16>(au1);
      if (k_lane == 0u) {
        hidden[out_tile_base + col0] = inkling2_moe_situ_epilogue(
            ag0, au0, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + col1] = inkling2_moe_situ_epilogue(
            ag1, au1, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
      }
    } else if (n_rows == 2u) {
      const uint rx1 = direct_gather ? routes[tile_row_base + 1u] : (tile_row_base + 1u);
      const device uint4 *x1 = reinterpret_cast<device const uint4 *>(x + ulong(rx1) * K);
      float ag00 = 0.0f, au00 = 0.0f, ag01 = 0.0f, au01 = 0.0f;
      float ag10 = 0.0f, au10 = 0.0f, ag11 = 0.0f, au11 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 16u) {
        const uint4 xa0 = x0[g * 2u], xb0 = x0[g * 2u + 1u];
        const uint4 xa1 = x1[g * 2u], xb1 = x1[g * 2u + 1u];
        half4 wv[4];
        float s;
        s = inkling2_decode_fp8_e4m3_x16384(gs0[g]);
        decode_nvfp4_16_half_unscaled(gw0[g], wv);
        ag00 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), ag00);
        ag01 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), ag01);
        s = inkling2_decode_fp8_e4m3_x16384(us0[g]);
        decode_nvfp4_16_half_unscaled(uw0[g], wv);
        au00 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), au00);
        au01 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), au01);
        s = inkling2_decode_fp8_e4m3_x16384(gs1[g]);
        decode_nvfp4_16_half_unscaled(gw1[g], wv);
        ag10 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), ag10);
        ag11 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), ag11);
        s = inkling2_decode_fp8_e4m3_x16384(us1[g]);
        decode_nvfp4_16_half_unscaled(uw1[g], wv);
        au10 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), au10);
        au11 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), au11);
      }
      ag00 = moe_reduce_k_lanes<16>(ag00); au00 = moe_reduce_k_lanes<16>(au00);
      ag01 = moe_reduce_k_lanes<16>(ag01); au01 = moe_reduce_k_lanes<16>(au01);
      ag10 = moe_reduce_k_lanes<16>(ag10); au10 = moe_reduce_k_lanes<16>(au10);
      ag11 = moe_reduce_k_lanes<16>(ag11); au11 = moe_reduce_k_lanes<16>(au11);
      if (k_lane == 0u) {
        hidden[out_tile_base + col0] = inkling2_moe_situ_epilogue(
            ag00, au00, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + I + col0] = inkling2_moe_situ_epilogue(
            ag01, au01, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + col1] = inkling2_moe_situ_epilogue(
            ag10, au10, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + I + col1] = inkling2_moe_situ_epilogue(
            ag11, au11, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
      }
    } else {
      const uint rx1 = direct_gather ? routes[tile_row_base + 1u] : (tile_row_base + 1u);
      const uint rx2 = direct_gather ? routes[tile_row_base + 2u] : (tile_row_base + 2u);
      const device uint4 *x1 = reinterpret_cast<device const uint4 *>(x + ulong(rx1) * K);
      const device uint4 *x2 = reinterpret_cast<device const uint4 *>(x + ulong(rx2) * K);
      for (uint c_it = 0u; c_it < 2u; ++c_it) {
        const uint col = (c_it == 0u) ? col0 : col1;
        const device uint2 *gw = (c_it == 0u) ? gw0 : gw1;
        const device uint8_t *gs = (c_it == 0u) ? gs0 : gs1;
        const device uint2 *uw = (c_it == 0u) ? uw0 : uw1;
        const device uint8_t *us = (c_it == 0u) ? us0 : us1;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
        for (uint g = k_lane; g < n_groups; g += 16u) {
          const uint4 xa0 = x0[g * 2u], xb0 = x0[g * 2u + 1u];
          const uint4 xa1 = x1[g * 2u], xb1 = x1[g * 2u + 1u];
          const uint4 xa2 = x2[g * 2u], xb2 = x2[g * 2u + 1u];
          half4 wv[4];
          float s = inkling2_decode_fp8_e4m3_x16384(gs[g]);
          decode_nvfp4_16_half_unscaled(gw[g], wv);
          ag0 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), ag0);
          ag1 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), ag1);
          ag2 = fma(s, dot_4x4_half_u4_fma(wv, xa2, xb2), ag2);
          s = inkling2_decode_fp8_e4m3_x16384(us[g]);
          decode_nvfp4_16_half_unscaled(uw[g], wv);
          au0 = fma(s, dot_4x4_half_u4_fma(wv, xa0, xb0), au0);
          au1 = fma(s, dot_4x4_half_u4_fma(wv, xa1, xb1), au1);
          au2 = fma(s, dot_4x4_half_u4_fma(wv, xa2, xb2), au2);
        }
        ag0 = moe_reduce_k_lanes<16>(ag0); au0 = moe_reduce_k_lanes<16>(au0);
        ag1 = moe_reduce_k_lanes<16>(ag1); au1 = moe_reduce_k_lanes<16>(au1);
        ag2 = moe_reduce_k_lanes<16>(ag2); au2 = moe_reduce_k_lanes<16>(au2);
        if (k_lane == 0u) {
          hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
              ag0, au0, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
          hidden[out_tile_base + I + col] = inkling2_moe_situ_epilogue(
              ag1, au1, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
          hidden[out_tile_base + 2ul * I + col] = inkling2_moe_situ_epilogue(
              ag2, au2, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
        }
      }
    }
    return;
  }

  // NAX path (n_rows >= 4): 128B full-cacheline (8 x uint4) Direct-Gather Coalesced NAX, K_STEP=256.
  constexpr int TSM = 16;
  constexpr int TSN = 16;
  constexpr int BK = 64;
  constexpr int STRIDE_W = 264;
  constexpr int STRIDE_X = 264;
  alignas(16) threadgroup bfloat stage_x[TSM * STRIDE_X]; // 8,448 B
  alignas(16) threadgroup bfloat stage_w[TSN * STRIDE_W]; // 8,448 B
  threadgroup uint tg_rx[TSM];

  if (tid < uint(TSM)) {
    tg_rx[tid] = (tid < n_rows)
        ? (direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid))
        : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_u4_stride = ulong(K >> 5u);
  const ulong row_s_stride = ulong(n_groups);
  const uint r_load = tid >> 3u; // 0..15
  const uint c8 = tid & 7u;      // 0..7 x uint4 = 128B full cacheline
  const uint g_row = interleaved ? (2u * (n_off + r_load)) : (n_off + r_load);
  const uint u_row = interleaved ? (2u * (n_off + r_load) + 1u) : (I + n_off + r_load);
  const device uint4 *gw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + g_row) * row_u4_stride;
  const device uint8_t *gs_row = gu_s + (exp_row_base + g_row) * row_s_stride;
  const device uint4 *uw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + u_row) * row_u4_stride;
  const device uint8_t *us_row = gu_s + (exp_row_base + u_row) * row_s_stride;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc = matmul2d_descriptor(
      TSM, TSN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;
  tg_b_t tA(stage_x + int(sg) * BK, extents_t(BK, TSM), strides_t{1, STRIDE_X});
  tg_b_t tB(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  auto a_sl = tA.template slice<BK, TSM>(0, 0);
  auto b_sl = tB.template slice<BK, TSN>(0, 0);
  auto acc_g = op.template get_destination_cooperative_tensor<decltype(a_sl), decltype(b_sl), float>();
  auto acc_u = op.template get_destination_cooperative_tensor<decltype(a_sl), decltype(b_sl), float>();
  #pragma unroll
  for (ushort i = 0; i < acc_g.get_capacity(); ++i) {
    acc_g[i] = 0.0f;
    acc_u[i] = 0.0f;
  }

  const uint n_ksteps = K >> 8u;
  const uint dst_w_off = r_load * uint(STRIDE_W) + c8 * 32u;
  // Zero-fill unused padding rows `n_rows..TSM` in `stage_x` once so uninitialized
  // threadgroup SRAM (potentially NaN/Inf) never enters the NAX matmul2d op.
  for (uint row = n_rows + (tid >> 4u); row < uint(TSM); row += 8u) {
    const uint xc = (tid & 15u) * 16u;
    threadgroup uint4 *dst =
        reinterpret_cast<threadgroup uint4 *>(stage_x + row * uint(STRIDE_X) + xc);
    dst[0] = uint4(0u);
    dst[1] = uint4(0u);
  }
  uint4 g_pkt = uint4(0u);
  uint8_t gs0 = 0u, gs1 = 0u;
  if (n_ksteps > 0u) {
    g_pkt = gw_u4[c8];
    gs0 = gs_row[c8 * 2u];
    gs1 = gs_row[c8 * 2u + 1u];
  }

  for (uint ks = 0u; ks < n_ksteps; ++ks) {
    const uint k_off = ks << 8u;
    for (uint row = (tid >> 4u); row < n_rows; row += 8u) {
      const uint xc = (tid & 15u) * 16u;
      const device uint4 *src =
          reinterpret_cast<device const uint4 *>(x + ulong(tg_rx[row]) * K + k_off + xc);
      threadgroup uint4 *dst =
          reinterpret_cast<threadgroup uint4 *>(stage_x + row * uint(STRIDE_X) + xc);
      dst[0] = src[0];
      dst[1] = src[1];
    }
    stage_nvfp4_32_bf16(g_pkt, gs0, gs1, stage_w + dst_w_off);
    const uint4 u_pkt = uw_u4[ks * 8u + c8];
    const uint8_t us0 = us_row[ks * 16u + c8 * 2u];
    const uint8_t us1 = us_row[ks * 16u + c8 * 2u + 1u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_sl, b_sl, acc_g);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    stage_nvfp4_32_bf16(u_pkt, us0, us1, stage_w + dst_w_off);
    if (ks + 1u < n_ksteps) {
      g_pkt = gw_u4[(ks + 1u) * 8u + c8];
      gs0 = gs_row[(ks + 1u) * 16u + c8 * 2u];
      gs1 = gs_row[(ks + 1u) * 16u + c8 * 2u + 1u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op.run(a_sl, b_sl, acc_u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float *part = reinterpret_cast<threadgroup float *>(stage_w);
  tg_f_t tPg(part + sg * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
  acc_g.store(tPg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * uint(TSN);
  const uint sp = uint(TSM * TSN);
  threadgroup float *gate_sum = reinterpret_cast<threadgroup float *>(stage_x);
  for (uint idx = tid; idx < total_out; idx += 128u) {
    gate_sum[idx] = (part[idx] + part[sp + idx]) + (part[2u * sp + idx] + part[3u * sp + idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  acc_u.store(tPg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong out_tile_base = ulong(tile_row_base) * I + n_off;
  const uint total_pad = uint(TSM * TSN);
  for (uint idx = tid; idx < total_pad; idx += 128u) {
    const ulong dst_idx = out_tile_base + ulong(idx >> 4u) * I + (idx & 15u);
    if (idx < total_out) {
      const float gv = gate_sum[idx];
      const float uv = (part[idx] + part[sp + idx]) + (part[2u * sp + idx] + part[3u * sp + idx]);
      hidden[dst_idx] = inkling2_moe_situ_epilogue(
          gv, uv, outer_s, p.gate_softcap, p.up_softcap, round_bf16);
    } else {
      hidden[dst_idx] = bfloat(0.0f);
    }
  }
}

// ----------------------------------------------------------------------------
// 7B. Unified Hybrid NVFP4 down_proj (`tile_rows = 16`, `M = 9..32`)
//     Grid: (D / 16, total_tiles, 1), TG: (128, 1, 1), LPT `tile_lists[group.y]`.
//     - n_rows <= 3: 4-SG FMA SIMD (3x prefetch + tail on r=1, 0 barriers)
//     - n_rows >= 4: Double-buffered Coalesced NAX (`TSM = 16, TSN = 16, BK = 32, K_STEP = 128`).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_unified_nax_down_nvfp4_m16(
    device const bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *tile_lists [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const uint8_t *dn_s [[buffer(5)]],
    device bfloat *projected [[buffer(6)]],
    constant Inkling2MoeParams &p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= count->total_tiles) return;
  const uint D = p.hidden;
  const uint n_off = group.x * 16u;
  if (n_off >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint n_groups = K >> 4u;
  const uint tile_row_base = tile_idx * p.tile_rows;

  if (n_rows <= 3u) {
    const uint k_lane = lane & 7u;
    const uint r_id = lane >> 3u; // 0..3
    const uint col = n_off + sg * 4u + r_id;
    if (col >= D) return;
    const ulong full_row = ulong(t.expert) * ulong(D) + col;
    const device uint2 *w_u2 =
        reinterpret_cast<device const uint2 *>(dn_w) + full_row * ulong(n_groups);
    const device uint8_t *s_row = dn_s + full_row * ulong(n_groups);
    const device uint4 *h_base =
        reinterpret_cast<device const uint4 *>(hidden + ulong(tile_row_base) * K);
    const uint hs = K >> 3u;
    const ulong out_base = ulong(tile_row_base) * D + col;

    if (n_rows == 1u) {
      float a0 = 0.0f;
      uint g = k_lane;
      for (; g + 16u < n_groups; g += 24u) {
        const uint g1 = g + 8u, g2 = g + 16u;
        const uint2 wp0 = w_u2[g], wp1 = w_u2[g1], wp2 = w_u2[g2];
        const uint8_t sb0 = s_row[g], sb1 = s_row[g1], sb2 = s_row[g2];
        const uint4 xa0 = h_base[g * 2u], xb0 = h_base[g * 2u + 1u];
        const uint4 xa1 = h_base[g1 * 2u], xb1 = h_base[g1 * 2u + 1u];
        const uint4 xa2 = h_base[g2 * 2u], xb2 = h_base[g2 * 2u + 1u];
        half4 wv[4];
        decode_nvfp4_16_half_unscaled(wp0, wv);
        a0 = fma(inkling2_decode_fp8_e4m3_x16384(sb0), dot_4x4_half_u4_fma(wv, xa0, xb0), a0);
        decode_nvfp4_16_half_unscaled(wp1, wv);
        a0 = fma(inkling2_decode_fp8_e4m3_x16384(sb1), dot_4x4_half_u4_fma(wv, xa1, xb1), a0);
        decode_nvfp4_16_half_unscaled(wp2, wv);
        a0 = fma(inkling2_decode_fp8_e4m3_x16384(sb2), dot_4x4_half_u4_fma(wv, xa2, xb2), a0);
      }
      for (; g < n_groups; g += 8u) {
        half4 wv[4];
        decode_nvfp4_16_half_unscaled(w_u2[g], wv);
        a0 = fma(
            inkling2_decode_fp8_e4m3_x16384(s_row[g]),
            dot_4x4_half_u4_fma(wv, h_base[g * 2u], h_base[g * 2u + 1u]),
            a0);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      if (k_lane == 0u) projected[out_base] = bfloat(a0);
    } else if (n_rows == 2u) {
      float a0 = 0.0f, a1 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint2 wp = w_u2[g];
        const float s = inkling2_decode_fp8_e4m3_x16384(s_row[g]);
        half4 wv[4];
        decode_nvfp4_16_half_unscaled(wp, wv);
        a0 = fma(s, dot_4x4_half_u4_fma(wv, h_base[g * 2u], h_base[g * 2u + 1u]), a0);
        a1 = fma(s, dot_4x4_half_u4_fma(wv, h_base[hs + g * 2u], h_base[hs + g * 2u + 1u]), a1);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      a1 = moe_reduce_k_lanes<8>(a1);
      if (k_lane == 0u) {
        projected[out_base] = bfloat(a0);
        projected[out_base + D] = bfloat(a1);
      }
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint2 wp = w_u2[g];
        const float s = inkling2_decode_fp8_e4m3_x16384(s_row[g]);
        half4 wv[4];
        decode_nvfp4_16_half_unscaled(wp, wv);
        a0 = fma(s, dot_4x4_half_u4_fma(wv, h_base[g * 2u], h_base[g * 2u + 1u]), a0);
        a1 = fma(s, dot_4x4_half_u4_fma(wv, h_base[hs + g * 2u], h_base[hs + g * 2u + 1u]), a1);
        a2 = fma(
            s, dot_4x4_half_u4_fma(wv, h_base[2u * hs + g * 2u], h_base[2u * hs + g * 2u + 1u]), a2);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      a1 = moe_reduce_k_lanes<8>(a1);
      a2 = moe_reduce_k_lanes<8>(a2);
      if (k_lane == 0u) {
        projected[out_base] = bfloat(a0);
        projected[out_base + D] = bfloat(a1);
        projected[out_base + 2ul * D] = bfloat(a2);
      }
    }
    return;
  }

  // NAX path (n_rows >= 4): double-buffered coalesced NAX (`K_STEP = 128`, 9 iters at I=1152).
  constexpr int TSM = 16;
  constexpr int TSN = 16;
  constexpr int BK = 32;
  constexpr int STRIDE_W = 136;
  constexpr uint BUF_ELEMS = uint(TSN * STRIDE_W);
  alignas(16) threadgroup bfloat stage_w[2 * BUF_ELEMS]; // 8,704 B

  const uint r_load = tid >> 3u;
  const uint c8 = tid & 7u;
  const ulong full_row = ulong(t.expert) * ulong(D) + n_off + r_load;
  const device uint2 *w_u2 =
      reinterpret_cast<device const uint2 *>(dn_w) + full_row * ulong(n_groups);
  const device uint8_t *s_row = dn_s + full_row * ulong(n_groups);
  device bfloat *x_tile = const_cast<device bfloat *>(hidden) + ulong(tile_row_base) * K;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc = matmul2d_descriptor(
      TSM, TSN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;
  dev_b_t tA(x_tile, extents_t(int(K), TSM), strides_t{1, int(K)});
  tg_b_t tB0(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  tg_b_t tB1(stage_w + int(BUF_ELEMS) + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  auto a0 = tA.template slice<BK, TSM>(0, 0);
  auto b0 = tB0.template slice<BK, TSN>(0, 0);
  auto b1 = tB1.template slice<BK, TSN>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  #pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

  const uint dst_off = r_load * uint(STRIDE_W) + c8 * 16u;
  if (n_groups > 0u) {
    stage_nvfp4_16_bf16(w_u2[c8], s_row[c8], stage_w + dst_off);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint g_base = 0u, buf = 0u; g_base < n_groups; g_base += 8u, buf ^= 1u) {
    uint2 p_next = uint2(0u);
    uint8_t s_next = 0u;
    if (g_base + 8u < n_groups) {
      p_next = w_u2[g_base + 8u + c8];
      s_next = s_row[g_base + 8u + c8];
    }
    auto av = tA.template slice<BK, TSM>(int(g_base * 16u + sg * uint(BK)), 0);
    if (buf == 0u) op.run(av, b0, acc);
    else op.run(av, b1, acc);
    if (g_base + 8u < n_groups) {
      stage_nvfp4_16_bf16(p_next, s_next, stage_w + (buf ^ 1u) * BUF_ELEMS + dst_off);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *parts = reinterpret_cast<threadgroup float *>(stage_w);
  tg_f_t tP(parts + sg * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
  acc.store(tP);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * uint(TSN);
  const ulong out_tile_base = ulong(tile_row_base) * D + n_off;
  const uint stride_p = uint(TSM * TSN);
  for (uint idx = tid; idx < total_out; idx += 128u) {
    const uint r = idx >> 4u;
    const uint c = idx & 15u;
    const float v =
        (parts[idx] + parts[stride_p + idx]) + (parts[2u * stride_p + idx] + parts[3u * stride_p + idx]);
    projected[out_tile_base + ulong(r) * D + c] = bfloat(v);
  }
}

// ----------------------------------------------------------------------------
// 7C. Unified Hybrid 1-Pass 0-ULP Sym-Q8_0 gate_up + SiTU (`tile_rows = 16`, `M = 9..32`)
//     Grid: (I / 16, total_tiles, 1), TG: (128, 1, 1), LPT `tile_lists[group.y]`.
//     - n_rows <= 3: 4-SG FMA SIMD (4 cols/SG, kLanes=8 -> 256B coalesced, 0 barriers)
//     - n_rows >= 4: 1-Pass 0-ULP 128B full-cacheline Direct-Gather NAX
//                    (`mode::multiply` + `fma(Dtmp, scale_f16, Dacc)`).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_unified_nax_gate_up_situ_q8_m16(
    device const bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *tile_lists [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uint *routes [[buffer(4)]],
    device const uchar *gu_w [[buffer(5)]],
    device const half *gu_s [[buffer(6)]],
    device const uchar *gu_b [[buffer(7)]],
    device bfloat *hidden [[buffer(8)]],
    constant Inkling2MoeParams &p [[buffer(9)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)gu_b;
  if (group.y >= count->total_tiles) return;
  const uint I = p.intermediate;
  const uint n_off = group.x * 16u;
  if (n_off >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint n_groups = K >> 5u;
  const uint tile_row_base = tile_idx * p.tile_rows;
  const ulong exp_row_base = ulong(t.expert) * ulong(I * 2u);
  const bool direct_gather = (p.flags & 16u) != 0u;
  const bool interleaved = (p.flags & 32u) != 0u;
  const bool round_bf16 = (p.flags & 8u) != 0u;

  if (n_rows <= 3u) {
    const uint k_lane = lane & 7u;
    const uint r_id = lane >> 3u; // 0..3
    const uint col = n_off + sg * 4u + r_id;
    const uint g_row = interleaved ? (2u * col) : col;
    const uint u_row = interleaved ? (2u * col + 1u) : (I + col);
    const ulong row_u4_stride = ulong(n_groups) * 2ul;

    const device uint4 *gw_u4 =
        reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + g_row) * row_u4_stride;
    const device half *gs_row = gu_s + (exp_row_base + g_row) * ulong(n_groups);
    const device uint4 *uw_u4 =
        reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + u_row) * row_u4_stride;
    const device half *us_row = gu_s + (exp_row_base + u_row) * ulong(n_groups);

    const uint rx0 = direct_gather ? routes[tile_row_base] : tile_row_base;
    const device uint4 *xp0 = reinterpret_cast<device const uint4 *>(x + ulong(rx0) * K);
    const ulong out_tile_base = ulong(tile_row_base) * I;

    if (n_rows == 1u) {
      float ag0 = 0.0f, au0 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 gp0 = gw_u4[g * 2u], gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u], up1 = uw_u4[g * 2u + 1u];
        const float gs = float(gs_row[g]), us = float(us_row[g]);
        const ulong off = ulong(g) * 4ul;
        const uint4 x01 = xp0[off], x23 = xp0[off + 1ul], x45 = xp0[off + 2ul], x67 = xp0[off + 3ul];
        ag0 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag0);
        au0 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au0);
      }
      ag0 = moe_reduce_k_lanes<8>(ag0);
      au0 = moe_reduce_k_lanes<8>(au0);
      if (k_lane == 0u) {
        hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
            ag0, au0, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
      }
    } else if (n_rows == 2u) {
      const uint rx1 = direct_gather ? routes[tile_row_base + 1u] : (tile_row_base + 1u);
      const device uint4 *xp1 = reinterpret_cast<device const uint4 *>(x + ulong(rx1) * K);
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 gp0 = gw_u4[g * 2u], gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u], up1 = uw_u4[g * 2u + 1u];
        const float gs = float(gs_row[g]), us = float(us_row[g]);
        const ulong off = ulong(g) * 4ul;
        {
          const uint4 x01 = xp0[off], x23 = xp0[off + 1ul], x45 = xp0[off + 2ul], x67 = xp0[off + 3ul];
          ag0 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag0);
          au0 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au0);
        }
        {
          const uint4 x01 = xp1[off], x23 = xp1[off + 1ul], x45 = xp1[off + 2ul], x67 = xp1[off + 3ul];
          ag1 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag1);
          au1 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au1);
        }
      }
      ag0 = moe_reduce_k_lanes<8>(ag0); au0 = moe_reduce_k_lanes<8>(au0);
      ag1 = moe_reduce_k_lanes<8>(ag1); au1 = moe_reduce_k_lanes<8>(au1);
      if (k_lane == 0u) {
        hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
            ag0, au0, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + I + col] = inkling2_moe_situ_epilogue(
            ag1, au1, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
      }
    } else {
      const uint rx1 = direct_gather ? routes[tile_row_base + 1u] : (tile_row_base + 1u);
      const uint rx2 = direct_gather ? routes[tile_row_base + 2u] : (tile_row_base + 2u);
      const device uint4 *xp1 = reinterpret_cast<device const uint4 *>(x + ulong(rx1) * K);
      const device uint4 *xp2 = reinterpret_cast<device const uint4 *>(x + ulong(rx2) * K);
      float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 gp0 = gw_u4[g * 2u], gp1 = gw_u4[g * 2u + 1u];
        const uint4 up0 = uw_u4[g * 2u], up1 = uw_u4[g * 2u + 1u];
        const float gs = float(gs_row[g]), us = float(us_row[g]);
        const ulong off = ulong(g) * 4ul;
        {
          const uint4 x01 = xp0[off], x23 = xp0[off + 1ul], x45 = xp0[off + 2ul], x67 = xp0[off + 3ul];
          ag0 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag0);
          au0 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au0);
        }
        {
          const uint4 x01 = xp1[off], x23 = xp1[off + 1ul], x45 = xp1[off + 2ul], x67 = xp1[off + 3ul];
          ag1 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag1);
          au1 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au1);
        }
        {
          const uint4 x01 = xp2[off], x23 = xp2[off + 1ul], x45 = xp2[off + 2ul], x67 = xp2[off + 3ul];
          ag2 = fma(gs, dot_q8_sym_32_regs_fma(gp0, gp1, x01, x23, x45, x67), ag2);
          au2 = fma(us, dot_q8_sym_32_regs_fma(up0, up1, x01, x23, x45, x67), au2);
        }
      }
      ag0 = moe_reduce_k_lanes<8>(ag0); au0 = moe_reduce_k_lanes<8>(au0);
      ag1 = moe_reduce_k_lanes<8>(ag1); au1 = moe_reduce_k_lanes<8>(au1);
      ag2 = moe_reduce_k_lanes<8>(ag2); au2 = moe_reduce_k_lanes<8>(au2);
      if (k_lane == 0u) {
        hidden[out_tile_base + col] = inkling2_moe_situ_epilogue(
            ag0, au0, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + I + col] = inkling2_moe_situ_epilogue(
            ag1, au1, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
        hidden[out_tile_base + 2ul * I + col] = inkling2_moe_situ_epilogue(
            ag2, au2, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
      }
    }
    return;
  }

  // NAX path (n_rows >= 4): 1-pass 0-ULP Direct-Gather 128B-Coalesced Sym-Q8_0 NAX.
  constexpr int TSM = 16;
  constexpr int TSN = 16;
  constexpr int BK = 32;
  constexpr int STRIDE_W = 136;
  constexpr int STRIDE_X = 136;
  alignas(16) threadgroup bfloat stage_x[TSM * STRIDE_X]; // 4,352 B
  alignas(16) threadgroup bfloat stage_w[TSN * STRIDE_W]; // 4,352 B
  alignas(16) threadgroup float stage_s[4 * TSN];         // 256 B
  threadgroup uint tg_rx[TSM];

  if (tid < uint(TSM)) {
    tg_rx[tid] = (tid < n_rows)
        ? (direct_gather ? routes[tile_row_base + tid] : (tile_row_base + tid))
        : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const uint r = tid >> 3u;     // 0..15
  const uint c8 = tid & 7u;     // 0..7 x uint4 = 128B full cacheline
  const uint g4 = c8 >> 1u;     // 0..3
  const uint half_g = c8 & 1u;  // 0..1
  const uint g_row = interleaved ? (2u * (n_off + r)) : (n_off + r);
  const uint u_row = interleaved ? (2u * (n_off + r) + 1u) : (I + n_off + r);
  const device uint4 *gw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + g_row) * row_u4_stride;
  const device half *gs_row = gu_s + (exp_row_base + g_row) * ulong(n_groups);
  const device uint4 *uw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + u_row) * row_u4_stride;
  const device half *us_row = gu_s + (exp_row_base + u_row) * ulong(n_groups);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc_mul = matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

  tg_b_t tA(stage_x + int(sg) * BK, extents_t(BK, TSM), strides_t{1, STRIDE_X});
  tg_b_t tB(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  auto a_sl = tA.template slice<BK, TSM>(0, 0);
  auto b_sl = tB.template slice<BK, TSN>(0, 0);
  auto Dacc_g = op_mul.template get_destination_cooperative_tensor<decltype(a_sl), decltype(b_sl), float>();
  auto Dacc_u = op_mul.template get_destination_cooperative_tensor<decltype(a_sl), decltype(b_sl), float>();
  auto Dtmp = op_mul.template get_destination_cooperative_tensor<decltype(a_sl), decltype(b_sl), float>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc_g.get_capacity(); ++i) {
    Dacc_g[i] = 0.0f;
    Dacc_u[i] = 0.0f;
  }

  const uint dst_w_off = r * uint(STRIDE_W) + c8 * 16u;
  // Zero-fill unused padding rows `n_rows..TSM` in `stage_x` once so uninitialized
  // threadgroup SRAM (potentially NaN/Inf) never enters the NAX matmul2d op.
  for (uint row = n_rows + (tid >> 4u); row < uint(TSM); row += 8u) {
    const uint xc = (tid & 15u) * 8u;
    *reinterpret_cast<threadgroup uint4 *>(stage_x + row * uint(STRIDE_X) + xc) = uint4(0u);
  }
  uint4 g_pkt = uint4(0u);
  float g_sc = 0.0f;
  if (n_groups > 0u) {
    g_pkt = gw_u4[c8];
    if (half_g == 0u) g_sc = float(gs_row[g4]);
  }

  for (uint g_base = 0u; g_base < n_groups; g_base += 4u) {
    for (uint row = (tid >> 4u); row < n_rows; row += 8u) {
      const uint xc = (tid & 15u) * 8u;
      *reinterpret_cast<threadgroup uint4 *>(stage_x + row * uint(STRIDE_X) + xc) =
          *reinterpret_cast<device const uint4 *>(x + ulong(tg_rx[row]) * K + g_base * 32u + xc);
    }
    stage_sym_q8_16_bf16(g_pkt, stage_w + dst_w_off);
    if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = g_sc;
    const uint4 u_pkt = uw_u4[g_base * 2u + c8];
    const float u_sc = (half_g == 0u) ? float(us_row[g_base + g4]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, Dtmp);
    const threadgroup float *sc_ptr = stage_s + sg * uint(TSN);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc_g.get_capacity(); ++i) {
      const auto idx = Dtmp.get_multidimensional_index(i);
      Dacc_g[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc_g[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    stage_sym_q8_16_bf16(u_pkt, stage_w + dst_w_off);
    if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = u_sc;
    if (g_base + 4u < n_groups) {
      g_pkt = gw_u4[(g_base + 4u) * 2u + c8];
      if (half_g == 0u) g_sc = float(gs_row[g_base + 4u + g4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    op_mul.run(a_sl, b_sl, Dtmp);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc_u.get_capacity(); ++i) {
      const auto idx = Dtmp.get_multidimensional_index(i);
      Dacc_u[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc_u[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float *part = reinterpret_cast<threadgroup float *>(stage_w);
  tg_f_t tPg(part + sg * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
  Dacc_g.store(tPg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * uint(TSN);
  const uint sp = uint(TSM * TSN);
  threadgroup float *gate_sum = reinterpret_cast<threadgroup float *>(stage_x);
  for (uint idx = tid; idx < total_out; idx += 128u) {
    gate_sum[idx] = (part[idx] + part[sp + idx]) + (part[2u * sp + idx] + part[3u * sp + idx]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  Dacc_u.store(tPg);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong out_tile_base = ulong(tile_row_base) * I + n_off;
  const uint total_pad = uint(TSM * TSN);
  for (uint idx = tid; idx < total_pad; idx += 128u) {
    const ulong dst_idx = out_tile_base + ulong(idx >> 4u) * I + (idx & 15u);
    if (idx < total_out) {
      const float gv = gate_sum[idx];
      const float uv = (part[idx] + part[sp + idx]) + (part[2u * sp + idx] + part[3u * sp + idx]);
      hidden[dst_idx] = inkling2_moe_situ_epilogue(
          gv, uv, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
    } else {
      hidden[dst_idx] = bfloat(0.0f);
    }
  }
}

// ----------------------------------------------------------------------------
// 7D. Unified Hybrid 1-Pass 0-ULP Sym-Q8_0 down_proj (`tile_rows = 16`, `M = 9..32`)
//     Grid: (D / 16, total_tiles, 1), TG: (128, 1, 1), LPT `tile_lists[group.y]`.
//     - n_rows <= 3: 4-SG FMA SIMD (4 cols/SG, kLanes=8 -> 256B coalesced, 0 barriers)
//     - n_rows >= 4: Double-buffered 1-Pass 0-ULP 128B-Coalesced NAX (`K_STEP = 128`).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_unified_nax_down_q8_m16(
    device const bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *tile_lists [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const half *dn_s [[buffer(5)]],
    device const uchar *dn_b [[buffer(6)]],
    device bfloat *projected [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)dn_b;
  if (group.y >= count->total_tiles) return;
  const uint D = p.hidden;
  const uint n_off = group.x * 16u;
  if (n_off >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint tile_row_base = tile_idx * p.tile_rows;

  if (n_rows <= 3u) {
    const uint k_lane = lane & 7u;
    const uint r_id = lane >> 3u; // 0..3
    const uint col = n_off + sg * 4u + r_id;
    const ulong full_row = ulong(t.expert) * ulong(D) + col;
    const device uint4 *w_u4 =
        reinterpret_cast<device const uint4 *>(dn_w) + full_row * ulong(n_groups * 2u);
    const device half *s_row = dn_s + full_row * ulong(n_groups);
    const device uint4 *h_base =
        reinterpret_cast<device const uint4 *>(hidden + ulong(tile_row_base) * K);
    const ulong hs = ulong(K >> 3u);
    const ulong out_base = ulong(tile_row_base) * D + col;

    if (n_rows == 1u) {
      float a0 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 p0 = w_u4[g * 2u], p1 = w_u4[g * 2u + 1u];
        const float sc = float(s_row[g]);
        const ulong off = ulong(g) * 4ul;
        a0 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off], h_base[off + 1ul], h_base[off + 2ul], h_base[off + 3ul]),
            a0);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      if (k_lane == 0u) projected[out_base] = bfloat(a0);
    } else if (n_rows == 2u) {
      float a0 = 0.0f, a1 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 p0 = w_u4[g * 2u], p1 = w_u4[g * 2u + 1u];
        const float sc = float(s_row[g]);
        const ulong off = ulong(g) * 4ul;
        a0 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off], h_base[off + 1ul], h_base[off + 2ul], h_base[off + 3ul]),
            a0);
        const ulong off1 = hs + off;
        a1 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off1], h_base[off1 + 1ul], h_base[off1 + 2ul], h_base[off1 + 3ul]),
            a1);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      a1 = moe_reduce_k_lanes<8>(a1);
      if (k_lane == 0u) {
        projected[out_base] = bfloat(a0);
        projected[out_base + D] = bfloat(a1);
      }
    } else {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const uint4 p0 = w_u4[g * 2u], p1 = w_u4[g * 2u + 1u];
        const float sc = float(s_row[g]);
        const ulong off = ulong(g) * 4ul;
        a0 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off], h_base[off + 1ul], h_base[off + 2ul], h_base[off + 3ul]),
            a0);
        const ulong off1 = hs + off;
        a1 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off1], h_base[off1 + 1ul], h_base[off1 + 2ul], h_base[off1 + 3ul]),
            a1);
        const ulong off2 = 2ul * hs + off;
        a2 = fma(
            sc,
            dot_q8_sym_32_regs_fma(
                p0, p1, h_base[off2], h_base[off2 + 1ul], h_base[off2 + 2ul], h_base[off2 + 3ul]),
            a2);
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      a1 = moe_reduce_k_lanes<8>(a1);
      a2 = moe_reduce_k_lanes<8>(a2);
      if (k_lane == 0u) {
        projected[out_base] = bfloat(a0);
        projected[out_base + D] = bfloat(a1);
        projected[out_base + 2ul * D] = bfloat(a2);
      }
    }
    return;
  }

  // NAX path (n_rows >= 4): double-buffered 1-pass 0-ULP 128B-coalesced Sym-Q8_0 NAX.
  constexpr int TSM = 16;
  constexpr int TSN = 16;
  constexpr int BK = 32;
  constexpr int STRIDE_W = 136;
  constexpr uint BUF_ELEMS = uint(TSN * STRIDE_W);
  alignas(16) threadgroup bfloat stage_w[2 * BUF_ELEMS]; // 8,704 B
  alignas(16) threadgroup float stage_s[2 * 4 * TSN];    // 512 B

  const uint r = tid >> 3u;
  const uint c8 = tid & 7u;
  const uint g4 = c8 >> 1u;
  const uint half_g = c8 & 1u;
  const ulong full_row = ulong(t.expert) * ulong(D) + n_off + r;
  const device uint4 *w_u4 =
      reinterpret_cast<device const uint4 *>(dn_w) + full_row * ulong(n_groups * 2u);
  const device half *s_row = dn_s + full_row * ulong(n_groups);
  device bfloat *x_tile = const_cast<device bfloat *>(hidden) + ulong(tile_row_base) * K;

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc_mul = matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

  dev_b_t tA(x_tile, extents_t(int(K), TSM), strides_t{1, int(K)});
  tg_b_t tB0(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  tg_b_t tB1(stage_w + int(BUF_ELEMS) + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
  auto a0 = tA.template slice<BK, TSM>(0, 0);
  auto b0 = tB0.template slice<BK, TSN>(0, 0);
  auto b1 = tB1.template slice<BK, TSN>(0, 0);
  auto Dacc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto Dtmp = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) Dacc[i] = 0.0f;

  const uint dst_off = r * uint(STRIDE_W) + c8 * 16u;
  if (n_groups > 0u) {
    stage_sym_q8_16_bf16(w_u4[c8], stage_w + dst_off);
    if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = float(s_row[g4]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint g_base = 0u, buf = 0u; g_base < n_groups; g_base += 4u, buf ^= 1u) {
    uint4 p_next = uint4(0u);
    float s_next = 0.0f;
    if (g_base + 4u < n_groups) {
      p_next = w_u4[(g_base + 4u) * 2u + c8];
      if (half_g == 0u) s_next = float(s_row[g_base + 4u + g4]);
    }
    auto av = tA.template slice<BK, TSM>(int((g_base + sg) * 32u), 0);
    if (buf == 0u) op_mul.run(av, b0, Dtmp);
    else op_mul.run(av, b1, Dtmp);
    const threadgroup float *sc_ptr = stage_s + buf * 64u + sg * uint(TSN);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      const auto idx = Dtmp.get_multidimensional_index(i);
      Dacc[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc[i]);
    }
    if (g_base + 4u < n_groups) {
      stage_sym_q8_16_bf16(p_next, stage_w + (buf ^ 1u) * BUF_ELEMS + dst_off);
      if (half_g == 0u) stage_s[(buf ^ 1u) * 64u + g4 * uint(TSN) + r] = s_next;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float *parts = reinterpret_cast<threadgroup float *>(stage_w);
  tg_f_t tP(parts + sg * TSM * TSN, extents_t(TSN, TSM), strides_t{1, TSN});
  Dacc.store(tP);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * uint(TSN);
  const ulong out_tile_base = ulong(tile_row_base) * D + n_off;
  const uint sp = uint(TSM * TSN);
  for (uint idx = tid; idx < total_out; idx += 128u) {
    const float v = (parts[idx] + parts[sp + idx]) + (parts[2u * sp + idx] + parts[3u * sp + idx]);
    projected[out_tile_base + ulong(idx >> 4u) * D + (idx & 15u)] = bfloat(v);
  }
}

// ----------------------------------------------------------------------------
// 7E. Prefill (`TileRows = 32`, `M > 32`) 1-Pass 0-ULP 128B-Coalesced Sym-Q8_0 NAX
//     Replaces slow 2-pass hi+lo uncoalesced Q8_0 NAX when `sym_q8` & `K % 128 == 0`!
//     Grid: (I/16, nax_tiles, 1) for gate_up, (D/16, nax_tiles, 1) for down; TG: (128, 1, 1).
// ----------------------------------------------------------------------------
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_gate_up_situ_nax_sym_q8_32(
    device bfloat *x [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *nax_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *gu_w [[buffer(4)]],
    device const half *gu_s [[buffer(5)]],
    device const uchar *gu_aux [[buffer(6)]],
    device bfloat *hidden [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)gu_aux;
  if (group.y >= count->nax_tiles) return;
  constexpr int TSN = 16;
  constexpr int BK = 32;
  constexpr int STRIDE_W = 136;
  constexpr uint BUF_ELEMS = uint(TSN * STRIDE_W);
  alignas(16) threadgroup bfloat stage_w[2 * BUF_ELEMS]; // 8,704 B (buf 0 = gate, buf 1 = up)
  alignas(16) threadgroup float stage_s[2 * 4 * TSN];    // 512 B
  alignas(16) threadgroup float gate_sum[32 * TSN];      // 2,048 B -> 11.0 KB total smem

  const uint I = p.intermediate;
  const uint n_off = group.x * uint(TSN);
  if (n_off >= I) return;

  const uint tile_idx = nax_list[p.max_tiles + group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint K = p.hidden;
  const uint n_groups = K >> 5u;
  const ulong exp_row_base = ulong(t.expert) * ulong(I * 2u);
  const bool interleaved = (p.flags & 32u) != 0u;
  const bool round_bf16 = (p.flags & 8u) != 0u;

  const uint r = tid >> 3u;
  const uint c8 = tid & 7u;
  const uint g4 = c8 >> 1u;
  const uint half_g = c8 & 1u;
  const uint g_row = interleaved ? (2u * (n_off + r)) : (n_off + r);
  const uint u_row = interleaved ? (2u * (n_off + r) + 1u) : (I + n_off + r);
  const ulong row_u4_stride = ulong(n_groups) * 2ul;

  const device uint4 *gw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + g_row) * row_u4_stride;
  const device half *gs_row = gu_s + (exp_row_base + g_row) * ulong(n_groups);
  const device uint4 *uw_u4 =
      reinterpret_cast<device const uint4 *>(gu_w) + (exp_row_base + u_row) * row_u4_stride;
  const device half *us_row = gu_s + (exp_row_base + u_row) * ulong(n_groups);

  device bfloat *x_tile = x + ulong(tile_idx) * 32ul * K;
  const ulong out_tile_base = ulong(tile_idx) * 32ul * I + n_off;
  const uint dst_off = r * uint(STRIDE_W) + c8 * 16u;

  inkling2_live_rows<32>(t.rows, [&](auto n_const) {
    constexpr ushort LiveR = decltype(n_const)::value;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
    using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

    constexpr auto desc_mul = matmul2d_descriptor(
        LiveR, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

    dev_b_t tA(x_tile, extents_t(int(K), int(LiveR)), strides_t{1, int(K)});
    tg_b_t tB0(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
    tg_b_t tB1(stage_w + int(BUF_ELEMS) + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
    auto a0 = tA.template slice<BK, LiveR>(0, 0);
    auto b0 = tB0.template slice<BK, TSN>(0, 0);
    auto b1 = tB1.template slice<BK, TSN>(0, 0);
    auto Dacc_g = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto Dacc_u = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto Dtmp = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc_g.get_capacity(); ++i) {
      Dacc_g[i] = 0.0f;
      Dacc_u[i] = 0.0f;
    }

    if (n_groups > 0u) {
      stage_sym_q8_16_bf16(gw_u4[c8], stage_w + dst_off);
      if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = float(gs_row[g4]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint g_base = 0u; g_base < n_groups; g_base += 4u) {
      const uint4 u_pkt = uw_u4[g_base * 2u + c8];
      const float u_sc = (half_g == 0u) ? float(us_row[g_base + g4]) : 0.0f;

      auto av = tA.template slice<BK, LiveR>(int((g_base + sg) * 32u), 0);
      op_mul.run(av, b0, Dtmp);
      const threadgroup float *sc_g = stage_s + sg * uint(TSN);
      #pragma unroll
      for (uint16_t i = 0; i < Dacc_g.get_capacity(); ++i) {
        const auto idx = Dtmp.get_multidimensional_index(i);
        Dacc_g[i] = fma(Dtmp[i], sc_g[idx[0]], Dacc_g[i]);
      }

      stage_sym_q8_16_bf16(u_pkt, stage_w + BUF_ELEMS + dst_off);
      if (half_g == 0u) stage_s[64u + g4 * uint(TSN) + r] = u_sc;
      threadgroup_barrier(mem_flags::mem_threadgroup);

      uint4 g_next = uint4(0u);
      float g_sc_next = 0.0f;
      if (g_base + 4u < n_groups) {
        g_next = gw_u4[(g_base + 4u) * 2u + c8];
        if (half_g == 0u) g_sc_next = float(gs_row[g_base + 4u + g4]);
      }

      op_mul.run(av, b1, Dtmp);
      const threadgroup float *sc_u = stage_s + 64u + sg * uint(TSN);
      #pragma unroll
      for (uint16_t i = 0; i < Dacc_u.get_capacity(); ++i) {
        const auto idx = Dtmp.get_multidimensional_index(i);
        Dacc_u[i] = fma(Dtmp[i], sc_u[idx[0]], Dacc_u[i]);
      }

      if (g_base + 4u < n_groups) {
        stage_sym_q8_16_bf16(g_next, stage_w + dst_off);
        if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = g_sc_next;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *parts = reinterpret_cast<threadgroup float *>(stage_w);
    tg_f_t tPg(parts + sg * LiveR * TSN, extents_t(TSN, int(LiveR)), strides_t{1, TSN});
    Dacc_g.store(tPg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_live = t.rows * uint(TSN);
    const uint total_pad = uint(LiveR) * uint(TSN);
    const uint sp = uint(LiveR) * uint(TSN);
    for (uint idx = tid; idx < total_live; idx += 128u) {
      gate_sum[idx] = (parts[idx] + parts[sp + idx]) + (parts[2u * sp + idx] + parts[3u * sp + idx]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    Dacc_u.store(tPg);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < total_pad; idx += 128u) {
      const ulong dst_idx = out_tile_base + ulong(idx >> 4u) * I + (idx & 15u);
      if (idx < total_live) {
        const float gv = gate_sum[idx];
        const float uv = (parts[idx] + parts[sp + idx]) + (parts[2u * sp + idx] + parts[3u * sp + idx]);
        hidden[dst_idx] = inkling2_moe_situ_epilogue(
            gv, uv, 1.0f, p.gate_softcap, p.up_softcap, round_bf16);
      } else {
        hidden[dst_idx] = bfloat(0.0f);
      }
    }
  });
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_moe_down_nax_sym_q8_32(
    device bfloat *hidden [[buffer(0)]],
    device const Inkling2MoeTile *tiles [[buffer(1)]],
    device const uint *nax_list [[buffer(2)]],
    device const Inkling2MoeTileCount *count [[buffer(3)]],
    device const uchar *dn_w [[buffer(4)]],
    device const half *dn_s [[buffer(5)]],
    device const uchar *dn_b [[buffer(6)]],
    device bfloat *projected [[buffer(7)]],
    constant Inkling2MoeParams &p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)dn_b;
  if (group.y >= count->nax_tiles) return;
  constexpr int TSN = 16;
  constexpr int BK = 32;
  constexpr int STRIDE_W = 136;
  constexpr uint BUF_ELEMS = uint(TSN * STRIDE_W);
  alignas(16) threadgroup bfloat stage_w[2 * BUF_ELEMS]; // 8,704 B
  alignas(16) threadgroup float stage_s[2 * 4 * TSN];    // 512 B -> 9.0 KB total smem

  const uint D = p.hidden;
  const uint n_off = group.x * uint(TSN);
  if (n_off >= D) return;

  const uint tile_idx = nax_list[p.max_tiles + group.y];
  const Inkling2MoeTile t = tiles[tile_idx];
  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;

  const uint r = tid >> 3u;
  const uint c8 = tid & 7u;
  const uint g4 = c8 >> 1u;
  const uint half_g = c8 & 1u;
  const ulong full_row = ulong(t.expert) * ulong(D) + n_off + r;
  const device uint4 *w_u4 =
      reinterpret_cast<device const uint4 *>(dn_w) + full_row * ulong(n_groups * 2u);
  const device half *s_row = dn_s + full_row * ulong(n_groups);

  device bfloat *x_tile = hidden + ulong(tile_idx) * 32ul * K;
  const ulong out_tile_base = ulong(tile_idx) * 32ul * D + n_off;
  const uint dst_off = r * uint(STRIDE_W) + c8 * 16u;

  inkling2_live_rows<32>(t.rows, [&](auto n_const) {
    constexpr ushort LiveR = decltype(n_const)::value;
    using extents_t = metal::dextents<int32_t, 2>;
    using strides_t = metal::array<int32_t, 2>;
    using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
    using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
    using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

    constexpr auto desc_mul = matmul2d_descriptor(
        LiveR, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
    matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

    dev_b_t tA(x_tile, extents_t(int(K), int(LiveR)), strides_t{1, int(K)});
    tg_b_t tB0(stage_w + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
    tg_b_t tB1(stage_w + int(BUF_ELEMS) + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STRIDE_W});
    auto a0 = tA.template slice<BK, LiveR>(0, 0);
    auto b0 = tB0.template slice<BK, TSN>(0, 0);
    auto b1 = tB1.template slice<BK, TSN>(0, 0);
    auto Dacc = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    auto Dtmp = op_mul.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) Dacc[i] = 0.0f;

    if (n_groups > 0u) {
      stage_sym_q8_16_bf16(w_u4[c8], stage_w + dst_off);
      if (half_g == 0u) stage_s[g4 * uint(TSN) + r] = float(s_row[g4]);
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint g_base = 0u, buf = 0u; g_base < n_groups; g_base += 4u, buf ^= 1u) {
      uint4 p_next = uint4(0u);
      float s_next = 0.0f;
      if (g_base + 4u < n_groups) {
        p_next = w_u4[(g_base + 4u) * 2u + c8];
        if (half_g == 0u) s_next = float(s_row[g_base + 4u + g4]);
      }
      auto av = tA.template slice<BK, LiveR>(int((g_base + sg) * 32u), 0);
      if (buf == 0u) op_mul.run(av, b0, Dtmp);
      else op_mul.run(av, b1, Dtmp);
      const threadgroup float *sc_ptr = stage_s + buf * 64u + sg * uint(TSN);
      #pragma unroll
      for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        const auto idx = Dtmp.get_multidimensional_index(i);
        Dacc[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc[i]);
      }
      if (g_base + 4u < n_groups) {
        stage_sym_q8_16_bf16(p_next, stage_w + (buf ^ 1u) * BUF_ELEMS + dst_off);
        if (half_g == 0u) stage_s[(buf ^ 1u) * 64u + g4 * uint(TSN) + r] = s_next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *parts = reinterpret_cast<threadgroup float *>(stage_w);
    tg_f_t tP(parts + sg * LiveR * TSN, extents_t(TSN, int(LiveR)), strides_t{1, TSN});
    Dacc.store(tP);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_out = t.rows * uint(TSN);
    const uint sp = uint(LiveR) * uint(TSN);
    for (uint idx = tid; idx < total_out; idx += 128u) {
      const float v = (parts[idx] + parts[sp + idx]) + (parts[2u * sp + idx] + parts[3u * sp + idx]);
      projected[out_tile_base + ulong(idx >> 4u) * D + (idx & 15u)] = bfloat(v);
    }
  });
}

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
