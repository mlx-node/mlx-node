// AOT Apple10 Metal 4 NAX Grouped MXFP4 MoE Prefill kernels for Mistral 5 / NemoChonk
// (compiled with `-std=metal4.0 -O3` + `#pragma clang fp reassociate(off)` for peak NAX
// throughput while preserving exact FP32 summation order):
//   1. `nemochonk_moe_prefill_plan`: 1-TG counting sort + route_to_sorted inverse map + BM=32/64 tiles
//   2. `nemochonk_moe_prefill_gather`: gathers z_in into padded x_sorted & zeroes h_mid_sorted tail
//   3. `nemochonk_mxfp4_moe_prefill_nax_w1_act_{bm64,bm32}`: 2-SG (64 threads, 8 KiB SRAM ->
//      4 TGs/core), 100% async double-buffered per-SG lossless bfloat staging (ZERO
//      threadgroup_barriers!), adaptive R in {8,16,32} / {16,32,48,64}, parked coalesced
//      ClampedReLU2 epilogue
//   4. `nemochonk_mxfp4_moe_prefill_nax_w2_{bm64,bm32}`: same 2-SG async 8 KiB NAX design
//   5. `nemochonk_mxfp4_moe_combine_norm_sorted`: direct route_to_sorted gather + combine + RMSNorm
#pragma clang fp reassociate(off)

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

constant constexpr uint kNcPfCols = 32u;
constant constexpr uint kNcPfStep = 32u;
constant constexpr uint kNcPfBK = 64u;
constant constexpr uint kNcPfSgStage = kNcPfCols * kNcPfBK; // 2048 bfloat = 4 KiB per SG (8 KiB/TG -> 4 TGs/core!)

inline bfloat nc_pf_clamped_relu2_scalar(float x, float scale, bool round_tanh_bf16) {
  if (!(x > 0.0f)) {
    return bfloat(0.0f);
  }
  float t = scale * metal::tanh(metal::min(x / scale, 20.0f));
  if (round_tanh_bf16) {
    t = float(bfloat(t));
  }
  return bfloat(t * t);
}

inline float nc_pf_read_f32(const device uchar* ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float*>(ptr)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(ptr)[idx]);
}

inline float4 nc_pf_read_f32_4(const device uchar* ptr, ulong idx4, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float4*>(ptr)[idx4];
  }
  return float4(reinterpret_cast<const device bfloat4*>(ptr)[idx4]);
}

inline half4 nc_pf_decode_fp4_4_unscaled(uint q) {
  const uint lo = (q & 0x000Fu) | ((q & 0x00F0u) << 12u);
  const uint hi = ((q >> 8u) & 0x000Fu) | ((q & 0xF000u) << 4u);
  const half2 a = as_type<half2>(((lo & 0x00070007u) << 9u) | ((lo & 0x00080008u) << 12u));
  const half2 b = as_type<half2>(((hi & 0x00070007u) << 9u) | ((hi & 0x00080008u) << 12u));
  return half4(a, b);
}

inline float nc_pf_decode_e8m0(uint8_t bits) {
  const uint u =
      (bits == 0u) ? 0x00400000u : ((bits == 0xFFu) ? 0x7FC00000u : (uint(bits) << 23u));
  return as_type<float>(u);
}

inline float nc_pf_decode_e8m0_x16384(uint8_t bits) {
  const uint e = (bits == 0u) ? 14u : (uint(bits) + 14u);
  return as_type<float>(e << 23u);
}

inline float nc_pf_dot32_1row(uint4 wq, uint8_t s_bits, uint4 x01, uint4 x23, uint4 x45, uint4 x67) {
  if (s_bits < 241u) {
    float4 acc = float4(nc_pf_decode_fp4_4_unscaled(wq.x)) * float4(as_type<bfloat4>(x01.xy));
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.x >> 16u)), float4(as_type<bfloat4>(x01.zw)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.y)), float4(as_type<bfloat4>(x23.xy)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.y >> 16u)), float4(as_type<bfloat4>(x23.zw)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.z)), float4(as_type<bfloat4>(x45.xy)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.z >> 16u)), float4(as_type<bfloat4>(x45.zw)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.w)), float4(as_type<bfloat4>(x67.xy)), acc);
    acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.w >> 16u)), float4(as_type<bfloat4>(x67.zw)), acc);
    return nc_pf_decode_e8m0_x16384(s_bits) * ((acc.x + acc.y) + (acc.z + acc.w));
  }
  const float scale = nc_pf_decode_e8m0(s_bits);
  float4 acc = float4(nc_pf_decode_fp4_4_unscaled(wq.x) * half4(16384.0h)) * float4(as_type<bfloat4>(x01.xy));
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.x >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x01.zw)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.y) * half4(16384.0h)), float4(as_type<bfloat4>(x23.xy)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.y >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x23.zw)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.z) * half4(16384.0h)), float4(as_type<bfloat4>(x45.xy)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.z >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x45.zw)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.w) * half4(16384.0h)), float4(as_type<bfloat4>(x67.xy)), acc);
  acc = fma(float4(nc_pf_decode_fp4_4_unscaled(wq.w >> 16u) * half4(16384.0h)), float4(as_type<bfloat4>(x67.zw)), acc);
  return scale * ((acc.x + acc.y) + (acc.z + acc.w));
}

template <uint NR>
inline void nc_pf_dot32_nr_dev(
    uint4 wq,
    uint8_t s_bits,
    const device uint4* x0,
    const device uint4* x1,
    const device uint4* x2,
    const device uint4* x3,
    thread float& a0,
    thread float& a1,
    thread float& a2,
    thread float& a3) {
  const bool fast_s = (s_bits < 241u);
  const float sc = fast_s ? nc_pf_decode_e8m0_x16384(s_bits) : nc_pf_decode_e8m0(s_bits);
  float4 d0 = float4(0.0f), d1 = float4(0.0f), d2 = float4(0.0f), d3 = float4(0.0f);
#pragma unroll
  for (uint w_idx = 0u; w_idx < 4u; ++w_idx) {
    const uint word = wq[w_idx];
    const half4 h0 = nc_pf_decode_fp4_4_unscaled(word);
    const half4 h1 = nc_pf_decode_fp4_4_unscaled(word >> 16u);
    const float4 w0 = float4(fast_s ? h0 : (h0 * half4(16384.0h)));
    const float4 w1 = float4(fast_s ? h1 : (h1 * half4(16384.0h)));
    {
      const uint4 xv = x0[w_idx];
      d0 = (w_idx == 0u) ? (w0 * float4(as_type<bfloat4>(xv.xy)))
                         : fma(w0, float4(as_type<bfloat4>(xv.xy)), d0);
      d0 = fma(w1, float4(as_type<bfloat4>(xv.zw)), d0);
    }
    if constexpr (NR >= 2u) {
      const uint4 xv = x1[w_idx];
      d1 = (w_idx == 0u) ? (w0 * float4(as_type<bfloat4>(xv.xy)))
                         : fma(w0, float4(as_type<bfloat4>(xv.xy)), d1);
      d1 = fma(w1, float4(as_type<bfloat4>(xv.zw)), d1);
    }
    if constexpr (NR >= 3u) {
      const uint4 xv = x2[w_idx];
      d2 = (w_idx == 0u) ? (w0 * float4(as_type<bfloat4>(xv.xy)))
                         : fma(w0, float4(as_type<bfloat4>(xv.xy)), d2);
      d2 = fma(w1, float4(as_type<bfloat4>(xv.zw)), d2);
    }
    if constexpr (NR >= 4u) {
      const uint4 xv = x3[w_idx];
      d3 = (w_idx == 0u) ? (w0 * float4(as_type<bfloat4>(xv.xy)))
                         : fma(w0, float4(as_type<bfloat4>(xv.xy)), d3);
      d3 = fma(w1, float4(as_type<bfloat4>(xv.zw)), d3);
    }
  }
  a0 += sc * ((d0.x + d0.y) + (d0.z + d0.w));
  if constexpr (NR >= 2u) a1 += sc * ((d1.x + d1.y) + (d1.z + d1.w));
  if constexpr (NR >= 3u) a2 += sc * ((d2.x + d2.y) + (d2.z + d2.w));
  if constexpr (NR >= 4u) a3 += sc * ((d3.x + d3.y) + (d3.z + d3.w));
}

inline float nc_pf_reduce8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

// K-coalesced cold-expert w1 GEMV (PassCount = 2 for 2-SG TG = 32 rows/SG,
// PassCount = 1 for 4-SG TG = 16 rows/SG).
template <uint NR, uint PassCount = 2u>
inline void nc_pf_gemv_w1_nr(
    const device uint4* x_u4,
    const device uint4* w1_q,
    const device uint8_t* w1_s,
    device bfloat* h_mid_sorted,
    uint expert,
    uint sg_col_origin,
    uint n_groups,
    uint I_exp,
    float clamp_scale,
    bool round_bf16,
    uint k_lane,
    uint r_id,
    uint slot_base) {
  const ulong n_u4 = ulong(n_groups) * 4ul;
  const ulong x0 = ulong(slot_base) * n_u4;
  const ulong x1 = ulong(slot_base + 1u) * n_u4;
  const ulong x2 = ulong(slot_base + 2u) * n_u4;
  const ulong x3 = ulong(slot_base + 3u) * n_u4;
  const ulong d0 = ulong(slot_base) * ulong(I_exp);
  const ulong d1 = ulong(slot_base + 1u) * ulong(I_exp);
  const ulong d2 = ulong(slot_base + 2u) * ulong(I_exp);
  const ulong d3 = ulong(slot_base + 3u) * ulong(I_exp);
  const ulong exp_base = ulong(expert) * ulong(I_exp) * ulong(n_groups);

  for (uint pass = 0u; pass < PassCount; ++pass) {
    const uint out_row0 = sg_col_origin + pass * 16u + r_id * 4u;
    for (uint rr = 0u; rr < 4u; ++rr) {
      const uint out_row = out_row0 + rr;
      const ulong w_base = exp_base + ulong(out_row) * ulong(n_groups);
      const device uint4* wq_row = w1_q + w_base;
      const device uint8_t* ws_row = w1_s + w_base;

      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      for (uint g = k_lane; g < n_groups; g += 8u) {
        const ulong g4 = ulong(g) * 4ul;
        nc_pf_dot32_nr_dev<NR>(
            wq_row[g], ws_row[g],
            x_u4 + x0 + g4, x_u4 + x1 + g4, x_u4 + x2 + g4, x_u4 + x3 + g4,
            a0, a1, a2, a3);
      }
      const float t0 = float(bfloat(nc_pf_reduce8(a0)));
      float t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      if constexpr (NR >= 2u) t1 = float(bfloat(nc_pf_reduce8(a1)));
      if constexpr (NR >= 3u) t2 = float(bfloat(nc_pf_reduce8(a2)));
      if constexpr (NR >= 4u) t3 = float(bfloat(nc_pf_reduce8(a3)));
      if (k_lane == 0u) {
        h_mid_sorted[d0 + ulong(out_row)] = nc_pf_clamped_relu2_scalar(t0, clamp_scale, round_bf16);
        if constexpr (NR >= 2u) {
          h_mid_sorted[d1 + ulong(out_row)] = nc_pf_clamped_relu2_scalar(t1, clamp_scale, round_bf16);
        }
        if constexpr (NR >= 3u) {
          h_mid_sorted[d2 + ulong(out_row)] = nc_pf_clamped_relu2_scalar(t2, clamp_scale, round_bf16);
        }
        if constexpr (NR >= 4u) {
          h_mid_sorted[d3 + ulong(out_row)] = nc_pf_clamped_relu2_scalar(t3, clamp_scale, round_bf16);
        }
      }
    }
  }
}

// K-coalesced cold-expert w2 GEMV (RowsPerSg = 32 for 2-SG TG, 16 for 4-SG TG).
template <uint NR, uint RowsPerSg = 32u>
inline void nc_pf_gemv_w2_nr(
    const device uint4* h_u4,
    const device uint4* w2_q,
    const device uint8_t* w2_s,
    device bfloat* h2_sorted,
    uint expert,
    uint sg_d0,
    uint n_groups,
    uint D_lat,
    uint lane,
    uint slot_base) {
  const ulong row_u4 = ulong(n_groups) * 4ul;
  const ulong h0 = ulong(slot_base) * row_u4;
  const ulong h1 = ulong(slot_base + 1u) * row_u4;
  const ulong h2 = ulong(slot_base + 2u) * row_u4;
  const ulong h3 = ulong(slot_base + 3u) * row_u4;
  const ulong dst0 = ulong(slot_base) * ulong(D_lat);
  const ulong dst1 = ulong(slot_base + 1u) * ulong(D_lat);
  const ulong dst2 = ulong(slot_base + 2u) * ulong(D_lat);
  const ulong dst3 = ulong(slot_base + 3u) * ulong(D_lat);
  const ulong exp_base = ulong(expert) * ulong(D_lat) * ulong(n_groups);

  for (uint rr = 0u; rr < RowsPerSg; ++rr) {
    const uint d = sg_d0 + rr;
    const ulong w_base = exp_base + ulong(d) * ulong(n_groups);
    const device uint4* wq_row = w2_q + w_base;
    const device uint8_t* ws_row = w2_s + w_base;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
      const ulong g4 = ulong(g) * 4ul;
      nc_pf_dot32_nr_dev<NR>(
          wq_row[g], ws_row[g],
          h_u4 + h0 + g4, h_u4 + h1 + g4, h_u4 + h2 + g4, h_u4 + h3 + g4,
          a0, a1, a2, a3);
    }
    const float s0 = simd_sum(a0);
    float s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    if constexpr (NR >= 2u) s1 = simd_sum(a1);
    if constexpr (NR >= 3u) s2 = simd_sum(a2);
    if constexpr (NR >= 4u) s3 = simd_sum(a3);
    if (lane == 0u) {
      h2_sorted[dst0 + ulong(d)] = bfloat(s0);
      if constexpr (NR >= 2u) h2_sorted[dst1 + ulong(d)] = bfloat(s1);
      if constexpr (NR >= 3u) h2_sorted[dst2 + ulong(d)] = bfloat(s2);
      if constexpr (NR >= 4u) h2_sorted[dst3 + ulong(d)] = bfloat(s3);
    }
  }
}

// Lossless MXFP4 -> threadgroup bfloat staging (32 elements per lane, 4x 128-bit uint4 stores).
// Fast path (2 <= s_bits <= 238, >99.99% of weights): exact native bfloat16 SIMD multiply with
// single-shift UE8M0->bfloat decode (0 FP32 conversions, 0 rounding error!).
inline void nc_pf_stage_mxfp4_32_bf16(uint4 wq, uint8_t s_bits, threadgroup bfloat* dst) {
  threadgroup uint4* dst8 = reinterpret_cast<threadgroup uint4*>(dst);
  if (s_bits >= 2u && s_bits <= 238u) {
    const bfloat4 sv = bfloat4(as_type<bfloat>(ushort((uint(s_bits) + 14u) << 7u)));
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint word = wq[j];
      const bfloat4 v0 = bfloat4(nc_pf_decode_fp4_4_unscaled(word)) * sv;
      const bfloat4 v1 = bfloat4(nc_pf_decode_fp4_4_unscaled(word >> 16u)) * sv;
      dst8[j] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    }
  } else {
    const float4 sv = float4(nc_pf_decode_e8m0(s_bits));
#pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const uint word = wq[j];
      const bfloat4 v0 = bfloat4(float4(nc_pf_decode_fp4_4_unscaled(word) * half4(16384.0h)) * sv);
      const bfloat4 v1 = bfloat4(float4(nc_pf_decode_fp4_4_unscaled(word >> 16u) * half4(16384.0h)) * sv);
      dst8[j] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    }
  }
}

#if __METAL_VERSION__ >= 400
// Per-SG 100% asynchronous Apple10 Metal 4 NAX MXFP4 staged tile (4 KiB/SG = 8 KiB/TG ->
// 4 TGs/core, ZERO threadgroup_barriers!):
//   - R <= 32 (T=128..1024, DRAM-bound): BK=64 single-buffered 2-lanes/row 32B-coalesced loader
//     with 2x weight prefetch MLP (+50 GB/s at T=512..1024!).
//   - R == 48: K=32 double-buffered 1-barrier loader (48 acc regs + 4 prefetch regs fits without
//     spilling and overlaps weight loads with op.run).
//   - R == 64: BK=64 single-buffered 2-lanes/row 32B-coalesced loader with ZERO cross-op.run
//     prefetch regs + single matmul2d(64, 32, 64) op (eliminates 2048B stride + reg spills!).
//   - Static extents<int32_t, 32/64, R>() -> ZERO dynamic bounds checks inside op.run!
//   - Parked coalesced 64B-row epilogue inside my_stage (64*32*2B = 4 KiB == exact stage fit!).
template <ushort R, bool DoAct>
__attribute__((noinline)) void nc_pf_nax_staged_tile(
    device bfloat* x_tile,
    const device uint4* w_q,
    const device uint8_t* w_s,
    ulong exp_col_base,
    uint K,
    threadgroup bfloat* my_stage,
    uint lane,
    uint live_rows,
    device bfloat* out_tile,
    uint N,
    uint col_origin,
    float clamp_scale,
    bool round_bf16) {
  constexpr uint kOpK = (R >= 64u) ? kNcPfBK : kNcPfStep;
  constexpr uint kBStride = (R == 48u) ? kNcPfStep : kNcPfBK;
  constexpr auto desc = matmul2d_descriptor(
      int(R), int(kNcPfCols), int(kOpK), false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  const metal::array<int32_t, 2> a_str{1, int(K)};
  auto a_proto = tensor(x_tile, extents<int32_t, int(kOpK), int(R)>(), a_str);

  const metal::array<int32_t, 2> b_str{1, int(kBStride)};
  auto b0 = tensor(my_stage, extents<int32_t, int(kOpK), int(kNcPfCols)>(), b_str);
  auto acc =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_groups = K >> 5u;

  if constexpr (R >= 64u) {
    const uint n_steps = K >> 6u;
    const uint w_r0 = lane >> 1u; // 0..15
    const uint grp = lane & 1u;   // 0..1 (2 adjacent lanes/row -> 32B coalesced loads!)
    const ulong base0 = (exp_col_base + ulong(w_r0)) * ulong(n_groups);
    const ulong row16 = 16ul * ulong(n_groups);
    const device uint4* wq_row0 = w_q + base0;
    const device uint8_t* ws_row0 = w_s + base0;
    threadgroup bfloat* dst0 = my_stage + w_r0 * kNcPfBK + grp * kNcPfStep;
    threadgroup bfloat* dst1 = dst0 + 16u * kNcPfBK;

    for (uint step = 0u; step < n_steps; ++step) {
      const ulong ng = ulong(step * 2u + grp);
      const uint4 wq0 = wq_row0[ng];
      const uint8_t ws0 = ws_row0[ng];
      const uint4 wq1 = wq_row0[row16 + ng];
      const uint8_t ws1 = ws_row0[row16 + ng];
      nc_pf_stage_mxfp4_32_bf16(wq0, ws0, dst0);
      nc_pf_stage_mxfp4_32_bf16(wq1, ws1, dst1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = tensor(x_tile + ulong(step * kNcPfBK), extents<int32_t, int(kNcPfBK), int(R)>(), a_str);
      op.run(av, b0, acc);
      if (step + 1u < n_steps) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else if constexpr (R == 48u) {
    constexpr uint kBufElems = kNcPfCols * kNcPfStep;
    auto b1 = tensor(my_stage + kBufElems, extents<int32_t, int(kNcPfStep), int(kNcPfCols)>(), b_str);
    const ulong my_row = (exp_col_base + ulong(lane)) * ulong(n_groups);
    const device uint4* wq_row = w_q + my_row;
    const device uint8_t* ws_row = w_s + my_row;
    uint4 wq_cur = (n_groups > 0u) ? wq_row[0] : uint4(0u);
    uint8_t ws_cur = (n_groups > 0u) ? ws_row[0] : 0u;
    for (uint step = 0u; step < n_groups; ++step) {
      const uint buf = step & 1u;
      nc_pf_stage_mxfp4_32_bf16(wq_cur, ws_cur, my_stage + buf * kBufElems + lane * kNcPfStep);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (step + 1u < n_groups) {
        wq_cur = wq_row[step + 1u];
        ws_cur = ws_row[step + 1u];
      }
      auto av = tensor(x_tile + ulong(step * kNcPfStep), extents<int32_t, int(kNcPfStep), int(R)>(), a_str);
      if (buf != 0u) {
        op.run(av, b1, acc);
      } else {
        op.run(av, b0, acc);
      }
    }
  } else {
    auto b1 =
        tensor(my_stage + kNcPfStep, extents<int32_t, int(kNcPfStep), int(kNcPfCols)>(), b_str);
    const uint n_steps = K >> 6u;
    const uint w_r0 = lane >> 1u; // 0..15
    const uint grp = lane & 1u;   // 0..1
    const ulong base0 = (exp_col_base + ulong(w_r0)) * ulong(n_groups);
    const ulong row16 = 16ul * ulong(n_groups);
    const device uint4* wq_row0 = w_q + base0;
    const device uint8_t* ws_row0 = w_s + base0;
    threadgroup bfloat* dst0 = my_stage + w_r0 * kNcPfBK + grp * kNcPfStep;
    threadgroup bfloat* dst1 = dst0 + 16u * kNcPfBK;

    uint4 wq0 = (n_steps > 0u) ? wq_row0[grp] : uint4(0u);
    uint8_t ws0 = (n_steps > 0u) ? ws_row0[grp] : 0u;
    uint4 wq1 = (n_steps > 0u) ? wq_row0[row16 + grp] : uint4(0u);
    uint8_t ws1 = (n_steps > 0u) ? ws_row0[row16 + grp] : 0u;

    for (uint step = 0u; step < n_steps; ++step) {
      nc_pf_stage_mxfp4_32_bf16(wq0, ws0, dst0);
      nc_pf_stage_mxfp4_32_bf16(wq1, ws1, dst1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if (step + 1u < n_steps) {
        const ulong ng = ulong((step + 1u) * 2u + grp);
        wq0 = wq_row0[ng];
        ws0 = ws_row0[ng];
        wq1 = wq_row0[row16 + ng];
        ws1 = ws_row0[row16 + ng];
      }
      device bfloat* x_k = x_tile + ulong(step * kNcPfBK);
      auto av0 = tensor(x_k, extents<int32_t, int(kNcPfStep), int(R)>(), a_str);
      auto av1 = tensor(x_k + ulong(kNcPfStep), extents<int32_t, int(kNcPfStep), int(R)>(), a_str);
      op.run(av0, b0, acc);
      op.run(av1, b1, acc);
      if (step + 1u < n_steps) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) {
      continue;
    }
    const auto idx = acc.get_multidimensional_index(i);
    my_stage[uint(idx[1]) * kNcPfCols + uint(idx[0])] = bfloat(acc[i]);
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = 0u; r < live_rows; ++r) {
    const bfloat v = my_stage[r * kNcPfCols + lane];
    const ulong out_idx = ulong(r) * ulong(N) + ulong(col_origin + lane);
    if constexpr (DoAct) {
      out_tile[out_idx] = nc_pf_clamped_relu2_scalar(float(v), clamp_scale, round_bf16);
    } else {
      out_tile[out_idx] = v;
    }
  }
}
#endif

} // namespace

// ============================================================================
// 1. C3c Apple10 NAX Prefill Stage 1: Counting Sort + Inverse Map + BM=32/64 Tile Plan
//    Grid: (1, 1, 1), TG: (256, 1, 1) (zero CPU sync, supports E <= 1024)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_moe_prefill_plan(
    const device uint32_t* indices [[buffer(0)]],       // [T * top_k]
    device uint32_t* sorted_tok_slot [[buffer(1)]],     // [T * top_k]
    device uint32_t* route_to_sorted [[buffer(2)]],     // [T * top_k] (inverse map!)
    device NemochonkMoeGroupTile* tiles [[buffer(3)]],  // [T * top_k]
    device NemochonkMoeGroupPlan* plan [[buffer(4)]],   // [1]
    constant NemochonkMxfp4MoeParams& p [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[1024];
  threadgroup atomic_uint cursors[1024];
  threadgroup uint tg_act_tot[8];
  threadgroup uint tg_tile_tot[8];
  threadgroup uint tg_slot_tot[8];

  const uint E = p.E;
  const uint total_routes = p.T * p.top_k;
  const uint tile_bm = ((p.flags >> 3u) & 1u) != 0u ? 64u : 32u;

  for (uint e = tid; e < E; e += 256u) {
    atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint r = tid; r < total_routes; r += 256u) {
    const uint e = indices[r];
    if (e < E) {
      atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint base_act = 0u;
  uint base_tile = 0u;
  uint base_slot = 0u;
  for (uint e_base = 0u; e_base < E; e_base += 256u) {
    const uint e = e_base + tid;
    const uint c = (e < E) ? atomic_load_explicit(&counts[e], memory_order_relaxed) : 0u;
    const uint is_act = (c > 0u) ? 1u : 0u;
    const uint nt = (c > 0u) ? ((c + tile_bm - 1u) / tile_bm) : 0u;

    const uint a_off = simd_prefix_exclusive_sum(is_act);
    const uint t_off = simd_prefix_exclusive_sum(nt);
    const uint s_off = simd_prefix_exclusive_sum(c);
    if (lane == 31u) {
      tg_act_tot[sg] = a_off + is_act;
      tg_tile_tot[sg] = t_off + nt;
      tg_slot_tot[sg] = s_off + c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_a = 0u, sg_t = 0u, sg_s = 0u;
    uint pass_a = 0u, pass_t = 0u, pass_s = 0u;
#pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
      if (g < sg) {
        sg_a += tg_act_tot[g];
        sg_t += tg_tile_tot[g];
        sg_s += tg_slot_tot[g];
      }
      pass_a += tg_act_tot[g];
      pass_t += tg_tile_tot[g];
      pass_s += tg_slot_tot[g];
    }

    const uint tile_start = base_tile + sg_t + t_off;
    const uint slot_start = base_slot + sg_s + s_off;

    if (e < E) {
      atomic_store_explicit(&cursors[e], slot_start, memory_order_relaxed);
      if (c > 0u) {
        const uint tflags = (nt == 1u && c <= 4u) ? 1u : 0u;
        for (uint ti = 0u; ti < nt; ++ti) {
          const uint live = metal::min(tile_bm, c - ti * tile_bm);
          tiles[tile_start + ti] = {e, slot_start + ti * tile_bm, live, tflags};
        }
      }
    }
    base_act += pass_a;
    base_tile += pass_t;
    base_slot += pass_s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint r = tid; r < total_routes; r += 256u) {
    const uint e = indices[r];
    if (e < E) {
      const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
      sorted_tok_slot[pos] = r;
      route_to_sorted[r] = pos;
    } else {
      route_to_sorted[r] = 0xFFFFFFFFu;
    }
  }

  if (tid == 0u) {
    plan->num_active = base_act;
    plan->num_tiles = base_tile;
    plan->num_sorted = base_slot;
    plan->_pad1 = 0u;
    plan->w1_grid[0] = (base_tile > 0u) ? ((p.I_exp + 63u) / 64u) : 0u;
    plan->w1_grid[1] = base_tile;
    plan->w1_grid[2] = 1u;
    plan->_pad2 = 0u;
    plan->w2_grid[0] = (base_tile > 0u) ? ((p.D_lat + 63u) / 64u) : 0u;
    plan->w2_grid[1] = base_tile;
    plan->w2_grid[2] = 1u;
    plan->_pad3 = 0u;
  }
}

// ============================================================================
// 2. C3c Apple10 NAX Prefill Stage 2: Contiguous Token Gather + Tail Zero-Pad
//    Grid: (ceil(max((R+64)*(D_lat/8), 64*(I_exp/8)) / 256), 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_moe_prefill_gather(
    const device uint4* z_in [[buffer(0)]],             // [T, D_lat] BF16 (as uint4)
    const device uint32_t* sorted_tok_slot [[buffer(1)]], // [R]
    const device NemochonkMoeGroupPlan* plan [[buffer(2)]],
    device uint4* x_sorted [[buffer(3)]],               // [R + 64, D_lat] BF16 (as uint4)
    device uint4* h_mid_sorted [[buffer(4)]],           // [R + 64, I_exp] BF16 (as uint4)
    constant NemochonkMxfp4MoeParams& p [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total_routes = p.T * p.top_k;
  const uint num_sorted = plan->num_sorted;
  const uint d_u4 = p.D_lat >> 3u;
  const uint i_u4 = p.I_exp >> 3u;

  const ulong total_x_u4 = ulong(total_routes + 64u) * ulong(d_u4);
  if (ulong(gid) < total_x_u4) {
    const uint s = gid / d_u4;
    const uint c = gid - s * d_u4;
    if (s < num_sorted) {
      const uint tok = sorted_tok_slot[s] / p.top_k;
      x_sorted[ulong(s) * ulong(d_u4) + ulong(c)] = z_in[ulong(tok) * ulong(d_u4) + ulong(c)];
    } else {
      x_sorted[ulong(s) * ulong(d_u4) + ulong(c)] = uint4(0u);
    }
  }

  const ulong pad_h_u4 = 64ul * ulong(i_u4);
  if (ulong(gid) < pad_h_u4) {
    const uint pr = gid / i_u4;
    const uint pc = gid - pr * i_u4;
    h_mid_sorted[ulong(num_sorted + pr) * ulong(i_u4) + ulong(pc)] = uint4(0u);
  }
}

#if __METAL_VERSION__ >= 400
// ============================================================================
// 3. C3c Apple10 NAX Prefill Stage 3: Grouped w1 + Fused ClampedReLU2
//    Indirect Grid: plan->w1_grid = (I_exp / 64, num_tiles, 1), TG: (64, 1, 1) (2 SGs, 8 KiB!)
// ============================================================================
template <bool IsBm64>
inline void nc_mxfp4_moe_prefill_w1_impl(
    device bfloat* x_sorted,
    const device uint4* w1_q,
    const device uint8_t* w1_s,
    const device NemochonkMoeGroupTile* tiles,
    const device NemochonkMoeGroupPlan* plan,
    device bfloat* h_mid_sorted,
    constant NemochonkMxfp4MoeParams& p,
    threadgroup bfloat* stage,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= plan->num_tiles) {
    return;
  }
  const uint tg_col_origin = group.x * 64u;
  const uint sg_col_origin = tg_col_origin + sg * kNcPfCols;
  if (sg_col_origin >= p.I_exp) {
    return;
  }
  const NemochonkMoeGroupTile tile = tiles[group.y];
  const uint expert = tile.expert;
  const uint slot_base = tile.slot_base;
  const uint live_rows = tile.count;
  const bool round_bf16 = (p.flags & 1u) != 0u;

  if ((tile.flags & 1u) != 0u && live_rows <= 4u) {
    const uint k_lane = lane & 7u;
    const uint r_id = lane >> 3u;
    const uint n_groups = p.D_lat >> 5u;
    const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x_sorted);

    if (live_rows == 1u) {
      const device uint4* x_row = x_u4 + ulong(slot_base) * ulong(n_groups * 4u);
      const ulong row_stride = ulong(n_groups);
      const ulong exp_base = ulong(expert) * ulong(p.I_exp) * row_stride;
      for (uint pass = 0u; pass < 2u; ++pass) {
        const uint out_row0 = sg_col_origin + pass * 16u + r_id * 4u;
        const ulong b0 = exp_base + ulong(out_row0) * row_stride;
        const ulong b1 = b0 + row_stride;
        const ulong b2 = b0 + 2ul * row_stride;
        const ulong b3 = b0 + 3ul * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = k_lane; g < n_groups; g += 8u) {
          const device uint4* xp = x_row + ulong(g) * 4ul;
          const uint4 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
          acc0 += nc_pf_dot32_1row(w1_q[b0 + g], w1_s[b0 + g], x01, x23, x45, x67);
          acc1 += nc_pf_dot32_1row(w1_q[b1 + g], w1_s[b1 + g], x01, x23, x45, x67);
          acc2 += nc_pf_dot32_1row(w1_q[b2 + g], w1_s[b2 + g], x01, x23, x45, x67);
          acc3 += nc_pf_dot32_1row(w1_q[b3 + g], w1_s[b3 + g], x01, x23, x45, x67);
        }
        const float t0 = float(bfloat(nc_pf_reduce8(acc0)));
        const float t1 = float(bfloat(nc_pf_reduce8(acc1)));
        const float t2 = float(bfloat(nc_pf_reduce8(acc2)));
        const float t3 = float(bfloat(nc_pf_reduce8(acc3)));
        if (k_lane == 0u) {
          const ulong dst = ulong(slot_base) * ulong(p.I_exp) + ulong(out_row0);
          *reinterpret_cast<device bfloat4*>(h_mid_sorted + dst) = bfloat4(
              nc_pf_clamped_relu2_scalar(t0, p.clamp_scale, round_bf16),
              nc_pf_clamped_relu2_scalar(t1, p.clamp_scale, round_bf16),
              nc_pf_clamped_relu2_scalar(t2, p.clamp_scale, round_bf16),
              nc_pf_clamped_relu2_scalar(t3, p.clamp_scale, round_bf16));
        }
      }
      return;
    }
    if (live_rows == 2u) {
      nc_pf_gemv_w1_nr<2u>(
          x_u4, w1_q, w1_s, h_mid_sorted, expert, sg_col_origin, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, r_id, slot_base);
    } else if (live_rows == 3u) {
      nc_pf_gemv_w1_nr<3u>(
          x_u4, w1_q, w1_s, h_mid_sorted, expert, sg_col_origin, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, r_id, slot_base);
    } else {
      nc_pf_gemv_w1_nr<4u>(
          x_u4, w1_q, w1_s, h_mid_sorted, expert, sg_col_origin, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, r_id, slot_base);
    }
    return;
  }

  threadgroup bfloat* my_stage = stage + sg * kNcPfSgStage;
  const ulong exp_col_base = ulong(expert) * ulong(p.I_exp) + ulong(sg_col_origin);
  device bfloat* x_tile = x_sorted + ulong(slot_base) * ulong(p.D_lat);
  device bfloat* out_tile = h_mid_sorted + ulong(slot_base) * ulong(p.I_exp);

  if constexpr (IsBm64) {
    if (live_rows <= 16u) {
      nc_pf_nax_staged_tile<16, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    } else if (live_rows <= 32u) {
      nc_pf_nax_staged_tile<32, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    } else if (live_rows <= 48u) {
      nc_pf_nax_staged_tile<48, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    } else {
      nc_pf_nax_staged_tile<64, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    }
  } else {
    if (live_rows <= 8u) {
      nc_pf_nax_staged_tile<8, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    } else if (live_rows <= 16u) {
      nc_pf_nax_staged_tile<16, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    } else {
      nc_pf_nax_staged_tile<32, true>(
          x_tile, w1_q, w1_s, exp_col_base, p.D_lat, my_stage, lane, live_rows,
          out_tile, p.I_exp, sg_col_origin, p.clamp_scale, round_bf16);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp4_moe_prefill_nax_w1_act_bm64(
    device bfloat* x_sorted [[buffer(0)]],
    const device uint4* w1_q [[buffer(1)]],
    const device uint8_t* w1_s [[buffer(2)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(3)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(4)]],
    device bfloat* h_mid_sorted [[buffer(5)]],
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat stage[2u * kNcPfSgStage]; // 8,192 B -> 4 TGs/core!
  nc_mxfp4_moe_prefill_w1_impl<true>(
      x_sorted, w1_q, w1_s, tiles, plan, h_mid_sorted, p, stage, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp4_moe_prefill_nax_w1_act_bm32(
    device bfloat* x_sorted [[buffer(0)]],
    const device uint4* w1_q [[buffer(1)]],
    const device uint8_t* w1_s [[buffer(2)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(3)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(4)]],
    device bfloat* h_mid_sorted [[buffer(5)]],
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat stage[2u * kNcPfSgStage]; // 8,192 B -> 4 TGs/core!
  nc_mxfp4_moe_prefill_w1_impl<false>(
      x_sorted, w1_q, w1_s, tiles, plan, h_mid_sorted, p, stage, group, tid, lane, sg);
}

// ============================================================================
// 4. C3c Apple10 NAX Prefill Stage 4: Grouped w2
//    Indirect Grid: plan->w2_grid = (ceil(D_lat / 64), num_tiles, 1)
// ============================================================================
template <bool IsBm64>
inline void nc_mxfp4_moe_prefill_w2_impl(
    device bfloat* h_mid_sorted,
    const device uint4* w2_q,
    const device uint8_t* w2_s,
    const device NemochonkMoeGroupTile* tiles,
    const device NemochonkMoeGroupPlan* plan,
    device bfloat* h2_sorted,
    constant NemochonkMxfp4MoeParams& p,
    threadgroup bfloat* stage,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= plan->num_tiles) {
    return;
  }
  const uint tg_col_origin = group.x * 64u;
  const uint sg_col_origin = tg_col_origin + sg * kNcPfCols;
  if (sg_col_origin >= p.D_lat) {
    return;
  }
  const NemochonkMoeGroupTile tile = tiles[group.y];
  const uint expert = tile.expert;
  const uint slot_base = tile.slot_base;
  const uint live_rows = tile.count;

  if ((tile.flags & 1u) != 0u && live_rows <= 4u) {
    const uint n_groups = p.I_exp >> 5u;
    const device uint4* h_u4 = reinterpret_cast<const device uint4*>(h_mid_sorted);

    if (live_rows == 1u) {
      const device uint4* h_row = h_u4 + ulong(slot_base) * ulong(n_groups * 4u);
      const ulong row_stride = ulong(n_groups);
      const ulong exp_base = ulong(expert) * ulong(p.D_lat) * row_stride;
      for (uint rr4 = 0u; rr4 < 32u; rr4 += 4u) {
        const uint d0 = sg_col_origin + rr4;
        const ulong b0 = exp_base + ulong(d0) * row_stride;
        const ulong b1 = b0 + row_stride;
        const ulong b2 = b0 + 2ul * row_stride;
        const ulong b3 = b0 + 3ul * row_stride;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        for (uint g = lane; g < n_groups; g += 32u) {
          const device uint4* hp = h_row + ulong(g) * 4ul;
          const uint4 x01 = hp[0], x23 = hp[1], x45 = hp[2], x67 = hp[3];
          acc0 += nc_pf_dot32_1row(w2_q[b0 + g], w2_s[b0 + g], x01, x23, x45, x67);
          acc1 += nc_pf_dot32_1row(w2_q[b1 + g], w2_s[b1 + g], x01, x23, x45, x67);
          acc2 += nc_pf_dot32_1row(w2_q[b2 + g], w2_s[b2 + g], x01, x23, x45, x67);
          acc3 += nc_pf_dot32_1row(w2_q[b3 + g], w2_s[b3 + g], x01, x23, x45, x67);
        }
        const float s0 = simd_sum(acc0);
        const float s1 = simd_sum(acc1);
        const float s2 = simd_sum(acc2);
        const float s3 = simd_sum(acc3);
        if (lane == 0u) {
          const ulong dst = ulong(slot_base) * ulong(p.D_lat) + ulong(d0);
          *reinterpret_cast<device bfloat4*>(h2_sorted + dst) =
              bfloat4(bfloat(s0), bfloat(s1), bfloat(s2), bfloat(s3));
        }
      }
      return;
    }

    if (live_rows == 2u) {
      nc_pf_gemv_w2_nr<2u>(
          h_u4, w2_q, w2_s, h2_sorted, expert, sg_col_origin, n_groups, p.D_lat, lane, slot_base);
    } else if (live_rows == 3u) {
      nc_pf_gemv_w2_nr<3u>(
          h_u4, w2_q, w2_s, h2_sorted, expert, sg_col_origin, n_groups, p.D_lat, lane, slot_base);
    } else {
      nc_pf_gemv_w2_nr<4u>(
          h_u4, w2_q, w2_s, h2_sorted, expert, sg_col_origin, n_groups, p.D_lat, lane, slot_base);
    }
    return;
  }

  threadgroup bfloat* my_stage = stage + sg * kNcPfSgStage;
  const ulong exp_col_base = ulong(expert) * ulong(p.D_lat) + ulong(sg_col_origin);
  device bfloat* h_tile = h_mid_sorted + ulong(slot_base) * ulong(p.I_exp);
  device bfloat* out_tile = h2_sorted + ulong(slot_base) * ulong(p.D_lat);

  if constexpr (IsBm64) {
    if (live_rows <= 16u) {
      nc_pf_nax_staged_tile<16, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    } else if (live_rows <= 32u) {
      nc_pf_nax_staged_tile<32, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    } else if (live_rows <= 48u) {
      nc_pf_nax_staged_tile<48, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    } else {
      nc_pf_nax_staged_tile<64, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    }
  } else {
    if (live_rows <= 8u) {
      nc_pf_nax_staged_tile<8, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    } else if (live_rows <= 16u) {
      nc_pf_nax_staged_tile<16, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    } else {
      nc_pf_nax_staged_tile<32, false>(
          h_tile, w2_q, w2_s, exp_col_base, p.I_exp, my_stage, lane, live_rows,
          out_tile, p.D_lat, sg_col_origin, 0.0f, false);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp4_moe_prefill_nax_w2_bm64(
    device bfloat* h_mid_sorted [[buffer(0)]],
    const device uint4* w2_q [[buffer(1)]],
    const device uint8_t* w2_s [[buffer(2)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(3)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(4)]],
    device bfloat* h2_sorted [[buffer(5)]],
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat stage[2u * kNcPfSgStage]; // 8,192 B -> 4 TGs/core!
  nc_mxfp4_moe_prefill_w2_impl<true>(
      h_mid_sorted, w2_q, w2_s, tiles, plan, h2_sorted, p, stage, group, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp4_moe_prefill_nax_w2_bm32(
    device bfloat* h_mid_sorted [[buffer(0)]],
    const device uint4* w2_q [[buffer(1)]],
    const device uint8_t* w2_s [[buffer(2)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(3)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(4)]],
    device bfloat* h2_sorted [[buffer(5)]],
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat stage[2u * kNcPfSgStage]; // 8,192 B -> 4 TGs/core!
  nc_mxfp4_moe_prefill_w2_impl<false>(
      h_mid_sorted, w2_q, w2_s, tiles, plan, h2_sorted, p, stage, group, tid, lane, sg);
}
#endif

// ============================================================================
// 5. C3c Apple10 NAX Prefill Stage 5: Direct Sorted Gather + Combine + Latent RMSNorm
//    Grid: (T, 1, 1), TG: (256, 1, 1) — ZERO scatter_unsort, ZERO F32 intermediate!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp4_moe_combine_norm_sorted(
    const device bfloat* h2_sorted [[buffer(0)]],        // [R, D_lat] BF16
    const device uint32_t* route_to_sorted [[buffer(1)]], // [T * top_k] U32
    const device uchar* weights_raw [[buffer(2)]],       // [T, top_k] F32 or BF16
    const device uchar* norm_w_raw [[buffer(3)]],        // [D_lat] BF16 or F32
    device bfloat* z_normed [[buffer(4)]],               // [T, D_lat] BF16
    constant NemochonkMxfp4MoeParams& p [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint D = p.D_lat;
  const uint D4 = D >> 2u;
  const uint K = p.top_k;
  const bool w_is_f32 = ((p.flags >> 2u) & 1u) == 0u;
  const bool norm_is_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const ulong tok_k_base = ulong(t) * ulong(K);

  threadgroup float tg_rw[32];
  threadgroup uint32_t tg_sorted[32];
  for (uint k = tid; k < K && k < 32u; k += 256u) {
    const uint32_t s = route_to_sorted[tok_k_base + ulong(k)];
    tg_sorted[k] = s;
    tg_rw[k] = (s != 0xFFFFFFFFu)
        ? nc_pf_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32)
        : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device bfloat4* h2_4 = reinterpret_cast<const device bfloat4*>(h2_sorted);
  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(z_normed);
  const ulong out_base4 = ulong(t) * ulong(D4);
  const bool single_pass = (D4 <= 256u * 8u);

  bfloat4 cache[8];
  float local_sq = 0.0f;
  uint c_idx = 0u;

  for (uint d4 = tid; d4 < D4; d4 += 256u) {
    float4 comb = float4(0.0f);
    for (uint k = 0u; k < K; ++k) {
      const uint32_t s = (k < 32u) ? tg_sorted[k] : route_to_sorted[tok_k_base + ulong(k)];
      const float rw = (k < 32u)
          ? tg_rw[k]
          : ((s != 0xFFFFFFFFu) ? nc_pf_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32)
                                : 0.0f);
      if (rw != 0.0f && s != 0xFFFFFFFFu) {
        const float4 hv = float4(h2_4[ulong(s) * ulong(D4) + ulong(d4)]);
        comb += rw * hv;
      }
    }
    const bfloat4 c_bf = bfloat4(comb);
    const float4 c_f = float4(c_bf);
    local_sq += dot(c_f, c_f);
    if (single_pass) {
      cache[c_idx++] = c_bf;
    }
  }

  threadgroup float tg_sq[8];
  const float sg_sq = simd_sum(local_sq);
  if (lane == 0u) {
    tg_sq[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq += tg_sq[g];
  }
  const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(D) + p.norm_eps);

  if (single_pass) {
    c_idx = 0u;
    for (uint d4 = tid; d4 < D4; d4 += 256u) {
      const float4 c_f = float4(cache[c_idx++]);
      const float4 nw = nc_pf_read_f32_4(norm_w_raw, ulong(d4), norm_is_f32);
      out4[out_base4 + ulong(d4)] = bfloat4(c_f * inv_rms * nw);
    }
  } else {
    for (uint d4 = tid; d4 < D4; d4 += 256u) {
      float4 comb = float4(0.0f);
      for (uint k = 0u; k < K; ++k) {
        const uint32_t s = (k < 32u) ? tg_sorted[k] : route_to_sorted[tok_k_base + ulong(k)];
        const float rw = (k < 32u)
            ? tg_rw[k]
            : ((s != 0xFFFFFFFFu) ? nc_pf_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32)
                                  : 0.0f);
        if (rw != 0.0f && s != 0xFFFFFFFFu) {
          const float4 hv = float4(h2_4[ulong(s) * ulong(D4) + ulong(d4)]);
          comb += rw * hv;
        }
      }
      const float4 c_f = float4(bfloat4(comb));
      const float4 nw = nc_pf_read_f32_4(norm_w_raw, ulong(d4), norm_is_f32);
      out4[out_base4 + ulong(d4)] = bfloat4(c_f * inv_rms * nw);
    }
  }
}

// ============================================================================
// Wave 2 Apple10 Metal 4 NAX Linear Kernels (`-std=metal4.0 -O3` codegen):
//   6. `nemochonk_bf16_linear_split2_nax_{m32,bm64}`
//   7. `nemochonk_mxfp8_linear_nax_{bm16,bm32,bm64}` (+ fused bit-exact ClampedReLU2)
// ============================================================================
#if __METAL_VERSION__ >= 400
namespace {

inline half4 nc_pf_fp8_e4m3_decode4_unscaled_h4(uint32_t word) {
  const ushort4 b = ushort4(as_type<uchar4>(word));
  const ushort4 v = b & ushort4(127u);
  const ushort4 sign_bit = (b & ushort4(128u)) << 8u;
  const ushort4 u = (v << 7u) | (((v + ushort4(1u)) >> 7u) << 14u) | sign_bit;
  return as_type<half4>(u);
}

inline void nc_pf_stage_mxfp8_32_bf16(
    uint4 p0,
    uint4 p1,
    uint8_t s_bits,
    threadgroup bfloat* dst) {
  threadgroup uint4* dst8 = reinterpret_cast<threadgroup uint4*>(dst);
  if (s_bits <= 246u) {
    const bfloat4 sv = bfloat4(as_type<bfloat>(ushort((uint(s_bits) + 8u) << 7u)));
    const bfloat4 v0 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.x)) * sv;
    const bfloat4 v1 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.y)) * sv;
    dst8[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    const bfloat4 v2 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.z)) * sv;
    const bfloat4 v3 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.w)) * sv;
    dst8[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
    const bfloat4 v4 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.x)) * sv;
    const bfloat4 v5 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.y)) * sv;
    dst8[2] = uint4(as_type<uint2>(v4), as_type<uint2>(v5));
    const bfloat4 v6 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.z)) * sv;
    const bfloat4 v7 = bfloat4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.w)) * sv;
    dst8[3] = uint4(as_type<uint2>(v6), as_type<uint2>(v7));
  } else {
    const float sc = nc_pf_decode_e8m0(s_bits);
    const bfloat4 v0 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.x)) * 256.0f) * sc);
    const bfloat4 v1 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.y)) * 256.0f) * sc);
    dst8[0] = uint4(as_type<uint2>(v0), as_type<uint2>(v1));
    const bfloat4 v2 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.z)) * 256.0f) * sc);
    const bfloat4 v3 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p0.w)) * 256.0f) * sc);
    dst8[1] = uint4(as_type<uint2>(v2), as_type<uint2>(v3));
    const bfloat4 v4 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.x)) * 256.0f) * sc);
    const bfloat4 v5 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.y)) * 256.0f) * sc);
    dst8[2] = uint4(as_type<uint2>(v4), as_type<uint2>(v5));
    const bfloat4 v6 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.z)) * 256.0f) * sc);
    const bfloat4 v7 = bfloat4((float4(nc_pf_fp8_e4m3_decode4_unscaled_h4(p1.w)) * 256.0f) * sc);
    dst8[3] = uint4(as_type<uint2>(v6), as_type<uint2>(v7));
  }
}

#pragma clang fp contract(off)
inline bfloat nc_pf_bf16_linear_epilogue_exact(float acc, float clamp_scale) {
  const float v = float(bfloat(acc));
  if (!(v > 0.0f)) {
    return bfloat(0.0f);
  }
  const float t = clamp_scale * metal::precise::tanh(metal::min(metal::precise::divide(v, clamp_scale), 20.0f));
  return bfloat(t * t);
}
#pragma clang fp contract(fast)

template <int TSM, int TSN, int BK>
inline void nc_pf_bf16_linear_split2_nax_tiled_impl(
    const device bfloat* x,
    const device bfloat* w,
    device bfloat* out0,
    device bfloat* out1,
    constant NemochonkLmHeadParams& p,
    uint2 group,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

  const int M = int(p.M);
  const int N = int(p.V);
  const int K = int(p.K);
  const int m_off = int(group.y) * (TSM * 2) + int(sg >> 1u) * TSM;
  const int n_off = int(group.x) * (TSN * 2) + int(sg & 1u) * TSN;
  if (m_off >= M || n_off >= N) {
    return;
  }

  const int rows = metal::min(TSM, M - m_off);
  const int cols = metal::min(TSN, N - n_off);
  const bool full_mn = (rows == TSM && cols == TSN);

  device bfloat* A = const_cast<device bfloat*>(x) + ulong(m_off) * ulong(K);
  device bfloat* B = const_cast<device bfloat*>(w) + ulong(n_off) * ulong(K);

  dev_tensor_t tA(A, extents_t(K, rows), strides_t{1, K});
  dev_tensor_t tB(B, extents_t(K, cols), strides_t{1, K});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }

  for (int k = 0; k < K; k += BK) {
    if (full_mn && k + BK <= K) {
      auto a = a_chunk(k);
      auto b = b_chunk(k);
      op.run(a, b, Dacc);
    } else {
      const int kk = metal::min(BK, K - k);
      dev_tensor_t vA(A + k, extents_t(kk, rows), strides_t{1, K});
      dev_tensor_t vB(B + k, extents_t(kk, cols), strides_t{1, K});
      op.run(vA, vB, Dacc);
    }
  }

  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, bfloat>();
#pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dout[i] = bfloat(Dacc[i]);
  }

  const uint split_n = p.split_n;
  const uint n1_stride = p.V - split_n;
  if (uint(n_off + cols) <= split_n) {
    device bfloat* D0 = out0 + ulong(m_off) * ulong(split_n) + ulong(n_off);
    dev_tensor_t tD(D0, extents_t(cols, rows), strides_t{1, int(split_n)});
    if (full_mn) {
      Dout.store(tD.template slice<TSN, TSM>(0, 0));
    } else {
      Dout.store(tD);
    }
  } else if (uint(n_off) >= split_n) {
    device bfloat* D1 = out1 + ulong(m_off) * ulong(n1_stride) + ulong(uint(n_off) - split_n);
    dev_tensor_t tD(D1, extents_t(cols, rows), strides_t{1, int(n1_stride)});
    if (full_mn) {
      Dout.store(tD.template slice<TSN, TSM>(0, 0));
    } else {
      Dout.store(tD);
    }
  } else {
#pragma unroll
    for (uint16_t i = 0; i < Dout.get_capacity(); ++i) {
      if (!Dout.is_valid_element(i)) {
        continue;
      }
      const auto idx = Dout.get_multidimensional_index(i);
      const uint c = uint(n_off) + uint(idx[0]);
      const uint r = uint(m_off) + uint(idx[1]);
      if (r < p.M && c < p.V) {
        if (c < split_n) {
          out0[ulong(r) * ulong(split_n) + ulong(c)] = Dout[i];
        } else {
          out1[ulong(r) * ulong(n1_stride) + ulong(c - split_n)] = Dout[i];
        }
      }
    }
  }
}

template <ushort BM>
inline void nc_pf_mxfp8_linear_nax_impl(
    const device bfloat* x,
    const device uint4* w_u4,
    const device uint8_t* scales,
    device bfloat* out,
    constant NemochonkLmHeadParams& p,
    threadgroup bfloat* my_stage,
    uint2 group,
    uint lane,
    uint sg) {
  constexpr uint kCols = 32u;
  constexpr uint kStep = 32u;
  constexpr uint kBK = 64u;

  const uint row0 = group.y * uint(BM);
  const uint col0 = group.x * 64u + sg * kCols;
  if (row0 >= p.M || col0 >= p.V) {
    return;
  }

  const uint live_rows = metal::min(uint(BM), p.M - row0);
  const uint live_cols = metal::min(kCols, p.V - col0);
  const bool full_m = (live_rows == uint(BM));
  const bool full_n = (live_cols == kCols);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

  constexpr auto desc = matmul2d_descriptor(
      int(BM), int(kCols), int(kStep), false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  device bfloat* x_tile = const_cast<device bfloat*>(x) + ulong(row0) * ulong(p.K);
  const strides_t a_str{1, int(p.K)};
  const strides_t b_str{1, int(kBK)};

  auto a_proto = tensor(x_tile, extents<int32_t, int(kStep), int(BM)>(), a_str);
  auto b0 = tensor(my_stage, extents<int32_t, int(kStep), int(kCols)>(), b_str);
  auto b1 = tensor(my_stage + kStep, extents<int32_t, int(kStep), int(kCols)>(), b_str);
  auto acc =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_groups = p.K >> 5u;
  const uint n_pairs = n_groups >> 1u;
  const ulong row_u4 = ulong(n_groups) * 2ul;
  const ulong row_sc = ulong(n_groups);

  const uint w_r0 = lane >> 1u;
  const uint grp = lane & 1u;
  const bool valid0 = (w_r0 < live_cols);
  const bool valid1 = (w_r0 + 16u < live_cols);

  threadgroup bfloat* dst0 = my_stage + w_r0 * kBK + grp * kStep;
  threadgroup bfloat* dst1 = dst0 + 16u * kBK;

  if (!valid0) {
    threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst0);
    z[0] = uint4(0u); z[1] = uint4(0u); z[2] = uint4(0u); z[3] = uint4(0u);
  }
  if (!valid1) {
    threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst1);
    z[0] = uint4(0u); z[1] = uint4(0u); z[2] = uint4(0u); z[3] = uint4(0u);
  }

  const ulong col_r0 = ulong(col0 + w_r0);
  const ulong col_r1 = col_r0 + 16ul;
  const device uint4* wq_row0 = w_u4 + col_r0 * row_u4;
  const device uint8_t* ws_row0 = scales + col_r0 * row_sc;
  const device uint4* wq_row1 = w_u4 + col_r1 * row_u4;
  const device uint8_t* ws_row1 = scales + col_r1 * row_sc;

  uint4 p0_0 = uint4(0u), p1_0 = uint4(0u);
  uint8_t s_0 = 0u;
  uint4 p0_1 = uint4(0u), p1_1 = uint4(0u);
  uint8_t s_1 = 0u;
  if (n_pairs > 0u) {
    const ulong g = ulong(grp);
    if (valid0) {
      p0_0 = wq_row0[g * 2ul + 0ul];
      p1_0 = wq_row0[g * 2ul + 1ul];
      s_0 = ws_row0[g];
    }
    if (valid1) {
      p0_1 = wq_row1[g * 2ul + 0ul];
      p1_1 = wq_row1[g * 2ul + 1ul];
      s_1 = ws_row1[g];
    }
  }

  for (uint step = 0u; step < n_pairs; ++step) {
    if (valid0) {
      nc_pf_stage_mxfp8_32_bf16(p0_0, p1_0, s_0, dst0);
    }
    if (valid1) {
      nc_pf_stage_mxfp8_32_bf16(p0_1, p1_1, s_1, dst1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1u < n_pairs) {
      const ulong ng = ulong((step + 1u) * 2u + grp);
      if (valid0) {
        p0_0 = wq_row0[ng * 2ul + 0ul];
        p1_0 = wq_row0[ng * 2ul + 1ul];
        s_0 = ws_row0[ng];
      }
      if (valid1) {
        p0_1 = wq_row1[ng * 2ul + 0ul];
        p1_1 = wq_row1[ng * 2ul + 1ul];
        s_1 = ws_row1[ng];
      }
    }
    device bfloat* x_k = x_tile + ulong(step * kBK);
    if (full_m) {
      auto av0 = tensor(x_k, extents<int32_t, int(kStep), int(BM)>(), a_str);
      auto av1 = tensor(x_k + ulong(kStep), extents<int32_t, int(kStep), int(BM)>(), a_str);
      op.run(av0, b0, acc);
      op.run(av1, b1, acc);
    } else {
      dev_b_t av0(x_k, extents_t(int(kStep), int(live_rows)), a_str);
      dev_b_t av1(x_k + ulong(kStep), extents_t(int(kStep), int(live_rows)), a_str);
      op.run(av0, b0, acc);
      op.run(av1, b1, acc);
    }
    if (step + 1u < n_pairs || (n_groups & 1u) != 0u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if ((n_groups & 1u) != 0u) {
    const ulong g_last = ulong(n_groups - 1u);
    if (lane < live_cols) {
      const ulong c = ulong(col0 + lane);
      const uint4 p0 = w_u4[c * row_u4 + g_last * 2ul + 0ul];
      const uint4 p1 = w_u4[c * row_u4 + g_last * 2ul + 1ul];
      const uint8_t sb = scales[c * row_sc + g_last];
      nc_pf_stage_mxfp8_32_bf16(p0, p1, sb, my_stage + lane * kBK);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* x_k = x_tile + g_last * ulong(kStep);
    if (full_m) {
      auto av0 = tensor(x_k, extents<int32_t, int(kStep), int(BM)>(), a_str);
      op.run(av0, b0, acc);
    } else {
      dev_b_t av0(x_k, extents_t(int(kStep), int(live_rows)), a_str);
      op.run(av0, b0, acc);
    }
  }

  auto Dout =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), bfloat>();
  if (p.clamp_scale > 0.0f) {
    const float sc = p.clamp_scale;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = nc_pf_bf16_linear_epilogue_exact(acc[i], sc);
    }
  } else {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = bfloat(acc[i]);
    }
  }

  device bfloat* D_base = out + ulong(row0) * ulong(p.V) + ulong(col0);
  dev_b_t tD(D_base, extents_t(int(live_cols), int(live_rows)), strides_t{1, int(p.V)});
  if (full_m && full_n) {
    Dout.store(tD.template slice<int(kCols), int(BM)>(0, 0));
  } else {
    Dout.store(tD);
  }
}

template <int TSM, int TSN>
inline void nc_pf_bf16_linear_split2_nax_splitk_impl(
    const device bfloat* x,
    const device bfloat* w,
    device bfloat* out0,
    device bfloat* out1,
    constant NemochonkLmHeadParams& p,
    threadgroup float* partials,
    uint2 group,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int BK = 64;
  constexpr int KS = 4;

  const int M = int(p.M);
  const int N = int(p.V);
  const int K = int(p.K);
  const int m_off = int(group.y) * TSM;
  const int n_off = int(group.x) * TSN;
  if (m_off >= M || n_off >= N) {
    return;
  }

  const int rows = metal::min(TSM, M - m_off);
  const int cols = metal::min(TSN, N - n_off);
  const bool full_mn = (rows == TSM && cols == TSN);
  const int k_group = int(sg);

  device bfloat* A = const_cast<device bfloat*>(x) + ulong(m_off) * ulong(K);
  device bfloat* B = const_cast<device bfloat*>(w) + ulong(n_off) * ulong(K);

  dev_tensor_t tA(A, extents_t(K, rows), strides_t{1, K});
  dev_tensor_t tB(B, extents_t(K, cols), strides_t{1, K});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
#pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

  const int k_iters = ((K + BK - 1) / BK + KS - 1) / KS;
  for (int it = 0; it < k_iters; ++it) {
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if (k >= K) {
      continue;
    }
    if (full_mn && k + BK <= K) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else {
      const int kk = metal::min(BK, K - k);
      dev_tensor_t vA(A + k, extents_t(kk, rows), strides_t{1, K});
      dev_tensor_t vB(B + k, extents_t(kk, cols), strides_t{1, K});
      op.run(vA, vB, Dacc);
    }
  }

  constexpr int kBlockSize = TSM * TSN; // 512 floats
  if (k_group > 0) {
    tg_tensor_t tP(partials + (k_group - 1) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tP);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_group != 0) {
    return;
  }

#pragma unroll
  for (int g = 0; g < KS - 1; ++g) {
    tg_tensor_t tP(partials + g * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    part.load(tP);
#pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dacc[i] += part[i];
    }
  }

  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, bfloat>();
#pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dout[i] = bfloat(Dacc[i]);
  }

  const uint split_n = p.split_n;
  const uint n1_stride = p.V - split_n;
  if (uint(n_off + cols) <= split_n) {
    device bfloat* D0 = out0 + ulong(m_off) * ulong(split_n) + ulong(n_off);
    dev_tensor_t tD(D0, extents_t(cols, rows), strides_t{1, int(split_n)});
    if (full_mn) {
      Dout.store(tD.template slice<TSN, TSM>(0, 0));
    } else {
      Dout.store(tD);
    }
  } else if (uint(n_off) >= split_n) {
    device bfloat* D1 = out1 + ulong(m_off) * ulong(n1_stride) + ulong(uint(n_off) - split_n);
    dev_tensor_t tD(D1, extents_t(cols, rows), strides_t{1, int(n1_stride)});
    if (full_mn) {
      Dout.store(tD.template slice<TSN, TSM>(0, 0));
    } else {
      Dout.store(tD);
    }
  } else {
#pragma unroll
    for (uint16_t i = 0; i < Dout.get_capacity(); ++i) {
      if (!Dout.is_valid_element(i)) {
        continue;
      }
      const auto idx = Dout.get_multidimensional_index(i);
      const uint c = uint(n_off) + uint(idx[0]);
      const uint r = uint(m_off) + uint(idx[1]);
      if (r < p.M && c < p.V) {
        if (c < split_n) {
          out0[ulong(r) * ulong(split_n) + ulong(c)] = Dout[i];
        } else {
          out1[ulong(r) * ulong(n1_stride) + ulong(c - split_n)] = Dout[i];
        }
      }
    }
  }
}

} // namespace

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_split2_nax_m32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out0 [[buffer(2)]],
    device bfloat* out1 [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)lane;
  threadgroup float partials[3 * 512]; // 6 KiB smem
  if ((p.flags & 1u) != 0u) {
    nc_pf_bf16_linear_split2_nax_splitk_impl<32, 16>(x, w, out0, out1, p, partials, group, sg);
  } else {
    nc_pf_bf16_linear_split2_nax_splitk_impl<16, 32>(x, w, out0, out1, p, partials, group, sg);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_bf16_linear_split2_nax_bm64(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out0 [[buffer(2)]],
    device bfloat* out1 [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)lane;
  if ((p.flags & 1u) != 0u) {
    nc_pf_bf16_linear_split2_nax_tiled_impl<64, 32, 64>(x, w, out0, out1, p, group, sg);
  } else {
    nc_pf_bf16_linear_split2_nax_tiled_impl<32, 32, 64>(x, w, out0, out1, p, group, sg);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp8_linear_nax_bm16(
    const device bfloat* x [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kTSM = 16u;
  constexpr uint kTSN = 32u;
  constexpr uint kBK = 64u;
  constexpr uint kKS = 4u;

  const uint col0 = group.x * kTSN;
  if (col0 >= p.V) {
    return;
  }

  const uint live_rows = metal::min(kTSM, p.M);
  const uint live_cols = metal::min(kTSN, p.V - col0);
  const bool full_m = (live_rows == kTSM);
  const bool full_n = (live_cols == kTSN);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr auto desc = matmul2d_descriptor(
      int(kTSM), int(kTSN), int(kBK), false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  threadgroup bfloat stage[4][32 * 64]; // 16 KiB total (4 KiB/SG); reused for 6 KiB split-K partials
  threadgroup bfloat* my_stage = stage[sg];

  device bfloat* x_tile = const_cast<device bfloat*>(x);
  const strides_t a_str{1, int(p.K)};
  const strides_t b_str{1, int(kBK)};

  auto a_proto = tensor(x_tile, extents<int32_t, int(kBK), int(kTSM)>(), a_str);
  auto b0 = tensor(my_stage, extents<int32_t, int(kBK), int(kTSN)>(), b_str);
  auto acc =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_groups = p.K >> 5u;
  const uint n_pairs = n_groups >> 1u;
  const ulong row_u4 = ulong(n_groups) * 2ul;
  const ulong row_sc = ulong(n_groups);

  const uint w_r0 = lane >> 1u;
  const uint grp = lane & 1u;
  const bool valid0 = (w_r0 < live_cols);
  const bool valid1 = (w_r0 + 16u < live_cols);

  threadgroup bfloat* dst0 = my_stage + w_r0 * kBK + grp * 32u;
  threadgroup bfloat* dst1 = dst0 + 16u * kBK;

  if (!valid0) {
    threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst0);
    z[0] = uint4(0u); z[1] = uint4(0u); z[2] = uint4(0u); z[3] = uint4(0u);
  }
  if (!valid1) {
    threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst1);
    z[0] = uint4(0u); z[1] = uint4(0u); z[2] = uint4(0u); z[3] = uint4(0u);
  }

  const ulong col_r0 = ulong(col0 + w_r0);
  const ulong col_r1 = col_r0 + 16ul;
  const device uint4* wq_row0 = w_u4 + col_r0 * row_u4;
  const device uint8_t* ws_row0 = scales + col_r0 * row_sc;
  const device uint4* wq_row1 = w_u4 + col_r1 * row_u4;
  const device uint8_t* ws_row1 = scales + col_r1 * row_sc;

  uint4 p0_0 = uint4(0u), p1_0 = uint4(0u);
  uint8_t s_0 = 0u;
  uint4 p0_1 = uint4(0u), p1_1 = uint4(0u);
  uint8_t s_1 = 0u;
  if (sg < n_pairs) {
    const ulong g = ulong(sg * 2u + grp);
    if (valid0) {
      p0_0 = wq_row0[g * 2ul + 0ul];
      p1_0 = wq_row0[g * 2ul + 1ul];
      s_0 = ws_row0[g];
    }
    if (valid1) {
      p0_1 = wq_row1[g * 2ul + 0ul];
      p1_1 = wq_row1[g * 2ul + 1ul];
      s_1 = ws_row1[g];
    }
  }

  for (uint step = sg; step < n_pairs; step += kKS) {
    if (valid0) {
      nc_pf_stage_mxfp8_32_bf16(p0_0, p1_0, s_0, dst0);
    }
    if (valid1) {
      nc_pf_stage_mxfp8_32_bf16(p0_1, p1_1, s_1, dst1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + kKS < n_pairs) {
      const ulong ng = ulong((step + kKS) * 2u + grp);
      if (valid0) {
        p0_0 = wq_row0[ng * 2ul + 0ul];
        p1_0 = wq_row0[ng * 2ul + 1ul];
        s_0 = ws_row0[ng];
      }
      if (valid1) {
        p0_1 = wq_row1[ng * 2ul + 0ul];
        p1_1 = wq_row1[ng * 2ul + 1ul];
        s_1 = ws_row1[ng];
      }
    }
    device bfloat* x_k = x_tile + ulong(step * kBK);
    if (full_m) {
      auto av = tensor(x_k, extents<int32_t, int(kBK), int(kTSM)>(), a_str);
      op.run(av, b0, acc);
    } else {
      dev_b_t av(x_k, extents_t(int(kBK), int(live_rows)), a_str);
      op.run(av, b0, acc);
    }
    if (step + kKS < n_pairs) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  constexpr uint kPartElems = kTSM * kTSN;
  threadgroup float* partials = reinterpret_cast<threadgroup float*>(stage);
  if (sg > 0u) {
    tg_f_t tP(partials + (sg - 1u) * kPartElems, extents_t(int(kTSN), int(kTSM)),
              strides_t{1, int(kTSN)});
    acc.store(tP);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) {
    return;
  }

#pragma unroll
  for (uint g = 0u; g < kKS - 1u; ++g) {
    tg_f_t tP(partials + g * kPartElems, extents_t(int(kTSN), int(kTSM)), strides_t{1, int(kTSN)});
    auto part =
        op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), float>();
    part.load(tP);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      acc[i] += part[i];
    }
  }

  auto Dout =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b0), bfloat>();
  if (p.clamp_scale > 0.0f) {
    const float sc = p.clamp_scale;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = nc_pf_bf16_linear_epilogue_exact(acc[i], sc);
    }
  } else {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = bfloat(acc[i]);
    }
  }

  device bfloat* D_base = out + ulong(col0);
  dev_b_t tD(D_base, extents_t(int(live_cols), int(live_rows)), strides_t{1, int(p.V)});
  if (full_m && full_n) {
    Dout.store(tD.template slice<int(kTSN), int(kTSM)>(0, 0));
  } else {
    Dout.store(tD);
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void nemochonk_mxfp8_linear_nax_bm32(
    const device bfloat* x [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup bfloat stage[2][32 * 64];
  nc_pf_mxfp8_linear_nax_impl<32u>(x, w_u4, scales, out, p, stage[sg], group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp8_linear_nax_bm64(
    const device bfloat* x [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NemochonkLmHeadParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kTSM = 32u;
  constexpr uint kTSN = 32u;
  constexpr uint kBK = 64u;
  constexpr uint kBStride = 72u;

  const uint tg_row0 = group.y * 64u;
  const uint tg_col0 = group.x * 64u;
  if (tg_row0 >= p.M || tg_col0 >= p.V) {
    return;
  }

  const uint sg_m = sg >> 1u;
  const uint sg_n = sg & 1u;
  const uint row0 = tg_row0 + sg_m * kTSM;
  const uint col0 = tg_col0 + sg_n * kTSN;
  const bool sg_active = (row0 < p.M && col0 < p.V);
  const uint live_rows = sg_active ? metal::min(kTSM, p.M - row0) : 0u;
  const uint live_cols = sg_active ? metal::min(kTSN, p.V - col0) : 0u;
  const bool full_m = (live_rows == kTSM);
  const bool full_n = (live_cols == kTSN);

  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

  constexpr auto desc = matmul2d_descriptor(
      int(kTSM), int(kTSN), int(kBK), false, true, true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  threadgroup bfloat Ws[64 * kBStride];
  device bfloat* x_tile = const_cast<device bfloat*>(x) + ulong(sg_active ? row0 : 0u) * ulong(p.K);
  const strides_t a_str{1, int(p.K)};
  const strides_t b_str{1, int(kBStride)};

  auto a_proto = tensor(x_tile, extents<int32_t, int(kBK), int(kTSM)>(), a_str);
  auto b_sg =
      tensor(Ws + sg_n * kTSN * kBStride, extents<int32_t, int(kBK), int(kTSN)>(), b_str);
  auto acc =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_sg), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_groups = p.K >> 5u;
  const uint n_pairs = n_groups >> 1u;
  const ulong row_u4 = ulong(n_groups) * 2ul;
  const ulong row_sc = ulong(n_groups);

  const uint w_row_local = tid >> 1u;
  const uint grp = tid & 1u;
  const uint w_col_global = tg_col0 + w_row_local;
  const bool w_valid = (w_col_global < p.V);
  threadgroup bfloat* dst = Ws + w_row_local * kBStride + grp * 32u;

  if (!w_valid) {
    threadgroup uint4* z = reinterpret_cast<threadgroup uint4*>(dst);
    z[0] = uint4(0u); z[1] = uint4(0u); z[2] = uint4(0u); z[3] = uint4(0u);
  }

  const device uint4* wq_row = w_u4 + ulong(w_valid ? w_col_global : 0u) * row_u4;
  const device uint8_t* ws_row = scales + ulong(w_valid ? w_col_global : 0u) * row_sc;

  uint4 p0 = uint4(0u), p1 = uint4(0u);
  uint8_t sb = 0u;
  if (w_valid && n_pairs > 0u) {
    const ulong g0 = ulong(grp);
    p0 = wq_row[g0 * 2ul + 0ul];
    p1 = wq_row[g0 * 2ul + 1ul];
    sb = ws_row[g0];
  }

  for (uint step = 0u; step < n_pairs; ++step) {
    if (w_valid) {
      nc_pf_stage_mxfp8_32_bf16(p0, p1, sb, dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (w_valid && step + 1u < n_pairs) {
      const ulong ng = ulong((step + 1u) * 2u + grp);
      p0 = wq_row[ng * 2ul + 0ul];
      p1 = wq_row[ng * 2ul + 1ul];
      sb = ws_row[ng];
    }
    if (sg_active) {
      device bfloat* x_k = x_tile + ulong(step * kBK);
      if (full_m) {
        auto av = tensor(x_k, extents<int32_t, int(kBK), int(kTSM)>(), a_str);
        op.run(av, b_sg, acc);
      } else {
        dev_b_t av(x_k, extents_t(int(kBK), int(live_rows)), a_str);
        op.run(av, b_sg, acc);
      }
    }
    if (step + 1u < n_pairs) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (!sg_active) {
    return;
  }

  auto Dout =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_sg), bfloat>();
  if (p.clamp_scale > 0.0f) {
    const float sc = p.clamp_scale;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = nc_pf_bf16_linear_epilogue_exact(acc[i], sc);
    }
  } else {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      Dout[i] = bfloat(acc[i]);
    }
  }

  device bfloat* D_base = out + ulong(row0) * ulong(p.V) + ulong(col0);
  dev_b_t tD(D_base, extents_t(int(live_cols), int(live_rows)), strides_t{1, int(p.V)});
  if (full_m && full_n) {
    Dout.store(tD.template slice<int(kTSN), int(kTSM)>(0, 0));
  } else {
    Dout.store(tD);
  }
}
#endif
