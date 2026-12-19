// AOT Fused MoE kernels for Mistral 5 / NemoChonk:
//   1. `nemochonk_clamped_relu2`:
//        bf16(max(0, float(bf16(scale * tanh(x / scale))))^2), vectorized 4 elems/thread.
//   2. `nemochonk_moe_router`:
//        Single-dispatch 256-thread TG per token: sigmoid(l), "score" or "logit" bias,
//        exact deterministic top-K (smaller expert index wins ties), unbiased renorm * routed_scale.
//   3. C3a `nemochonk_mxfp4_moe_decode` (T == 1, 2 dispatches, 0.0 bit-exact):
//        - `nemochonk_mxfp4_moe_w1_act_r4_v2`: 64 rows/TG (4 rows/sub-warp, 0 B SRAM, 0 barriers, 4x MLP)
//        - `nemochonk_mxfp4_moe_w2_combine_norm_t1_v2`: 192 TGs x 128 threads (4 SGs), 4 rows/TG
//          + fused last-TG coherent atomic RMSNorm via `split_arrive_last` / `split_release`
//        - Fallback `nemochonk_mxfp4_moe_w2_combine` + `nemochonk_mxfp4_moe_norm` for top_k > 32 / E > 1024.
//   4. C3b GPU-Grouped MXFP4 MoE (T >= 2, E <= 1024, MAX_TILE = 8, 0 stack spills):
//        - `nemochonk_moe_group_plan`: 1-TG GPU counting sort + 8-token tile planner + indirect grids
//        - `nemochonk_mxfp4_moe_grouped_w1_act`: 64 rows/TG, 64 B SRAM, NR=1 4-row-parallel & NR=2..8 register-clean
//        - `nemochonk_mxfp4_moe_grouped_w2`: 16 rows/TG, 32 B SRAM, NR=1 4-row-parallel & NR=2..8 register-clean
//        - `nemochonk_mxfp4_moe_combine_norm`: deterministic fused weighted combine + latent RMSNorm
// (C3c Apple10 NAX prefill kernels live in `nemochonk_moe_prefill.metal` compiled with `-std=metal4.0 -O3`.)
// Compiled into `paged_attn.metallib` with `-std=metal4.0 -O3 -fno-fast-math` (0 JIT).

#include "nemochonk_abi.h"
#include "../splash_gguf/metal/kernels/common/split_reduce.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

namespace {

inline float nc_moe_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

inline bfloat nc_clamped_relu2_scalar(float x, float scale, bool round_tanh_bf16) {
  if (!(x > 0.0f)) {
    return bfloat(0.0f);
  }
  float t = scale * metal::tanh(metal::min(x / scale, 20.0f));
  if (round_tanh_bf16) {
    t = float(bfloat(t));
  }
  return bfloat(t * t);
}

inline float nc_moe_read_f32(const device uchar* ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float*>(ptr)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(ptr)[idx]);
}

inline float4 nc_moe_read_f32_4(const device uchar* ptr, ulong idx4, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float4*>(ptr)[idx4];
  }
  return float4(reinterpret_cast<const device bfloat4*>(ptr)[idx4]);
}

// Fast packed-uint unscaled E2M1 4-nibble decode (matches `fp_quantized_nax.h:dequantize_fp_x4`,
// 2.4x fewer ALU ops than scalar ushort4 shifts; exact 1/16384 scale).
inline half4 nc_decode_fp4_4_unscaled(uint q) {
  const uint lo = (q & 0x000Fu) | ((q & 0x00F0u) << 12u);
  const uint hi = ((q >> 8u) & 0x000Fu) | ((q & 0xF000u) << 4u);
  const half2 a = as_type<half2>(((lo & 0x00070007u) << 9u) | ((lo & 0x00080008u) << 12u));
  const half2 b = as_type<half2>(((hi & 0x00070007u) << 9u) | ((hi & 0x00080008u) << 12u));
  return half4(a, b);
}

// Exact MLX/Mistral E2M1 4-nibble decode (matches `mlx/backend/metal/kernels/fp4.h`).
inline half4 nc_decode_fp4_4(uint packed16) {
  return nc_decode_fp4_4_unscaled(packed16) * half4(16384.0h);
}

// Exact MLX/Mistral UE8M0 scale decode (matches `mlx/backend/metal/kernels/fp8.h`).
inline float nc_decode_e8m0(uint8_t bits) {
  const uint u =
      (bits == 0u) ? 0x00400000u : ((bits == 0xFFu) ? 0x7FC00000u : (uint(bits) << 23u));
  return as_type<float>(u);
}

// Exact `nc_decode_e8m0(bits) * 16384.0f` for bits < 241 (folds 2^14 into UE8M0 exponent).
inline float nc_decode_e8m0_x16384(uint8_t bits) {
  const uint e = (bits == 0u) ? 14u : (uint(bits) + 14u);
  return as_type<float>(e << 23u);
}

inline float nc_mxfp4_dot32_regs(
    uint4 wq,
    uint8_t s_bits,
    uint4 x01,
    uint4 x23,
    uint4 x45,
    uint4 x67) {
  if (s_bits < 241u) {
    float4 acc = float4(nc_decode_fp4_4_unscaled(wq.x)) * float4(as_type<bfloat4>(x01.xy));
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.x >> 16u)), float4(as_type<bfloat4>(x01.zw)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.y)), float4(as_type<bfloat4>(x23.xy)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.y >> 16u)), float4(as_type<bfloat4>(x23.zw)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.z)), float4(as_type<bfloat4>(x45.xy)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.z >> 16u)), float4(as_type<bfloat4>(x45.zw)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.w)), float4(as_type<bfloat4>(x67.xy)), acc);
    acc = fma(float4(nc_decode_fp4_4_unscaled(wq.w >> 16u)), float4(as_type<bfloat4>(x67.zw)), acc);
    return nc_decode_e8m0_x16384(s_bits) * ((acc.x + acc.y) + (acc.z + acc.w));
  }
  const float scale = nc_decode_e8m0(s_bits);
  float4 acc = float4(nc_decode_fp4_4(wq.x)) * float4(as_type<bfloat4>(x01.xy));
  acc = fma(float4(nc_decode_fp4_4(wq.x >> 16u)), float4(as_type<bfloat4>(x01.zw)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.y)), float4(as_type<bfloat4>(x23.xy)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.y >> 16u)), float4(as_type<bfloat4>(x23.zw)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.z)), float4(as_type<bfloat4>(x45.xy)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.z >> 16u)), float4(as_type<bfloat4>(x45.zw)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.w)), float4(as_type<bfloat4>(x67.xy)), acc);
  acc = fma(float4(nc_decode_fp4_4(wq.w >> 16u)), float4(as_type<bfloat4>(x67.zw)), acc);
  return scale * ((acc.x + acc.y) + (acc.z + acc.w));
}

inline float nc_mxfp4_dot32_dev(uint4 wq, uint8_t s_bits, const device uint4* x_u4) {
  return nc_mxfp4_dot32_regs(wq, s_bits, x_u4[0], x_u4[1], x_u4[2], x_u4[3]);
}

// Low-register 2-row-parallel 32-elem MXFP4 dot product: loads x once into regs, evaluates
// rows sequentially so only ONE float4 accumulator is live at a time (0.0 bit-exact).
inline void nc_mxfp4_dot32_2row_dev(
    uint4 wq0,
    uint4 wq1,
    uint8_t sb0,
    uint8_t sb1,
    const device uint4* xp,
    thread float& acc0,
    thread float& acc1) {
  const uint4 x01 = xp[0];
  const uint4 x23 = xp[1];
  const uint4 x45 = xp[2];
  const uint4 x67 = xp[3];
  acc0 += nc_mxfp4_dot32_regs(wq0, sb0, x01, x23, x45, x67);
  acc1 += nc_mxfp4_dot32_regs(wq1, sb1, x01, x23, x45, x67);
}

// Low-register 4-row-parallel 32-elem MXFP4 dot product: loads x once into regs, evaluates
// rows sequentially (matches `nemochonk_mxfp8_linear_m1` 500+ GB/s register budget, 0.0 bit-exact).
inline void nc_mxfp4_dot32_4row_dev(
    uint4 wq0,
    uint4 wq1,
    uint4 wq2,
    uint4 wq3,
    uint8_t sb0,
    uint8_t sb1,
    uint8_t sb2,
    uint8_t sb3,
    const device uint4* xp,
    thread float& acc0,
    thread float& acc1,
    thread float& acc2,
    thread float& acc3) {
  const uint4 x01 = xp[0];
  const uint4 x23 = xp[1];
  const uint4 x45 = xp[2];
  const uint4 x67 = xp[3];
  acc0 += nc_mxfp4_dot32_regs(wq0, sb0, x01, x23, x45, x67);
  acc1 += nc_mxfp4_dot32_regs(wq1, sb1, x01, x23, x45, x67);
  acc2 += nc_mxfp4_dot32_regs(wq2, sb2, x01, x23, x45, x67);
  acc3 += nc_mxfp4_dot32_regs(wq3, sb3, x01, x23, x45, x67);
}

// Register-clean NR-token (NR in {2..8}) 32-elem MXFP4 dot product: hoists packed uint half2
// FP4 decode ONCE per uint32 word across all NR tokens using scalar `float d[NR]` (zero spills!).
template <uint NR>
inline void nc_mxfp4_dot32_nr_dev(
    uint4 wq,
    uint8_t s_bits,
    const device uint4* x_base,
    const thread uint32_t (&row_ids)[NR],
    ulong row_u4,
    ulong g4,
    thread float (&acc)[NR]) {
  const bool fast_s = (s_bits < 241u);
  const float sc = fast_s ? nc_decode_e8m0_x16384(s_bits) : nc_decode_e8m0(s_bits);
  const device uint4* x_ptrs[NR];
  float d[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    x_ptrs[r] = x_base + ulong(row_ids[r]) * row_u4 + g4;
    d[r] = 0.0f;
  }
#pragma unroll
  for (uint w_idx = 0u; w_idx < 4u; ++w_idx) {
    const uint word = wq[w_idx];
    const half4 h0 = nc_decode_fp4_4_unscaled(word);
    const half4 h1 = nc_decode_fp4_4_unscaled(word >> 16u);
    const float4 w0 = float4(fast_s ? h0 : (h0 * half4(16384.0h)));
    const float4 w1 = float4(fast_s ? h1 : (h1 * half4(16384.0h)));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const uint4 xv = x_ptrs[r][w_idx];
      d[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
          dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    acc[r] = fma(sc, d[r], acc[r]);
  }
}

inline float nc_reduce8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline bool nc_router_better(float cand_s, uint cand_e, float best_s, uint best_e) {
  return (cand_s > best_s) || (cand_s == best_s && cand_e < best_e);
}

// Shared register-clean grouped w1 helper for NR in {2..8} (64 rows/TG, 8 k-lanes/sub-warp).
// Marked `noinline` so NR=5..8 never inflates NR=1..4 register pressure in the caller kernel.
template <uint NR>
__attribute__((noinline)) void nc_grouped_w1_nr(
    const device uint4* z_in,
    const device uint4* w1_q,
    const device uint8_t* w1_s,
    device bfloat* h_mid,
    uint expert,
    uint out_row0,
    uint n_groups,
    uint I_exp,
    float clamp_scale,
    bool round_bf16,
    uint k_lane,
    const threadgroup uint32_t* tg_toks,
    const threadgroup uint32_t* tg_routes) {
  const ulong row_u4 = ulong(n_groups) * 4ul;
  const ulong exp_base = ulong(expert) * ulong(I_exp) * ulong(n_groups);
  uint32_t toks[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    toks[r] = tg_toks[r];
  }
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint out_row = out_row0 + rr;
    if (out_row >= I_exp) {
      break;
    }
    const ulong w_base = exp_base + ulong(out_row) * ulong(n_groups);
    const device uint4* wq_row = w1_q + w_base;
    const device uint8_t* ws_row = w1_s + w_base;

    float a[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      a[r] = 0.0f;
    }
    for (uint g = k_lane; g < n_groups; g += 8u) {
      const uint4 wq = wq_row[g];
      const uint8_t sb = ws_row[g];
      nc_mxfp4_dot32_nr_dev<NR>(wq, sb, z_in, toks, row_u4, ulong(g) * 4ul, a);
    }
    float t[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      t[r] = float(bfloat(nc_reduce8(a[r])));
    }
    if (k_lane == 0u) {
#pragma unroll
      for (uint r = 0u; r < NR; ++r) {
        h_mid[ulong(tg_routes[r]) * ulong(I_exp) + ulong(out_row)] =
            nc_clamped_relu2_scalar(t[r], clamp_scale, round_bf16);
      }
    }
  }
}

// Shared register-clean grouped w2 helper for NR in {2..8} (4 rows/SG, 32 k-lanes/SG).
// Marked `noinline` so NR=5..8 never inflates NR=1..4 register pressure in the caller kernel.
template <uint NR>
__attribute__((noinline)) void nc_grouped_w2_nr(
    const device uint4* h_mid,
    const device uint4* w2_q,
    const device uint8_t* w2_s,
    device bfloat* h2_out,
    uint expert,
    uint d0,
    uint n_groups,
    uint D_lat,
    uint lane,
    const threadgroup uint32_t* tg_routes) {
  const ulong row_u4 = ulong(n_groups) * 4ul;
  const ulong exp_base = ulong(expert) * ulong(D_lat) * ulong(n_groups);
  uint32_t routes[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    routes[r] = tg_routes[r];
  }
  for (uint rr = 0u; rr < 4u; ++rr) {
    const uint d = d0 + rr;
    if (d >= D_lat) {
      break;
    }
    const ulong w_base = exp_base + ulong(d) * ulong(n_groups);
    const device uint4* wq_row = w2_q + w_base;
    const device uint8_t* ws_row = w2_s + w_base;

    float a[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      a[r] = 0.0f;
    }
    for (uint g = lane; g < n_groups; g += 32u) {
      const uint4 wq = wq_row[g];
      const uint8_t sb = ws_row[g];
      nc_mxfp4_dot32_nr_dev<NR>(wq, sb, h_mid, routes, row_u4, ulong(g) * 4ul, a);
    }
    float s[NR];
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      s[r] = simd_sum(a[r]);
    }
    if (lane == 0u) {
#pragma unroll
      for (uint r = 0u; r < NR; ++r) {
        h2_out[ulong(routes[r]) * ulong(D_lat) + ulong(d)] = bfloat(s[r]);
      }
    }
  }
}

} // namespace

// ============================================================================
// 1. nemochonk_clamped_relu2 (vectorized 4 elements/thread)
//    Grid: (ceil(ceil(count / 4) / 256), 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_clamped_relu2(
    const device uchar* x_raw [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant NemochonkClampedRelu2Params& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint base = gid * 4u;
  if (base >= p.count) {
    return;
  }
  const bool round_bf16 = (p.flags & 1u) != 0u;
  const bool in_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const float scale = p.scale;

  if (base + 4u <= p.count) {
    float4 xv;
    if (in_f32) {
      xv = *reinterpret_cast<const device float4*>(
          reinterpret_cast<const device float*>(x_raw) + ulong(base));
    } else {
      xv = float4(*reinterpret_cast<const device bfloat4*>(
          reinterpret_cast<const device bfloat*>(x_raw) + ulong(base)));
    }
    const bfloat4 res = bfloat4(
        nc_clamped_relu2_scalar(xv.x, scale, round_bf16),
        nc_clamped_relu2_scalar(xv.y, scale, round_bf16),
        nc_clamped_relu2_scalar(xv.z, scale, round_bf16),
        nc_clamped_relu2_scalar(xv.w, scale, round_bf16));
    *reinterpret_cast<device bfloat4*>(out + ulong(base)) = res;
  } else {
    for (uint i = base; i < p.count; ++i) {
      const float xv = nc_moe_read_f32(x_raw, ulong(i), in_f32);
      out[i] = nc_clamped_relu2_scalar(xv, scale, round_bf16);
    }
  }
}

// ============================================================================
// 2. nemochonk_moe_router
//    Grid: (T, 1, 1), TG: (256, 1, 1) = 8 SGs (supports E <= 2048, top_k <= 32)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_moe_router(
    const device uchar* logits_raw [[buffer(0)]], // [T, E] F32 or BF16
    const device uchar* bias_raw [[buffer(1)]],   // [E] F32 or BF16 (when has_bias)
    device uint32_t* out_indices [[buffer(2)]],   // [T, top_k] U32
    device float* out_weights [[buffer(3)]],      // [T, top_k] F32
    constant NemochonkMoeRouterParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint E = p.E;
  const uint K = p.top_k;
  const bool bias_in_logit = (p.flags & 1u) != 0u;
  const bool logits_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_bias = ((p.flags >> 2u) & 1u) != 0u;
  const bool bias_f32 = ((p.flags >> 3u) & 1u) != 0u;

  constexpr uint kMaxSlots = 8u; // 8 * 256 = E <= 2048
  float local_s[kMaxSlots];
  float local_p[kMaxSlots];
  int32_t local_id[kMaxSlots];
  uint count = 0u;

  const ulong row_base = ulong(t) * ulong(E);
  for (uint e = tid; e < E && count < kMaxSlots; e += 256u) {
    const float l = nc_moe_read_f32(logits_raw, row_base + ulong(e), logits_f32);
    const float pr = nc_moe_sigmoid_f32(l);
    const float b = has_bias ? nc_moe_read_f32(bias_raw, ulong(e), bias_f32) : 0.0f;
    local_s[count] = bias_in_logit ? (l + b) : (pr + b);
    local_p[count] = pr;
    local_id[count] = int32_t(e);
    ++count;
  }

  threadgroup float tg_s[8];
  threadgroup int32_t tg_i[8];
  threadgroup float tg_p[8];
  threadgroup int32_t tg_win[1];
  threadgroup uint32_t sel_idx[32];
  threadgroup float sel_p[32];

  for (uint k = 0u; k < K; ++k) {
    float best_s = -INFINITY;
    int32_t best_i = -1;
    float best_p = 0.0f;
    for (uint j = 0u; j < count; ++j) {
      const int32_t cid = local_id[j];
      if (cid >= 0) {
        const float cs = local_s[j];
        if (best_i < 0 || nc_router_better(cs, uint(cid), best_s, uint(best_i))) {
          best_s = cs;
          best_i = cid;
          best_p = local_p[j];
        }
      }
    }

#pragma unroll
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const float os = simd_shuffle_xor(best_s, mask);
      const int32_t oi = simd_shuffle_xor(best_i, mask);
      const float op = simd_shuffle_xor(best_p, mask);
      if (oi >= 0 && (best_i < 0 || nc_router_better(os, uint(oi), best_s, uint(best_i)))) {
        best_s = os;
        best_i = oi;
        best_p = op;
      }
    }

    if (lane == 0u) {
      tg_s[sg] = best_s;
      tg_i[sg] = best_i;
      tg_p[sg] = best_p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float ws = (lane < 8u) ? tg_s[lane] : -INFINITY;
      int32_t wi = (lane < 8u) ? tg_i[lane] : -1;
      float wp = (lane < 8u) ? tg_p[lane] : 0.0f;
#pragma unroll
      for (ushort mask = 4; mask > 0; mask >>= 1) {
        const float os = simd_shuffle_xor(ws, mask);
        const int32_t oi = simd_shuffle_xor(wi, mask);
        const float op = simd_shuffle_xor(wp, mask);
        if (oi >= 0 && (wi < 0 || nc_router_better(os, uint(oi), ws, uint(wi)))) {
          ws = os;
          wi = oi;
          wp = op;
        }
      }
      if (lane == 0u) {
        tg_win[0] = wi;
        sel_idx[k] = uint32_t(wi);
        sel_p[k] = wp;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int32_t winner = tg_win[0];
    for (uint j = 0u; j < count; ++j) {
      if (local_id[j] == winner) {
        local_id[j] = -1;
      }
    }
  }

  if (tid == 0u) {
    float sum_p = 0.0f;
    for (uint k = 0u; k < K; ++k) {
      sum_p += sel_p[k];
    }
    const ulong out_base = ulong(t) * ulong(K);
    for (uint k = 0u; k < K; ++k) {
      out_indices[out_base + ulong(k)] = sel_idx[k];
      out_weights[out_base + ulong(k)] =
          (sum_p > 0.0f) ? ((sel_p[k] / sum_p) * p.routed_scale) : 0.0f;
    }
  }
}

// ============================================================================
// 3a. C3a MXFP4 MoE Decode Dispatch 1: 4-Row-Parallel w1 GEMV + ClampedReLU2
//     Grid: (ceil(I_exp / 64), top_k, T), TG: (128, 1, 1) -> 64 rows/TG
//     0 B TG SRAM, 0 barriers, 4x MLP, 1:1 LSU ratio; resets done_cnt[0] = 0
//     when `flags & (1u << 4u)` is set (C3a fused T=1 path).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_moe_w1_act_r4_v2(
    const device uint4* z_in [[buffer(0)]],              // [T, D_lat] BF16 (as uint4 = 8 bf16)
    const device uint4* w1_q [[buffer(1)]],              // [E, I_exp, D_lat/8] U32 (as uint4 = 32 fp4)
    const device uint8_t* w1_s [[buffer(2)]],            // [E, I_exp, D_lat/32] U8
    const device uint32_t* indices [[buffer(3)]],        // [T, top_k] U32
    device bfloat* h_mid [[buffer(4)]],                  // [T, top_k, I_exp] BF16
    device coherent(device) uint* done_cnt [[buffer(5)]], // [1] U32 (zeroed when flags bit 4 set)
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if ((p.flags & (1u << 4u)) != 0u &&
      group.x == 0u && group.y == 0u && group.z == 0u && tid == 0u) {
    done_cnt[0] = 0u;
  }
  const uint slot = group.y;
  const uint t = group.z;
  if (slot >= p.top_k || t >= p.T) {
    return;
  }
  const uint expert = indices[ulong(t) * ulong(p.top_k) + ulong(slot)];
  if (expert >= p.E) {
    return;
  }
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3
  const uint out_row0 = group.x * 64u + sg * 16u + r_id * 4u;
  if (out_row0 >= p.I_exp) {
    return;
  }

  const uint n_groups = p.D_lat >> 5u;
  const device uint4* x_row = z_in + ulong(t) * ulong(n_groups * 4u);
  const ulong row_stride = ulong(n_groups);
  const ulong exp_base = ulong(expert) * ulong(p.I_exp) * row_stride;
  const uint last_row = p.I_exp - 1u;
  const ulong b0 = exp_base + ulong(out_row0) * row_stride;
  const ulong b1 = exp_base + ulong(metal::min(out_row0 + 1u, last_row)) * row_stride;
  const ulong b2 = exp_base + ulong(metal::min(out_row0 + 2u, last_row)) * row_stride;
  const ulong b3 = exp_base + ulong(metal::min(out_row0 + 3u, last_row)) * row_stride;

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += 8u) {
    const uint4 wq0 = w1_q[b0 + g];
    const uint4 wq1 = w1_q[b1 + g];
    const uint4 wq2 = w1_q[b2 + g];
    const uint4 wq3 = w1_q[b3 + g];
    const uint8_t sb0 = w1_s[b0 + g];
    const uint8_t sb1 = w1_s[b1 + g];
    const uint8_t sb2 = w1_s[b2 + g];
    const uint8_t sb3 = w1_s[b3 + g];
    nc_mxfp4_dot32_4row_dev(
        wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
        x_row + ulong(g) * 4ul,
        acc0, acc1, acc2, acc3);
  }

  const float t0 = float(bfloat(nc_reduce8(acc0)));
  const float t1 = float(bfloat(nc_reduce8(acc1)));
  const float t2 = float(bfloat(nc_reduce8(acc2)));
  const float t3 = float(bfloat(nc_reduce8(acc3)));
  if (k_lane == 0u) {
    const bool round_bf16 = (p.flags & 1u) != 0u;
    const ulong dst =
        (ulong(t) * ulong(p.top_k) + ulong(slot)) * ulong(p.I_exp) + ulong(out_row0);
    const bfloat r0 = nc_clamped_relu2_scalar(t0, p.clamp_scale, round_bf16);
    const bfloat r1 = nc_clamped_relu2_scalar(t1, p.clamp_scale, round_bf16);
    const bfloat r2 = nc_clamped_relu2_scalar(t2, p.clamp_scale, round_bf16);
    const bfloat r3 = nc_clamped_relu2_scalar(t3, p.clamp_scale, round_bf16);
    if (out_row0 + 3u < p.I_exp) {
      *reinterpret_cast<device bfloat4*>(h_mid + dst) = bfloat4(r0, r1, r2, r3);
    } else {
      h_mid[dst] = r0;
      if (out_row0 + 1u < p.I_exp) h_mid[dst + 1ul] = r1;
      if (out_row0 + 2u < p.I_exp) h_mid[dst + 2ul] = r2;
    }
  }
}

// ============================================================================
// 3b. C3a MXFP4 MoE Decode (T == 1) Dispatch 2: 4-SG x 4-Row/SG w2 + Combine + Last-TG Norm
//     Grid: (D_lat / 4, 1, 1) = (192, 1, 1), TG: (128, 1, 1) -> 4 SGs (power-of-2 TG)
//     All 4 SGs share 4 rows (4x MLP, 1:1 LSU ratio on h_mid) and split top_k cleanly
//     (slot = sg; slot < top_k; slot += 4). Coherent FP32 staging + `done_cnt` reset by
//     Dispatch 1 (`w1_act_r4`, ordered by MTLBarrierScopeBuffers) + `split_arrive_last` /
//     `split_release` (matching `inkling2_ops.metal`).
//     0.0 bit-exact with w2_combine + norm (exact 8-SG sum order!).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_moe_w2_combine_norm_t1_v2(
    const device uint4* h_mid [[buffer(0)]],             // [1, top_k, I_exp] BF16 (as uint4)
    const device uint4* w2_q [[buffer(1)]],              // [E, D_lat, I_exp/8] U32 (as uint4)
    const device uint8_t* w2_s [[buffer(2)]],            // [E, D_lat, I_exp/32] U8
    const device uint32_t* indices [[buffer(3)]],        // [1, top_k] U32
    const device uchar* weights_raw [[buffer(4)]],       // [1, top_k] F32 or BF16
    const device uchar* norm_w_raw [[buffer(5)]],        // [D_lat] BF16 or F32
    device coherent(device) float* z_comb [[buffer(6)]], // [D_lat] F32 (BF16-quantized)
    device coherent(device) float* tg_sq_buf [[buffer(7)]], // [D_lat / 4] F32
    device atomic_uint* done_cnt [[buffer(8)]],          // [1] U32 (zeroed by Dispatch 1, split_release)
    device bfloat4* z_normed [[buffer(9)]],              // [D_lat / 4] BF16x4
    constant NemochonkMxfp4MoeParams& p [[buffer(10)]],
    uint group_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint num_tgs = p.D_lat >> 2u;
  if (group_x >= num_tgs) {
    return;
  }
  const uint d0 = group_x * 4u;
  const uint n_groups = p.I_exp >> 5u;
  const ulong row_stride = ulong(n_groups);
  const bool w_is_f32 = ((p.flags >> 2u) & 1u) == 0u;
  const bool norm_is_f32 = ((p.flags >> 1u) & 1u) != 0u;

  threadgroup float tg_slot[4][32];
  threadgroup float tg_rw[32];
  for (uint slot = sg; slot < p.top_k; slot += 4u) {
    const uint expert = indices[slot];
    if (expert >= p.E) {
      if (lane == 0u) {
        tg_rw[slot] = 0.0f;
        tg_slot[0][slot] = 0.0f;
        tg_slot[1][slot] = 0.0f;
        tg_slot[2][slot] = 0.0f;
        tg_slot[3][slot] = 0.0f;
      }
      continue;
    }
    const device uint4* h_row = h_mid + ulong(slot) * ulong(n_groups * 4u);
    const ulong b0 = (ulong(expert) * ulong(p.D_lat) + ulong(d0)) * row_stride;
    const ulong b1 = b0 + row_stride;
    const ulong b2 = b0 + 2ul * row_stride;
    const ulong b3 = b0 + 3ul * row_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
      const uint4 wq0 = w2_q[b0 + g];
      const uint4 wq1 = w2_q[b1 + g];
      const uint4 wq2 = w2_q[b2 + g];
      const uint4 wq3 = w2_q[b3 + g];
      const uint8_t sb0 = w2_s[b0 + g];
      const uint8_t sb1 = w2_s[b1 + g];
      const uint8_t sb2 = w2_s[b2 + g];
      const uint8_t sb3 = w2_s[b3 + g];
      nc_mxfp4_dot32_4row_dev(
          wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
          h_row + ulong(g) * 4ul,
          acc0, acc1, acc2, acc3);
    }

    const float dot0 = float(bfloat(simd_sum(acc0)));
    const float dot1 = float(bfloat(simd_sum(acc1)));
    const float dot2 = float(bfloat(simd_sum(acc2)));
    const float dot3 = float(bfloat(simd_sum(acc3)));
    if (lane == 0u) {
      tg_rw[slot] = nc_moe_read_f32(weights_raw, ulong(slot), w_is_f32);
      tg_slot[0][slot] = dot0;
      tg_slot[1][slot] = dot1;
      tg_slot[2][slot] = dot2;
      tg_slot[3][slot] = dot3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float comb = 0.0f;
    if (lane < 4u) {
      for (uint slot = 0u; slot < p.top_k; ++slot) {
        const float rw = tg_rw[slot];
        if (rw != 0.0f) {
          comb += rw * tg_slot[lane][slot];
        }
      }
    }
    const float c0 = float(bfloat(comb));
    if (lane < 4u) {
      // Publish BF16-quantized combined value via coherent scalar float store
      // (`@air.store.device_coherent.f32`, matching `inkling2_ops.metal`).
      z_comb[ulong(d0) + ulong(lane)] = c0;
    }
    const float c1 = simd_shuffle(c0, ushort(1));
    const float c2 = simd_shuffle(c0, ushort(2));
    const float c3 = simd_shuffle(c0, ushort(3));
    if (lane == 0u) {
      const float4 zf = float4(c0, c1, c2, c3);
      tg_sq_buf[group_x] = dot(zf, zf);
    }
  }

  // Last-TG coherent arrival barrier (exact Splash `split_arrive_last` protocol).
  threadgroup uint tg_arrival;
  if (num_tgs > 1u) {
    if (!split_arrive_last(done_cnt, num_tgs, tid, &tg_arrival)) {
      return;
    }
  } else {
    threadgroup_barrier(mem_flags::mem_device);
  }

  // Exact 8-SG-equivalent sum-of-squares reduction (bit-exact with `nemochonk_mxfp4_moe_norm`).
  threadgroup float tg_sq8[8];
  for (uint g = sg; g < 8u; g += 4u) {
    float ls = 0.0f;
    for (uint i = g * 32u + lane; i < num_tgs; i += 256u) {
      ls += tg_sq_buf[i];
    }
    const float sgs = simd_sum(ls);
    if (lane == 0u) {
      tg_sq8[g] = sgs;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq += tg_sq8[g];
  }
  const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(p.D_lat) + p.norm_eps);

  device coherent(device) float4* z_comb4 =
      reinterpret_cast<device coherent(device) float4*>(z_comb);
  for (uint d4 = tid; d4 < num_tgs; d4 += 128u) {
    const float4 vf = z_comb4[d4];
    const float4 nw = nc_moe_read_f32_4(norm_w_raw, ulong(d4), norm_is_f32);
    z_normed[d4] = bfloat4(vf * inv_rms * nw);
  }

  if (num_tgs > 1u) {
    split_release(done_cnt, tid);
  }
}

// ============================================================================
// 3c. Fallback MXFP4 MoE Decode Dispatch 2 & 3 (for top_k > 32 or E > 1024)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_moe_w2_combine(
    const device uint4* h_mid [[buffer(0)]],       // [T, top_k, I_exp] BF16 (as uint4)
    const device uint4* w2_q [[buffer(1)]],        // [E, D_lat, I_exp/8] U32 (as uint4)
    const device uint8_t* w2_s [[buffer(2)]],      // [E, D_lat, I_exp/32] U8
    const device uint32_t* indices [[buffer(3)]],  // [T, top_k] U32
    const device uchar* weights_raw [[buffer(4)]], // [T, top_k] F32 (or BF16)
    device bfloat* z_comb [[buffer(5)]],           // [T, D_lat] BF16
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint t = group.y;
  const uint d = group.x * 4u + sg;
  if (t >= p.T || d >= p.D_lat) {
    return;
  }

  const uint n_groups = p.I_exp >> 5u;
  const bool w_is_f32 = ((p.flags >> 2u) & 1u) == 0u;
  const ulong tok_k_base = ulong(t) * ulong(p.top_k);

  float comb = 0.0f;
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const uint expert = indices[tok_k_base + ulong(slot)];
    if (expert >= p.E) {
      continue;
    }
    const device uint4* h_row = h_mid + (tok_k_base + ulong(slot)) * ulong(n_groups * 4u);
    const ulong w_row_base = (ulong(expert) * ulong(p.D_lat) + ulong(d)) * ulong(n_groups);
    const device uint4* wq_row = w2_q + w_row_base;
    const device uint8_t* ws_row = w2_s + w_row_base;

    float acc = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
      acc += nc_mxfp4_dot32_dev(wq_row[g], ws_row[g], h_row + ulong(g) * 4ul);
    }
    const float dot_slot = float(bfloat(simd_sum(acc)));
    if (lane == 0u) {
      const float rw = nc_moe_read_f32(weights_raw, tok_k_base + ulong(slot), w_is_f32);
      comb += rw * dot_slot;
    }
  }
  if (lane == 0u) {
    z_comb[ulong(t) * ulong(p.D_lat) + ulong(d)] = bfloat(comb);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp4_moe_norm(
    const device bfloat* z_comb [[buffer(0)]],    // [T, D_lat] BF16
    const device uchar* norm_w_raw [[buffer(1)]], // [D_lat] BF16 or F32
    device bfloat* z_normed [[buffer(2)]],        // [T, D_lat] BF16
    constant NemochonkMxfp4MoeParams& p [[buffer(3)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint D = p.D_lat;
  const uint D4 = D >> 2u;
  const bool w_is_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const ulong row_base4 = ulong(t) * ulong(D4);
  const device bfloat4* z4 = reinterpret_cast<const device bfloat4*>(z_comb);
  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(z_normed);

  const bool single_pass = (D4 <= 256u * 8u);
  bfloat4 cache[8];
  float local_sq = 0.0f;
  uint c_idx = 0u;
  for (uint d4 = tid; d4 < D4; d4 += 256u) {
    const bfloat4 vb = z4[row_base4 + ulong(d4)];
    const float4 vf = float4(vb);
    local_sq += dot(vf, vf);
    if (single_pass) {
      cache[c_idx++] = vb;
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

  c_idx = 0u;
  for (uint d4 = tid; d4 < D4; d4 += 256u) {
    const float4 vf = float4(single_pass ? cache[c_idx++] : z4[row_base4 + ulong(d4)]);
    const float4 w = nc_moe_read_f32_4(norm_w_raw, ulong(d4), w_is_f32);
    out4[row_base4 + ulong(d4)] = bfloat4(vf * inv_rms * w);
  }
}

// ============================================================================
// 4a. C3b GPU-Grouped MXFP4 MoE Stage 1: Counting Sort & MAX_TILE=8 Planner
//     Grid: (1, 1, 1), TG: (256, 1, 1) (zero CPU sync, supports E <= 1024)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_moe_group_plan(
    const device uint32_t* indices [[buffer(0)]],       // [T * top_k]
    device uint32_t* active_experts [[buffer(1)]],      // [max_active]
    device uint32_t* expert_offsets [[buffer(2)]],      // [max_active + 1]
    device uint32_t* sorted_tok_slot [[buffer(3)]],     // [T * top_k]
    device NemochonkMoeGroupTile* tiles [[buffer(4)]],  // [T * top_k]
    device NemochonkMoeGroupPlan* plan [[buffer(5)]],   // [1]
    constant NemochonkMxfp4MoeParams& p [[buffer(6)]],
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
    const uint nt = (c + 7u) >> 3u; // MAX_TILE = 8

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

    const uint act_idx = base_act + sg_a + a_off;
    const uint tile_start = base_tile + sg_t + t_off;
    const uint slot_start = base_slot + sg_s + s_off;

    if (e < E) {
      atomic_store_explicit(&cursors[e], slot_start, memory_order_relaxed);
      if (c > 0u) {
        active_experts[act_idx] = e;
        expert_offsets[act_idx] = slot_start;
        for (uint ti = 0u; ti < nt; ++ti) {
          const uint live = metal::min(8u, c - ti * 8u);
          tiles[tile_start + ti] = {e, slot_start + ti * 8u, live, 0u};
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
    }
  }

  if (tid == 0u) {
    expert_offsets[base_act] = base_slot;
    plan->num_active = base_act;
    plan->num_tiles = base_tile;
    plan->num_sorted = base_slot;
    plan->_pad1 = 0u;
    plan->w1_grid[0] = (base_tile > 0u) ? ((p.I_exp + 63u) / 64u) : 0u;
    plan->w1_grid[1] = base_tile;
    plan->w1_grid[2] = 1u;
    plan->_pad2 = 0u;
    plan->w2_grid[0] = (base_tile > 0u) ? ((p.D_lat + 15u) / 16u) : 0u;
    plan->w2_grid[1] = base_tile;
    plan->w2_grid[2] = 1u;
    plan->_pad3 = 0u;
  }
}

// ============================================================================
// 4b. C3b GPU-Grouped MXFP4 MoE Stage 2: Register-Clean Grouped w1 + ClampedReLU2
//     Indirect Grid: plan->w1_grid = (ceil(I_exp / 64), num_tiles, 1), TG: (128, 1, 1)
//     32 B TG SRAM (zero tg_x), 0 stack spills, 4-row-parallel NR=1 fast path!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_moe_grouped_w1_act(
    const device uint4* z_in [[buffer(0)]],             // [T, D_lat] BF16 (as uint4)
    const device uint4* w1_q [[buffer(1)]],             // [E, I_exp, D_lat/8] U32 (as uint4)
    const device uint8_t* w1_s [[buffer(2)]],           // [E, I_exp, D_lat/32] U8
    const device uint32_t* sorted_tok_slot [[buffer(3)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(4)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(5)]],
    device bfloat* h_mid [[buffer(6)]],                 // [T * top_k, I_exp] BF16
    constant NemochonkMxfp4MoeParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= plan->num_tiles) {
    return;
  }
  const NemochonkMoeGroupTile tile = tiles[group.y];
  const uint expert = tile.expert;
  const uint n_rows = tile.count;
  const uint n_groups = p.D_lat >> 5u;
  const uint n_u4 = n_groups * 4u;

  threadgroup uint32_t tg_routes[8];
  threadgroup uint32_t tg_toks[8];
  if (tid < n_rows) {
    const uint r = sorted_tok_slot[tile.slot_base + tid];
    tg_routes[tid] = r;
    tg_toks[tid] = r / p.top_k;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3
  const uint out_row0 = group.x * 64u + sg * 16u + r_id * 4u;
  if (out_row0 >= p.I_exp) {
    return;
  }
  const bool round_bf16 = (p.flags & 1u) != 0u;

  if (n_rows == 1u) {
    const device uint4* x_row = z_in + ulong(tg_toks[0]) * ulong(n_u4);
    const ulong row_stride = ulong(n_groups);
    const ulong exp_base = ulong(expert) * ulong(p.I_exp) * row_stride;
    const uint last_row = p.I_exp - 1u;
    const ulong b0 = exp_base + ulong(out_row0) * row_stride;
    const ulong b1 = exp_base + ulong(metal::min(out_row0 + 1u, last_row)) * row_stride;
    const ulong b2 = exp_base + ulong(metal::min(out_row0 + 2u, last_row)) * row_stride;
    const ulong b3 = exp_base + ulong(metal::min(out_row0 + 3u, last_row)) * row_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = k_lane; g < n_groups; g += 8u) {
      const uint4 wq0 = w1_q[b0 + g];
      const uint4 wq1 = w1_q[b1 + g];
      const uint4 wq2 = w1_q[b2 + g];
      const uint4 wq3 = w1_q[b3 + g];
      const uint8_t sb0 = w1_s[b0 + g];
      const uint8_t sb1 = w1_s[b1 + g];
      const uint8_t sb2 = w1_s[b2 + g];
      const uint8_t sb3 = w1_s[b3 + g];
      nc_mxfp4_dot32_4row_dev(
          wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
          x_row + ulong(g) * 4ul,
          acc0, acc1, acc2, acc3);
    }

    const float t0 = float(bfloat(nc_reduce8(acc0)));
    const float t1 = float(bfloat(nc_reduce8(acc1)));
    const float t2 = float(bfloat(nc_reduce8(acc2)));
    const float t3 = float(bfloat(nc_reduce8(acc3)));
    if (k_lane == 0u) {
      const ulong dst = ulong(tg_routes[0]) * ulong(p.I_exp) + ulong(out_row0);
      const bfloat r0 = nc_clamped_relu2_scalar(t0, p.clamp_scale, round_bf16);
      const bfloat r1 = nc_clamped_relu2_scalar(t1, p.clamp_scale, round_bf16);
      const bfloat r2 = nc_clamped_relu2_scalar(t2, p.clamp_scale, round_bf16);
      const bfloat r3 = nc_clamped_relu2_scalar(t3, p.clamp_scale, round_bf16);
      if (out_row0 + 3u < p.I_exp) {
        *reinterpret_cast<device bfloat4*>(h_mid + dst) = bfloat4(r0, r1, r2, r3);
      } else {
        h_mid[dst] = r0;
        if (out_row0 + 1u < p.I_exp) h_mid[dst + 1ul] = r1;
        if (out_row0 + 2u < p.I_exp) h_mid[dst + 2ul] = r2;
      }
    }
    return;
  }

  switch (n_rows) {
    case 2u:
      nc_grouped_w1_nr<2u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    case 3u:
      nc_grouped_w1_nr<3u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    case 4u:
      nc_grouped_w1_nr<4u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    case 5u:
      nc_grouped_w1_nr<5u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    case 6u:
      nc_grouped_w1_nr<6u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    case 7u:
      nc_grouped_w1_nr<7u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
    default:
      nc_grouped_w1_nr<8u>(
          z_in, w1_q, w1_s, h_mid, expert, out_row0, n_groups, p.I_exp,
          p.clamp_scale, round_bf16, k_lane, tg_toks, tg_routes);
      break;
  }
}

// ============================================================================
// 4c. C3b GPU-Grouped MXFP4 MoE Stage 3: Register-Clean Grouped w2 (16 rows/TG)
//     Indirect Grid: plan->w2_grid = (ceil(D_lat / 16), num_tiles, 1), TG: (128, 1, 1)
//     32 B TG SRAM, 0 stack spills, 4-row-parallel NR=1 fast path & NR=2..8!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_mxfp4_moe_grouped_w2(
    const device uint4* h_mid [[buffer(0)]],             // [T * top_k, I_exp] BF16 (as uint4)
    const device uint4* w2_q [[buffer(1)]],              // [E, D_lat, I_exp/8] U32 (as uint4)
    const device uint8_t* w2_s [[buffer(2)]],            // [E, D_lat, I_exp/32] U8
    const device uint32_t* sorted_tok_slot [[buffer(3)]],
    const device NemochonkMoeGroupTile* tiles [[buffer(4)]],
    const device NemochonkMoeGroupPlan* plan [[buffer(5)]],
    device bfloat* h2_out [[buffer(6)]],                 // [T * top_k, D_lat] BF16
    constant NemochonkMxfp4MoeParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= plan->num_tiles) {
    return;
  }
  const NemochonkMoeGroupTile tile = tiles[group.y];
  const uint expert = tile.expert;
  const uint n_rows = tile.count;

  threadgroup uint32_t tg_routes[8];
  if (tid < n_rows) {
    tg_routes[tid] = sorted_tok_slot[tile.slot_base + tid];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint d0 = group.x * 16u + sg * 4u;
  if (d0 >= p.D_lat) {
    return;
  }

  const uint n_groups = p.I_exp >> 5u;
  const ulong row_u4 = ulong(n_groups) * 4ul;

  if (n_rows == 1u) {
    const device uint4* h_row = h_mid + ulong(tg_routes[0]) * row_u4;
    const ulong row_stride = ulong(n_groups);
    const ulong exp_base = ulong(expert) * ulong(p.D_lat) * row_stride;
    const uint last_d = p.D_lat - 1u;
    const ulong b0 = exp_base + ulong(d0) * row_stride;
    const ulong b1 = exp_base + ulong(metal::min(d0 + 1u, last_d)) * row_stride;
    const ulong b2 = exp_base + ulong(metal::min(d0 + 2u, last_d)) * row_stride;
    const ulong b3 = exp_base + ulong(metal::min(d0 + 3u, last_d)) * row_stride;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint g = lane; g < n_groups; g += 32u) {
      const uint4 wq0 = w2_q[b0 + g];
      const uint4 wq1 = w2_q[b1 + g];
      const uint4 wq2 = w2_q[b2 + g];
      const uint4 wq3 = w2_q[b3 + g];
      const uint8_t sb0 = w2_s[b0 + g];
      const uint8_t sb1 = w2_s[b1 + g];
      const uint8_t sb2 = w2_s[b2 + g];
      const uint8_t sb3 = w2_s[b3 + g];
      nc_mxfp4_dot32_4row_dev(
          wq0, wq1, wq2, wq3, sb0, sb1, sb2, sb3,
          h_row + ulong(g) * 4ul,
          acc0, acc1, acc2, acc3);
    }

    const float s0 = simd_sum(acc0);
    const float s1 = simd_sum(acc1);
    const float s2 = simd_sum(acc2);
    const float s3 = simd_sum(acc3);
    if (lane == 0u) {
      const ulong dst = ulong(tg_routes[0]) * ulong(p.D_lat) + ulong(d0);
      if (d0 + 3u < p.D_lat) {
        *reinterpret_cast<device bfloat4*>(h2_out + dst) =
            bfloat4(bfloat(s0), bfloat(s1), bfloat(s2), bfloat(s3));
      } else {
        h2_out[dst] = bfloat(s0);
        if (d0 + 1u < p.D_lat) h2_out[dst + 1ul] = bfloat(s1);
        if (d0 + 2u < p.D_lat) h2_out[dst + 2ul] = bfloat(s2);
      }
    }
    return;
  }

  switch (n_rows) {
    case 2u:
      nc_grouped_w2_nr<2u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    case 3u:
      nc_grouped_w2_nr<3u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    case 4u:
      nc_grouped_w2_nr<4u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    case 5u:
      nc_grouped_w2_nr<5u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    case 6u:
      nc_grouped_w2_nr<6u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    case 7u:
      nc_grouped_w2_nr<7u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
    default:
      nc_grouped_w2_nr<8u>(
          h_mid, w2_q, w2_s, h2_out, expert, d0, n_groups, p.D_lat, lane, tg_routes);
      break;
  }
}

// ============================================================================
// 4d. C3b GPU-Grouped MXFP4 MoE Stage 4: Fused Deterministic Combine + Latent RMSNorm
//     Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_mxfp4_moe_combine_norm(
    const device bfloat* h2_out [[buffer(0)]],     // [T, top_k, D_lat] BF16
    const device uint32_t* indices [[buffer(1)]],  // [T, top_k] U32
    const device uchar* weights_raw [[buffer(2)]], // [T, top_k] F32 or BF16
    const device uchar* norm_w_raw [[buffer(3)]],  // [D_lat] BF16 or F32
    device bfloat* z_normed [[buffer(4)]],         // [T, D_lat] BF16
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
  for (uint k = tid; k < K && k < 32u; k += 256u) {
    const uint e = indices[tok_k_base + ulong(k)];
    tg_rw[k] = (e < p.E) ? nc_moe_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32) : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device bfloat4* h2_4 = reinterpret_cast<const device bfloat4*>(h2_out);
  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(z_normed);
  const ulong out_base4 = ulong(t) * ulong(D4);
  const bool single_pass = (D4 <= 256u * 8u);

  bfloat4 cache[8];
  float local_sq = 0.0f;
  uint c_idx = 0u;

  for (uint d4 = tid; d4 < D4; d4 += 256u) {
    float4 comb = float4(0.0f);
    for (uint k = 0u; k < K; ++k) {
      const float rw = (k < 32u)
          ? tg_rw[k]
          : ((indices[tok_k_base + ulong(k)] < p.E)
                 ? nc_moe_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32)
                 : 0.0f);
      if (rw != 0.0f) {
        const float4 hv = float4(h2_4[(tok_k_base + ulong(k)) * ulong(D4) + ulong(d4)]);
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
      const float4 nw = nc_moe_read_f32_4(norm_w_raw, ulong(d4), norm_is_f32);
      out4[out_base4 + ulong(d4)] = bfloat4(c_f * inv_rms * nw);
    }
  } else {
    for (uint d4 = tid; d4 < D4; d4 += 256u) {
      float4 comb = float4(0.0f);
      for (uint k = 0u; k < K; ++k) {
        const float rw = (k < 32u)
            ? tg_rw[k]
            : ((indices[tok_k_base + ulong(k)] < p.E)
                   ? nc_moe_read_f32(weights_raw, tok_k_base + ulong(k), w_is_f32)
                   : 0.0f);
        if (rw != 0.0f) {
          const float4 hv = float4(h2_4[(tok_k_base + ulong(k)) * ulong(D4) + ulong(d4)]);
          comb += rw * hv;
        }
      }
      const float4 c_f = float4(bfloat4(comb));
      const float4 nw = nc_moe_read_f32_4(norm_w_raw, ulong(d4), norm_is_f32);
      out4[out_base4 + ulong(d4)] = bfloat4(c_f * inv_rms * nw);
    }
  }
}
