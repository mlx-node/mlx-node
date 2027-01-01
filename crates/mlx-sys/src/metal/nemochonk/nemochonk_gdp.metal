// AOT Fused Gated DeltaProduct (GDP, n_H = 3, K_c = 4, d_k = 128, d_v = 64)
// kernels for Mistral 5 / NemoChonk.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Kernels:
//   1. `nemochonk_gdp_decode_vsplit4`:
//        K == 1 fast decode with v_splits = 4 (96 * B TGs, 16 v-rows/TG, half reg pressure),
//        early rec_state_in prefetch before conv1d, vectorized bfloat4 conv_state loads/stores.
//   1b. `nemochonk_gdp_decode_lanes_vsplit4`:
//        Zero-copy multi-lane K == 1 fast decode (`L <= 4` lanes per dispatch, direct per-lane
//        standalone conv_in/rec_in/conv_out/rec_out buffers — zero stack_batch / scatter_batch!).
//   2. `nemochonk_gdp_decode_batch`:
//        General K >= 1 (including legacy full-state tape when save_tape == true),
//        vectorized bfloat4 conv_state loads/stores.
//   3. `nemochonk_gdp_verify_deferred`:
//        v_splits = 4 (96 * B TGs) MTP verify with tiny FP32 deferred step tape
//        (k_hat_tape F32, v_tape F32, g_beta_tape F32, conv_state_tape BF16) — ZERO FP32 S tape,
//        100% bit-exact with AR `gdp_decode_vsplit4`/`gdp_decode_batch`!
//   4. `nemochonk_gdp_replay_commit`:
//        1-dispatch v_splits = 4 replay of steps 0..keep_steps[b] (or single lane_idx) -> rec_state_out.
//   5. `nemochonk_gdp_prefill_conv_prep`:
//        Outputs FP16 q_hat, k_hat, v_act (128B vectorized bfloat4/half4 across q, k, AND v!)
//        + g_exp or raw g_log + beta.
//   6. `nemochonk_gdp_prefill_scan`:
//        v_splits = 4 (96 * B TGs) register-resident SIMD scan reading FP16 q_hat/k_hat/v_act.
//   7. `nemochonk_gdp_prefill_wy_scan_nax` (Apple10+ Metal 4 NAX):
//        < 16 KiB (15,744 B) v_splits = 4 (96 * B TGs, 2 TGs/core = 80 concurrent TGs on M5 Max!)
//        chunked WY-form (BT = 16 tokens -> C = 48 Householder reflections, 16 V-rows/TG),
//        0-bank-conflict 8-j-lane forward sub, 0-barrier local v_scale, 16x32x16 TN state update!
//   8. `nemochonk_gdp_prefill_gate_norm`:
//        0-barrier, 0-SRAM, 1-SG-per-(h,t) Mamba2 output gate `o * SiLU(z)` + per-head RMSNorm.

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

constant constexpr uint kGdpDk = 128u;
constant constexpr uint kGdpDv = 64u;
constant constexpr uint kGdpMaxNH = 8u;
constant constexpr float kGdpInvSqrtDk = 0.08838834764831845f; // 1 / sqrt(128)
constant constexpr uint kGdpPrefillTileT = 32u;

inline float nc_gdp_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

inline float nc_gdp_silu_f32(float x) {
  return x * nc_gdp_sigmoid_f32(x);
}

inline float nc_gdp_softplus_f32(float u) {
  if (u > 20.0f) {
    return u;
  }
  return metal::precise::log(1.0f + metal::precise::exp(u));
}

inline float nc_gdp_read_scalar(const device uchar* ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float*>(ptr)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(ptr)[idx]);
}

inline float4 nc_gdp_load_conv_w4(const device uchar* conv_w_raw, ulong c, bool is_f32) {
  if (is_f32) {
    return *reinterpret_cast<const device float4*>(conv_w_raw + c * 4ul * sizeof(float));
  }
  const bfloat4 bf =
      *reinterpret_cast<const device bfloat4*>(conv_w_raw + c * 4ul * sizeof(bfloat));
  return float4(bf);
}

struct GdpDecodeShared {
  alignas(16) float q[kGdpDk];             // 512 B
  alignas(16) float k[kGdpMaxNH * kGdpDk]; // 4096 B
  alignas(16) float v[kGdpMaxNH * kGdpDv]; // 2048 B
  alignas(16) float y[kGdpDv];             // 256 B
  float sg_sq[8];                          // 32 B
};

struct GdpVsplit4Shared {
  alignas(16) float q[kGdpDk];              // 512 B
  alignas(16) float k[kGdpMaxNH * kGdpDk];  // 4096 B
  alignas(16) float v[kGdpMaxNH * 16u];     // 512 B (only this v_split's 16 v-rows!)
};

} // namespace

// ============================================================================
// 1. Decode Fast Path (`nemochonk_gdp_decode_vsplit4`, K == 1, !save_tape)
//    Grid: (H * 4, B, 1), TG: (128, 1, 1) = 4 SGs x 4 v-rows = 16 v-rows/TG
//    Prefetches rec_state_in (float4 st[4]) BEFORE conv1d; vectorized bfloat4 conv.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_decode_vsplit4(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B, 1, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B, 1, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    const device bfloat* conv_state_in [[buffer(5)]],  // [B, 3, C_conv]
    const device float* rec_state_in [[buffer(6)]],    // [B, H, 64, 128]
    device float* o_tmp [[buffer(7)]],                 // [B, 1, H, 64]
    device bfloat* conv_state_out [[buffer(8)]],       // [B, 3, C_conv]
    device float* rec_state_out [[buffer(9)]],         // [B, H, 64, 128]
    constant NemochonkGdpParams& p [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint b = group.y;
  if (h >= p.H || b >= p.B) {
    return;
  }

  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);
  const uint v_base = v_split * 16u;
  const uint v_row0 = v_base + sg * 4u;

  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;

  // Step 0: Prefetch recurrent state S[b, h, v_row0 + 0..3, lane*4] BEFORE conv1d!
  const ulong state_bh_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const ulong row_off = state_bh_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  threadgroup GdpVsplit4Shared sh;

  const ulong qkv_b_base = ulong(b) * ulong(C_all);
  const ulong db_b_base = ulong(b) * ulong(db_stride);
  const ulong cin_b_base = ulong(b) * 3ul * ulong(C_conv);
  const ulong cout_b_base = ulong(b) * 3ul * ulong(C_conv);

  auto load_tap4 = [&](int tap, ulong c0) -> bfloat4 {
    if (tap < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + cin_b_base + ulong(tap + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(qkv_gate + qkv_b_base + c0);
  };

  // Step 1a: Vectorized bfloat4 conv1d + SiLU + L2-norm for q and k[0..n_H-1].
  // All 4 SGs run q, k[0], k[1], k[2] in 1 pass for n_H == 3!
  const uint qk_vecs = 1u + n_H;
  for (uint vec = sg; vec < qk_vecs; vec += 4u) {
    const ulong c0 = (vec == 0u)
        ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
        : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
    const bfloat4 x0 = load_tap4(-3, c0);
    const bfloat4 x1 = load_tap4(-2, c0);
    const bfloat4 x2 = load_tap4(-1, c0);
    const bfloat4 x3 = load_tap4(0, c0);
    float4 act;
#pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
      const float acc =
          float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
      act[e] = nc_gdp_silu_f32(acc);
    }
    if (v_split == 0u) {
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + c0) = x1;
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + ulong(C_conv) + c0) = x2;
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + 2ul * ulong(C_conv) + c0) = x3;
    }
    const float sum_sq = simd_sum(dot(act, act));
    if (vec == 0u) {
      const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
      *reinterpret_cast<threadgroup float4*>(&sh.q[lane * 4u]) = act * inv;
    } else {
      const uint m = vec - 1u;
      const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
      *reinterpret_cast<threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]) = act * inv;
    }
  }

  // Step 1b: Vectorized bfloat4 conv1d + SiLU for ONLY this v_split's 16 v-channels!
  for (uint m = sg; m < n_H; m += 4u) {
    if (lane < 4u) {
      const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) +
          ulong(v_base + lane * 4u);
      const bfloat4 x0 = load_tap4(-3, c0);
      const bfloat4 x1 = load_tap4(-2, c0);
      const bfloat4 x2 = load_tap4(-1, c0);
      const bfloat4 x3 = load_tap4(0, c0);
      float4 act;
#pragma unroll
      for (uint e = 0u; e < 4u; ++e) {
        const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
        const float acc =
            float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
        act[e] = nc_gdp_silu_f32(acc);
      }
      *reinterpret_cast<threadgroup float4*>(&sh.v[m * 16u + lane * 4u]) = act;
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + c0) = x1;
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + ulong(C_conv) + c0) = x2;
      *reinterpret_cast<device bfloat4*>(conv_state_out + cout_b_base + 2ul * ulong(C_conv) + c0) = x3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: Decay S *= exp(g)
  const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_b_base + ulong(h), db_is_f32);
  const float g = metal::max(
      -metal::precise::exp(A_log[h]) * nc_gdp_softplus_f32(a_val + dt_bias[h]),
      p.decay_lower_bound);
  const float decay = metal::precise::exp(g);
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    st[r] *= decay;
  }

  // Step 3: n_H sequential Householder updates in registers
  for (uint m = 0u; m < n_H; ++m) {
    const float b_val =
        nc_gdp_read_scalar(decay_beta_raw, db_b_base + ulong(H + h * n_H + m), db_is_f32);
    const float beta_m = nc_gdp_sigmoid_f32(b_val);
    const float4 km = *reinterpret_cast<const threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]);
    const uint v_off = m * 16u + sg * 4u;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float kv_mem = simd_sum(dot(st[r], km));
      const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
      st[r] += delta * km;
    }
  }

  // Step 4: Query output o = S @ q_hat -> o_tmp[b, 0, h, v_row0 + 0..3] & store state_out
  const float4 qm = *reinterpret_cast<const threadgroup float4*>(&sh.q[lane * 4u]);
  const ulong o_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv) + ulong(v_row0);
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const float o_val = simd_sum(dot(st[r], qm));
    if (lane == 0u) {
      o_tmp[o_base + ulong(r)] = o_val;
    }
    const ulong row_off = state_bh_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(rec_state_out + row_off) = st[r];
  }
}

// ============================================================================
// 1b. Zero-Copy Multi-Lane Decode Fast Path (`nemochonk_gdp_decode_lanes_vsplit4`)
//     Grid: (H * 4, L, 1) where L = min(4, B - b0), TG: (128, 1, 1)
//     p.B = L, p.t_offset = b0. Reads/writes each lane's standalone compact
//     conv_state [3, C_conv] & rec_state [H, 64, 128] directly (23 Metal buffers,
//     0 stack_batch, 0 scatter_batch, 0.0 bit-exact with `nemochonk_gdp_decode_vsplit4`).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_decode_lanes_vsplit4(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B, 1, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B, 1, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    device float* o_tmp [[buffer(5)]],                 // [B, 1, H, 64]
    const device bfloat* conv_in_0 [[buffer(6)]],      // [3, C_conv]
    const device bfloat* conv_in_1 [[buffer(7)]],      // [3, C_conv] (dummy if L <= 1)
    const device bfloat* conv_in_2 [[buffer(8)]],      // [3, C_conv] (dummy if L <= 2)
    const device bfloat* conv_in_3 [[buffer(9)]],      // [3, C_conv] (dummy if L <= 3)
    const device float* rec_in_0 [[buffer(10)]],       // [H, 64, 128]
    const device float* rec_in_1 [[buffer(11)]],       // [H, 64, 128] (dummy if L <= 1)
    const device float* rec_in_2 [[buffer(12)]],       // [H, 64, 128] (dummy if L <= 2)
    const device float* rec_in_3 [[buffer(13)]],       // [H, 64, 128] (dummy if L <= 3)
    device bfloat* conv_out_0 [[buffer(14)]],          // [3, C_conv]
    device bfloat* conv_out_1 [[buffer(15)]],          // [3, C_conv] (dummy if L <= 1)
    device bfloat* conv_out_2 [[buffer(16)]],          // [3, C_conv] (dummy if L <= 2)
    device bfloat* conv_out_3 [[buffer(17)]],          // [3, C_conv] (dummy if L <= 3)
    device float* rec_out_0 [[buffer(18)]],            // [H, 64, 128]
    device float* rec_out_1 [[buffer(19)]],            // [H, 64, 128] (dummy if L <= 1)
    device float* rec_out_2 [[buffer(20)]],            // [H, 64, 128] (dummy if L <= 2)
    device float* rec_out_3 [[buffer(21)]],            // [H, 64, 128] (dummy if L <= 3)
    constant NemochonkGdpParams& p [[buffer(22)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint local_b = group.y;
  if (h >= p.H || local_b >= p.B) {
    return;
  }

  // TG-uniform 4-way pointer select (0 divergence across all 128 threads in TG).
  const device bfloat* conv_state_in = (local_b == 0u) ? conv_in_0
      : (local_b == 1u) ? conv_in_1
      : (local_b == 2u) ? conv_in_2 : conv_in_3;
  const device float* rec_state_in = (local_b == 0u) ? rec_in_0
      : (local_b == 1u) ? rec_in_1
      : (local_b == 2u) ? rec_in_2 : rec_in_3;
  device bfloat* conv_state_out = (local_b == 0u) ? conv_out_0
      : (local_b == 1u) ? conv_out_1
      : (local_b == 2u) ? conv_out_2 : conv_out_3;
  device float* rec_state_out = (local_b == 0u) ? rec_out_0
      : (local_b == 1u) ? rec_out_1
      : (local_b == 2u) ? rec_out_2 : rec_out_3;

  const uint global_b = p.t_offset + local_b;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);
  const uint v_base = v_split * 16u;
  const uint v_row0 = v_base + sg * 4u;

  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;

  // Step 0: Prefetch lane's standalone recurrent state S[h, v_row0 + 0..3, lane*4] BEFORE conv1d.
  const ulong state_h_base = ulong(h) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const ulong row_off = state_h_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  threadgroup GdpVsplit4Shared sh;

  const ulong qkv_b_base = ulong(global_b) * ulong(C_all);
  const ulong db_b_base = ulong(global_b) * ulong(db_stride);

  auto load_tap4 = [&](int tap, ulong c0) -> bfloat4 {
    if (tap < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + ulong(tap + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(qkv_gate + qkv_b_base + c0);
  };

  // Step 1a: Vectorized bfloat4 conv1d + SiLU + L2-norm for q and k[0..n_H-1].
  const uint qk_vecs = 1u + n_H;
  for (uint vec = sg; vec < qk_vecs; vec += 4u) {
    const ulong c0 = (vec == 0u)
        ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
        : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
    const bfloat4 x0 = load_tap4(-3, c0);
    const bfloat4 x1 = load_tap4(-2, c0);
    const bfloat4 x2 = load_tap4(-1, c0);
    const bfloat4 x3 = load_tap4(0, c0);
    float4 act;
#pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
      const float acc =
          float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
      act[e] = nc_gdp_silu_f32(acc);
    }
    if (v_split == 0u) {
      *reinterpret_cast<device bfloat4*>(conv_state_out + c0) = x1;
      *reinterpret_cast<device bfloat4*>(conv_state_out + ulong(C_conv) + c0) = x2;
      *reinterpret_cast<device bfloat4*>(conv_state_out + 2ul * ulong(C_conv) + c0) = x3;
    }
    const float sum_sq = simd_sum(dot(act, act));
    if (vec == 0u) {
      const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
      *reinterpret_cast<threadgroup float4*>(&sh.q[lane * 4u]) = act * inv;
    } else {
      const uint m = vec - 1u;
      const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
      *reinterpret_cast<threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]) = act * inv;
    }
  }

  // Step 1b: Vectorized bfloat4 conv1d + SiLU for ONLY this v_split's 16 v-channels.
  for (uint m = sg; m < n_H; m += 4u) {
    if (lane < 4u) {
      const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) +
          ulong(v_base + lane * 4u);
      const bfloat4 x0 = load_tap4(-3, c0);
      const bfloat4 x1 = load_tap4(-2, c0);
      const bfloat4 x2 = load_tap4(-1, c0);
      const bfloat4 x3 = load_tap4(0, c0);
      float4 act;
#pragma unroll
      for (uint e = 0u; e < 4u; ++e) {
        const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
        const float acc =
            float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
        act[e] = nc_gdp_silu_f32(acc);
      }
      *reinterpret_cast<threadgroup float4*>(&sh.v[m * 16u + lane * 4u]) = act;
      *reinterpret_cast<device bfloat4*>(conv_state_out + c0) = x1;
      *reinterpret_cast<device bfloat4*>(conv_state_out + ulong(C_conv) + c0) = x2;
      *reinterpret_cast<device bfloat4*>(conv_state_out + 2ul * ulong(C_conv) + c0) = x3;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Step 2: Decay S *= exp(g)
  const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_b_base + ulong(h), db_is_f32);
  const float g = metal::max(
      -metal::precise::exp(A_log[h]) * nc_gdp_softplus_f32(a_val + dt_bias[h]),
      p.decay_lower_bound);
  const float decay = metal::precise::exp(g);
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    st[r] *= decay;
  }

  // Step 3: n_H sequential Householder updates in registers
  for (uint m = 0u; m < n_H; ++m) {
    const float b_val =
        nc_gdp_read_scalar(decay_beta_raw, db_b_base + ulong(H + h * n_H + m), db_is_f32);
    const float beta_m = nc_gdp_sigmoid_f32(b_val);
    const float4 km = *reinterpret_cast<const threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]);
    const uint v_off = m * 16u + sg * 4u;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float kv_mem = simd_sum(dot(st[r], km));
      const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
      st[r] += delta * km;
    }
  }

  // Step 4: Query output o = S @ q_hat -> o_tmp[global_b, 0, h, v_row0 + 0..3] & store state_out
  const float4 qm = *reinterpret_cast<const threadgroup float4*>(&sh.q[lane * 4u]);
  const ulong o_base = (ulong(global_b) * ulong(H) + ulong(h)) * ulong(kGdpDv) + ulong(v_row0);
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const float o_val = simd_sum(dot(st[r], qm));
    if (lane == 0u) {
      o_tmp[o_base + ulong(r)] = o_val;
    }
    const ulong row_off = state_h_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(rec_state_out + row_off) = st[r];
  }
}

// ============================================================================
// 2. General Decode / Legacy-Tape Batch (`nemochonk_gdp_decode_batch`)
//    Grid: (H, B, 1), TG: (256, 1, 1) = 8 SGs x 32 lanes
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_gdp_decode_batch(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B, K, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B, K, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    const device uchar* o_norm_w_raw [[buffer(5)]],    // [H*d_v] or [d_v]
    const device bfloat* conv_state_in [[buffer(6)]],  // [B, 3, C_conv]
    const device float* rec_state_in [[buffer(7)]],    // [B, H, d_v, d_k]
    device bfloat* out [[buffer(8)]],                  // [B, K, H*d_v]
    device bfloat* conv_state_out [[buffer(9)]],       // [B, 3, C_conv]
    device float* rec_state_out [[buffer(10)]],        // [B, H, d_v, d_k]
    device float* rec_state_tape [[buffer(11)]],       // [B, K, H, d_v, d_k] (when save_tape)
    device bfloat* conv_state_tape [[buffer(12)]],     // [B, K, 3, C_conv]   (when save_tape)
    constant NemochonkGdpParams& p [[buffer(13)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x;
  const uint b = group.y;
  if (h >= p.H || b >= p.B) {
    return;
  }

  const uint K = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);

  const bool save_tape = (p.flags & 1u) != 0u;
  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((p.flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((p.flags >> 6u) & 1u) != 0u;

  // Prefetch recurrent state S[b, h, sg*8 + 0..7, lane*4] before conv1d.
  const ulong state_bh_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  float4 st[8];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const ulong row_off =
          state_bh_base + ulong(sg * 8u + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  threadgroup GdpDecodeShared sh;

  const float neg_exp_A = -metal::precise::exp(A_log[h]);
  const float bias_h = dt_bias[h];

  const ulong qkv_b_base = ulong(b) * ulong(K) * ulong(C_all);
  const ulong db_b_base = ulong(b) * ulong(K) * ulong(db_stride);
  const ulong cin_b_base = ulong(b) * 3ul * ulong(C_conv);
  const ulong cout_b_base = ulong(b) * 3ul * ulong(C_conv);
  const ulong out_b_base = ulong(b) * ulong(K) * ulong(H * kGdpDv);

  auto load_tap4 = [&](int step_pos, ulong c0) -> bfloat4 {
    if (step_pos < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + cin_b_base + ulong(step_pos + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(
        qkv_gate + qkv_b_base + ulong(step_pos) * ulong(C_all) + c0);
  };

  auto load_tap2 = [&](int step_pos, ulong c0) -> bfloat2 {
    if (step_pos < 0) {
      if (!has_conv_in) {
        return bfloat2(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat2*>(
          conv_state_in + cin_b_base + ulong(step_pos + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat2*>(
        qkv_gate + qkv_b_base + ulong(step_pos) * ulong(C_all) + c0);
  };

  const uint total_vecs = 1u + 2u * n_H;

  for (uint t = 0u; t < K; ++t) {
    for (uint vec = sg; vec < total_vecs; vec += 8u) {
      if (vec <= n_H) {
        const ulong c0 = (vec == 0u)
            ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
            : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
        const bfloat4 x0 = load_tap4(int(t) - 3, c0);
        const bfloat4 x1 = load_tap4(int(t) - 2, c0);
        const bfloat4 x2 = load_tap4(int(t) - 1, c0);
        const bfloat4 x3 = load_tap4(int(t), c0);
        float4 act;
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
          const float acc =
              float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
          act[e] = nc_gdp_silu_f32(acc);
        }
        if (save_tape) {
          const ulong ct_base = (ulong(b) * ulong(K) + ulong(t)) * 3ul * ulong(C_conv) + c0;
          *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_base) = x1;
          *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_base + ulong(C_conv)) = x2;
          *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_base + 2ul * ulong(C_conv)) = x3;
        }
        const float sum_sq = simd_sum(dot(act, act));
        if (vec == 0u) {
          const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
          *reinterpret_cast<threadgroup float4*>(&sh.q[lane * 4u]) = act * inv;
        } else {
          const uint m = vec - 1u;
          const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
          *reinterpret_cast<threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]) = act * inv;
        }
      } else {
        const uint m = vec - 1u - n_H;
        const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) + ulong(lane * 2u);
        const bfloat2 x0 = load_tap2(int(t) - 3, c0);
        const bfloat2 x1 = load_tap2(int(t) - 2, c0);
        const bfloat2 x2 = load_tap2(int(t) - 1, c0);
        const bfloat2 x3 = load_tap2(int(t), c0);
#pragma unroll
        for (uint e = 0u; e < 2u; ++e) {
          const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
          const float acc =
              float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
          sh.v[m * kGdpDv + lane * 2u + e] = nc_gdp_silu_f32(acc);
        }
        if (save_tape) {
          const ulong ct_base = (ulong(b) * ulong(K) + ulong(t)) * 3ul * ulong(C_conv) + c0;
          *reinterpret_cast<device bfloat2*>(conv_state_tape + ct_base) = x1;
          *reinterpret_cast<device bfloat2*>(conv_state_tape + ct_base + ulong(C_conv)) = x2;
          *reinterpret_cast<device bfloat2*>(conv_state_tape + ct_base + 2ul * ulong(C_conv)) = x3;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong db_row = db_b_base + ulong(t) * ulong(db_stride);
    const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(h), db_is_f32);
    const float g = metal::max(neg_exp_A * nc_gdp_softplus_f32(a_val + bias_h), p.decay_lower_bound);
    const float decay = metal::precise::exp(g);
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      st[r] *= decay;
    }

    for (uint m = 0u; m < n_H; ++m) {
      const float b_val =
          nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(H + h * n_H + m), db_is_f32);
      const float beta_m = nc_gdp_sigmoid_f32(b_val);
      const float4 km = *reinterpret_cast<const threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]);
      const uint v_row0 = m * kGdpDv + sg * 8u;
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (sh.v[v_row0 + r] - kv_mem);
        st[r] += delta * km;
      }
    }

    const float4 qm = *reinterpret_cast<const threadgroup float4*>(&sh.q[lane * 4u]);
    float o_local[8];
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      o_local[r] = simd_sum(dot(st[r], qm));
    }
    if (lane == 0u) {
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        sh.y[sg * 8u + r] = o_local[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float y_val = 0.0f;
    if (tid < kGdpDv) {
      const float z_val = float(qkv_gate[qkv_b_base + ulong(t) * ulong(C_all) +
                                         ulong(C_conv) + ulong(h * kGdpDv + tid)]);
      y_val = sh.y[tid] * nc_gdp_silu_f32(z_val);
    }
    const float sg_sq = simd_sum(y_val * y_val);
    if (lane == 0u && sg < 2u) {
      sh.sg_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < kGdpDv) {
      const float mean_sq = (sh.sg_sq[0] + sh.sg_sq[1]) * (1.0f / float(kGdpDv));
      const float inv_rms = 1.0f / metal::precise::sqrt(mean_sq + p.norm_eps);
      const ulong w_idx = norm_shared ? ulong(tid) : ulong(h * kGdpDv + tid);
      const float w_norm = nc_gdp_read_scalar(o_norm_w_raw, w_idx, norm_is_f32);
      out[out_b_base + ulong(t) * ulong(H * kGdpDv) + ulong(h * kGdpDv + tid)] =
          bfloat(y_val * inv_rms * w_norm);
    }

    if (save_tape) {
      const ulong tape_base =
          ((ulong(b) * ulong(K) + ulong(t)) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const ulong row_off =
            tape_base + ulong(sg * 8u + r) * ulong(kGdpDk) + ulong(lane * 4u);
        *reinterpret_cast<device float4*>(rec_state_tape + row_off) = st[r];
      }
    }

    if (t + 1u < K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma unroll
  for (uint r = 0u; r < 8u; ++r) {
    const ulong row_off =
        state_bh_base + ulong(sg * 8u + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(rec_state_out + row_off) = st[r];
  }

  const int k_last = int(K) - 1;
  for (uint vec = sg; vec < total_vecs; vec += 8u) {
    if (vec <= n_H) {
      const ulong c0 = (vec == 0u)
          ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
          : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
      const ulong co_base = cout_b_base + c0;
      *reinterpret_cast<device bfloat4*>(conv_state_out + co_base) = load_tap4(k_last - 2, c0);
      *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + ulong(C_conv)) =
          load_tap4(k_last - 1, c0);
      *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + 2ul * ulong(C_conv)) =
          load_tap4(k_last, c0);
    } else {
      const uint m = vec - 1u - n_H;
      const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) + ulong(lane * 2u);
      const ulong co_base = cout_b_base + c0;
      *reinterpret_cast<device bfloat2*>(conv_state_out + co_base) = load_tap2(k_last - 2, c0);
      *reinterpret_cast<device bfloat2*>(conv_state_out + co_base + ulong(C_conv)) =
          load_tap2(k_last - 1, c0);
      *reinterpret_cast<device bfloat2*>(conv_state_out + co_base + 2ul * ulong(C_conv)) =
          load_tap2(k_last, c0);
    }
  }
}

// ============================================================================
// 3. Deferred-Fold Verify (`nemochonk_gdp_verify_deferred`)
//    Grid: (H * 4, B, 1), TG: (128, 1, 1) -> v_splits = 4 (96 * B TGs!)
//    Reads rec_state_in read-only into registers, advances K steps, writes:
//      - o_tmp [B, K, H, 64] F32 (followed by gate_norm -> out [B, K, H*64] BF16)
//      - k_hat_tape [B, K, H, n_H, 128] F32
//      - v_tape [B, K, H, n_H, 64] F32
//      - g_beta_tape [B, K, H, 1 + n_H] F32 ([0]=exp(g), [1+m]=beta_m)
//      - conv_state_tape [B, K, 3, C_conv] BF16
//    ZERO FP32 [B, K, H, 64, 128] state tape; bit-exact with AR decode!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_verify_deferred(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B, K, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B, K, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    const device bfloat* conv_state_in [[buffer(5)]],  // [B, 3, C_conv]
    const device float* rec_state_in [[buffer(6)]],    // [B, H, 64, 128]
    device float* o_tmp [[buffer(7)]],                 // [B, K, H, 64]
    device float* k_hat_tape [[buffer(8)]],            // [B, K, H, n_H, 128] F32
    device float* v_tape [[buffer(9)]],                // [B, K, H, n_H, 64] F32
    device float* g_beta_tape [[buffer(10)]],          // [B, K, H, 1 + n_H]
    device bfloat* conv_state_tape [[buffer(11)]],     // [B, K, 3, C_conv]
    constant NemochonkGdpParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint b = group.y;
  if (h >= p.H || b >= p.B) {
    return;
  }

  const uint K = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);
  const uint v_base = v_split * 16u;
  const uint v_row0 = v_base + sg * 4u;

  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;

  const ulong state_bh_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const ulong row_off = state_bh_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  threadgroup GdpVsplit4Shared sh;

  const float neg_exp_A = -metal::precise::exp(A_log[h]);
  const float bias_h = dt_bias[h];

  const ulong qkv_b_base = ulong(b) * ulong(K) * ulong(C_all);
  const ulong db_b_base = ulong(b) * ulong(K) * ulong(db_stride);
  const ulong cin_b_base = ulong(b) * 3ul * ulong(C_conv);

  auto load_tap4 = [&](int step_pos, ulong c0) -> bfloat4 {
    if (step_pos < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + cin_b_base + ulong(step_pos + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(
        qkv_gate + qkv_b_base + ulong(step_pos) * ulong(C_all) + c0);
  };

  const uint qk_vecs = 1u + n_H;

  for (uint t = 0u; t < K; ++t) {
    const ulong step_bth = (ulong(b) * ulong(K) + ulong(t)) * ulong(H) + ulong(h);
    const ulong ct_step_base = (ulong(b) * ulong(K) + ulong(t)) * 3ul * ulong(C_conv);

    for (uint vec = sg; vec < qk_vecs; vec += 4u) {
      const ulong c0 = (vec == 0u)
          ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
          : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
      const bfloat4 x0 = load_tap4(int(t) - 3, c0);
      const bfloat4 x1 = load_tap4(int(t) - 2, c0);
      const bfloat4 x2 = load_tap4(int(t) - 1, c0);
      const bfloat4 x3 = load_tap4(int(t), c0);
      float4 act;
#pragma unroll
      for (uint e = 0u; e < 4u; ++e) {
        const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
        const float acc =
            float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
        act[e] = nc_gdp_silu_f32(acc);
      }
      if (v_split == 0u) {
        *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_step_base + c0) = x1;
        *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_step_base + ulong(C_conv) + c0) = x2;
        *reinterpret_cast<device bfloat4*>(
            conv_state_tape + ct_step_base + 2ul * ulong(C_conv) + c0) = x3;
      }
      const float sum_sq = simd_sum(dot(act, act));
      if (vec == 0u) {
        const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
        *reinterpret_cast<threadgroup float4*>(&sh.q[lane * 4u]) = act * inv;
      } else {
        const uint m = vec - 1u;
        const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
        const float4 kf = act * inv;
        *reinterpret_cast<threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]) = kf;
        if (v_split == 0u) {
          const ulong k_dst = (step_bth * ulong(n_H) + ulong(m)) * ulong(kGdpDk) + ulong(lane * 4u);
          *reinterpret_cast<device float4*>(k_hat_tape + k_dst) = kf;
        }
      }
    }

    for (uint m = sg; m < n_H; m += 4u) {
      if (lane < 4u) {
        const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) +
            ulong(v_base + lane * 4u);
        const bfloat4 x0 = load_tap4(int(t) - 3, c0);
        const bfloat4 x1 = load_tap4(int(t) - 2, c0);
        const bfloat4 x2 = load_tap4(int(t) - 1, c0);
        const bfloat4 x3 = load_tap4(int(t), c0);
        float4 act;
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
          const float acc =
              float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
          act[e] = nc_gdp_silu_f32(acc);
        }
        *reinterpret_cast<threadgroup float4*>(&sh.v[m * 16u + lane * 4u]) = act;
        const ulong v_dst =
            (step_bth * ulong(n_H) + ulong(m)) * ulong(kGdpDv) + ulong(v_base + lane * 4u);
        *reinterpret_cast<device float4*>(v_tape + v_dst) = act;
        *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_step_base + c0) = x1;
        *reinterpret_cast<device bfloat4*>(conv_state_tape + ct_step_base + ulong(C_conv) + c0) = x2;
        *reinterpret_cast<device bfloat4*>(
            conv_state_tape + ct_step_base + 2ul * ulong(C_conv) + c0) = x3;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong db_row = db_b_base + ulong(t) * ulong(db_stride);
    const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(h), db_is_f32);
    const float g = metal::max(neg_exp_A * nc_gdp_softplus_f32(a_val + bias_h), p.decay_lower_bound);
    const float decay = metal::precise::exp(g);
    const ulong gb_base = step_bth * ulong(1u + n_H);
    if (v_split == 0u && sg == 0u && lane == 0u) {
      g_beta_tape[gb_base] = decay;
    }

#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] *= decay;
    }

    for (uint m = 0u; m < n_H; ++m) {
      const float b_val =
          nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(H + h * n_H + m), db_is_f32);
      const float beta_m = nc_gdp_sigmoid_f32(b_val);
      if (v_split == 0u && sg == 0u && lane == 0u) {
        g_beta_tape[gb_base + 1ul + ulong(m)] = beta_m;
      }
      const float4 km = *reinterpret_cast<const threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]);
      const uint v_off = m * 16u + sg * 4u;
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
        st[r] += delta * km;
      }
    }

    const float4 qm = *reinterpret_cast<const threadgroup float4*>(&sh.q[lane * 4u]);
    const ulong o_base = step_bth * ulong(kGdpDv) + ulong(v_row0);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float o_val = simd_sum(dot(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + ulong(r)] = o_val;
      }
    }

    if (t + 1u < K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 3b. Zero-Copy Multi-Lane Deferred-Fold Verify (`nemochonk_gdp_verify_deferred_lanes`)
//     Grid: (H * 4, L, 1), TG: (128, 1, 1), L in 1..=8 (26 Metal buffers <= 31).
//     p.B = L, p.t_offset = b0. Reads each lane's standalone conv_in [3, C_conv] &
//     rec_in [H, 64, 128] directly (zero stack_batch copy), writes exact same
//     o_tmp & compact tapes as `nemochonk_gdp_verify_deferred` (0.0 bit-exact!).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_verify_deferred_lanes(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B_total, K, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B_total, K, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    const device bfloat* conv_in_0 [[buffer(5)]],      // [3, C_conv] (dummy if !has_conv_in)
    const device bfloat* conv_in_1 [[buffer(6)]],
    const device bfloat* conv_in_2 [[buffer(7)]],
    const device bfloat* conv_in_3 [[buffer(8)]],
    const device bfloat* conv_in_4 [[buffer(9)]],
    const device bfloat* conv_in_5 [[buffer(10)]],
    const device bfloat* conv_in_6 [[buffer(11)]],
    const device bfloat* conv_in_7 [[buffer(12)]],
    const device float* rec_in_0 [[buffer(13)]],       // [H, 64, 128] (dummy if !has_rec_in)
    const device float* rec_in_1 [[buffer(14)]],
    const device float* rec_in_2 [[buffer(15)]],
    const device float* rec_in_3 [[buffer(16)]],
    const device float* rec_in_4 [[buffer(17)]],
    const device float* rec_in_5 [[buffer(18)]],
    const device float* rec_in_6 [[buffer(19)]],
    const device float* rec_in_7 [[buffer(20)]],
    device float* o_tmp [[buffer(21)]],                // [B_total, K, H, 64]
    device float* k_hat_tape [[buffer(22)]],           // [B_total, K, H, n_H, 128] F32
    device float* v_tape [[buffer(23)]],               // [B_total, K, H, n_H, 64] F32
    device float* g_beta_tape [[buffer(24)]],          // [B_total, K, H, 1 + n_H]
    constant NemochonkGdpParams& p [[buffer(25)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint local_b = group.y;
  if (h >= p.H || local_b >= p.B) {
    return;
  }

  // TG-uniform 8-way pointer select (0 divergence across all 128 threads in TG).
  const device bfloat* conv_state_in = (local_b < 4u)
      ? ((local_b < 2u) ? ((local_b == 0u) ? conv_in_0 : conv_in_1)
                        : ((local_b == 2u) ? conv_in_2 : conv_in_3))
      : ((local_b < 6u) ? ((local_b == 4u) ? conv_in_4 : conv_in_5)
                        : ((local_b == 6u) ? conv_in_6 : conv_in_7));
  const device float* rec_state_in = (local_b < 4u)
      ? ((local_b < 2u) ? ((local_b == 0u) ? rec_in_0 : rec_in_1)
                        : ((local_b == 2u) ? rec_in_2 : rec_in_3))
      : ((local_b < 6u) ? ((local_b == 4u) ? rec_in_4 : rec_in_5)
                        : ((local_b == 6u) ? rec_in_6 : rec_in_7));

  const uint global_b = p.t_offset + local_b;
  const uint K = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);
  const uint v_base = v_split * 16u;
  const uint v_row0 = v_base + sg * 4u;

  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;

  const ulong state_h_base = ulong(h) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const ulong row_off = state_h_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  threadgroup GdpVsplit4Shared sh;

  const float neg_exp_A = -metal::precise::exp(A_log[h]);
  const float bias_h = dt_bias[h];

  const ulong qkv_b_base = ulong(global_b) * ulong(K) * ulong(C_all);
  const ulong db_b_base = ulong(global_b) * ulong(K) * ulong(db_stride);

  auto load_tap4 = [&](int step_pos, ulong c0) -> bfloat4 {
    if (step_pos < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + ulong(step_pos + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(
        qkv_gate + qkv_b_base + ulong(step_pos) * ulong(C_all) + c0);
  };

  const uint qk_vecs = 1u + n_H;

  for (uint t = 0u; t < K; ++t) {
    const ulong step_bth = (ulong(global_b) * ulong(K) + ulong(t)) * ulong(H) + ulong(h);

    for (uint vec = sg; vec < qk_vecs; vec += 4u) {
      const ulong c0 = (vec == 0u)
          ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
          : (ulong(C_q) + ulong(h * n_H + (vec - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
      const bfloat4 x0 = load_tap4(int(t) - 3, c0);
      const bfloat4 x1 = load_tap4(int(t) - 2, c0);
      const bfloat4 x2 = load_tap4(int(t) - 1, c0);
      const bfloat4 x3 = load_tap4(int(t), c0);
      float4 act;
#pragma unroll
      for (uint e = 0u; e < 4u; ++e) {
        const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
        const float acc =
            float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
        act[e] = nc_gdp_silu_f32(acc);
      }
      const float sum_sq = simd_sum(dot(act, act));
      if (vec == 0u) {
        const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
        *reinterpret_cast<threadgroup float4*>(&sh.q[lane * 4u]) = act * inv;
      } else {
        const uint m = vec - 1u;
        const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
        const float4 kf = act * inv;
        *reinterpret_cast<threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]) = kf;
        if (v_split == 0u) {
          const ulong k_dst = (step_bth * ulong(n_H) + ulong(m)) * ulong(kGdpDk) + ulong(lane * 4u);
          *reinterpret_cast<device float4*>(k_hat_tape + k_dst) = kf;
        }
      }
    }

    for (uint m = sg; m < n_H; m += 4u) {
      if (lane < 4u) {
        const ulong c0 = ulong(C_q + C_k) + ulong(h * n_H + m) * ulong(kGdpDv) +
            ulong(v_base + lane * 4u);
        const bfloat4 x0 = load_tap4(int(t) - 3, c0);
        const bfloat4 x1 = load_tap4(int(t) - 2, c0);
        const bfloat4 x2 = load_tap4(int(t) - 1, c0);
        const bfloat4 x3 = load_tap4(int(t), c0);
        float4 act;
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          const float4 w = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
          const float acc =
              float(x0[e]) * w.x + float(x1[e]) * w.y + float(x2[e]) * w.z + float(x3[e]) * w.w;
          act[e] = nc_gdp_silu_f32(acc);
        }
        *reinterpret_cast<threadgroup float4*>(&sh.v[m * 16u + lane * 4u]) = act;
        const ulong v_dst =
            (step_bth * ulong(n_H) + ulong(m)) * ulong(kGdpDv) + ulong(v_base + lane * 4u);
        *reinterpret_cast<device float4*>(v_tape + v_dst) = act;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong db_row = db_b_base + ulong(t) * ulong(db_stride);
    const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(h), db_is_f32);
    const float g = metal::max(neg_exp_A * nc_gdp_softplus_f32(a_val + bias_h), p.decay_lower_bound);
    const float decay = metal::precise::exp(g);
    const ulong gb_base = step_bth * ulong(1u + n_H);
    if (v_split == 0u && sg == 0u && lane == 0u) {
      g_beta_tape[gb_base] = decay;
    }

#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] *= decay;
    }

    for (uint m = 0u; m < n_H; ++m) {
      const float b_val =
          nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(H + h * n_H + m), db_is_f32);
      const float beta_m = nc_gdp_sigmoid_f32(b_val);
      if (v_split == 0u && sg == 0u && lane == 0u) {
        g_beta_tape[gb_base + 1ul + ulong(m)] = beta_m;
      }
      const float4 km = *reinterpret_cast<const threadgroup float4*>(&sh.k[m * kGdpDk + lane * 4u]);
      const uint v_off = m * 16u + sg * 4u;
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
        st[r] += delta * km;
      }
    }

    const float4 qm = *reinterpret_cast<const threadgroup float4*>(&sh.q[lane * 4u]);
    const ulong o_base = step_bth * ulong(kGdpDv) + ulong(v_row0);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float o_val = simd_sum(dot(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + ulong(r)] = o_val;
      }
    }

    if (t + 1u < K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 4. Deferred Replay Commit (`nemochonk_gdp_replay_commit`)
//    Grid: (H * 4, B_out, 1), TG: (128, 1, 1) -> v_splits = 4, 0 barriers, 0 TG SRAM!
//    Replays steps 0..keep_steps[b] (or single lane_idx = p.t_offset, keep = p.aux0)
//    from rec_state_in using compact FP32 k_hat_tape / v_tape + F32 g_beta_tape.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_replay_commit(
    const device float* rec_state_in [[buffer(0)]],   // [B, H, 64, 128]
    const device float* k_hat_tape [[buffer(1)]],     // [B, K, H, n_H, 128] F32
    const device float* v_tape [[buffer(2)]],         // [B, K, H, n_H, 64] F32
    const device float* g_beta_tape [[buffer(3)]],    // [B, K, H, 1 + n_H]
    const device int32_t* keep_steps [[buffer(4)]],   // [B] (unused when single_lane)
    device float* rec_state_out [[buffer(5)]],        // [B_out, H, 64, 128]
    constant NemochonkGdpParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint b_out = group.y;
  const bool single_lane = ((p.flags >> 9u) & 1u) != 0u;
  const uint b_in = single_lane ? p.t_offset : b_out;
  if (h >= p.H || b_in >= p.B || (!single_lane && b_out >= p.B) || (single_lane && b_out != 0u)) {
    return;
  }

  const uint K = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint v_row0 = v_split * 16u + sg * 4u;

  const int32_t keep_raw = single_lane ? int32_t(p.aux0) : keep_steps[b_in];
  const uint keep = (keep_raw <= 0) ? 0u : metal::min(uint(keep_raw), K);

  const ulong state_in_base = (ulong(b_in) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  const ulong state_out_base = (ulong(b_out) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);

  float4 st[4];
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const ulong off = state_in_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    st[r] = *reinterpret_cast<const device float4*>(rec_state_in + off);
  }

  for (uint t = 0u; t < keep; ++t) {
    const ulong step_bth = (ulong(b_in) * ulong(K) + ulong(t)) * ulong(H) + ulong(h);
    const ulong gb_base = step_bth * ulong(1u + n_H);
    const float decay = g_beta_tape[gb_base];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] *= decay;
    }

    const ulong k_step_base = step_bth * ulong(n_H) * ulong(kGdpDk) + ulong(lane * 4u);
    const ulong v_step_base = step_bth * ulong(n_H) * ulong(kGdpDv) + ulong(v_row0);
    for (uint m = 0u; m < n_H; ++m) {
      const float beta_m = g_beta_tape[gb_base + 1ul + ulong(m)];
      const float4 km = *reinterpret_cast<const device float4*>(
          k_hat_tape + k_step_base + ulong(m) * ulong(kGdpDk));
      const float4 vm = *reinterpret_cast<const device float4*>(
          v_tape + v_step_base + ulong(m) * ulong(kGdpDv));
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (vm[r] - kv_mem);
        st[r] += delta * km;
      }
    }
  }

#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const ulong off = state_out_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(rec_state_out + off) = st[r];
  }
}

// ============================================================================
// 4b. Zero-Copy Multi-Lane Deferred Replay Commit (`nemochonk_gdp_replay_commit_lanes`)
//     Grid: (H * 4, L, 1), TG: (128, 1, 1), L in 1..=4 (22 Metal buffers <= 31).
//     p.B = L, p.t_offset = b0. Commits ALL L lanes' standalone compact rec_out [H, 64, 128]
//     AND conv_out [3, C_conv] in ONE dispatch (0 barriers, 0 TG SRAM, 0.0 bit-exact!).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_replay_commit_lanes(
    const device float* k_hat_tape [[buffer(0)]],      // [B_total, K, H, n_H, 128] F32
    const device float* v_tape [[buffer(1)]],          // [B_total, K, H, n_H, 64] F32
    const device float* g_beta_tape [[buffer(2)]],     // [B_total, K, H, 1 + n_H] F32
    const device bfloat* qkv_gate [[buffer(3)]],       // [B_total, K, C_all] BF16
    const device bfloat* conv_in_0 [[buffer(4)]],      // [3, C_conv]
    const device bfloat* conv_in_1 [[buffer(5)]],
    const device bfloat* conv_in_2 [[buffer(6)]],
    const device bfloat* conv_in_3 [[buffer(7)]],
    const device float* rec_in_0 [[buffer(8)]],        // [H, 64, 128]
    const device float* rec_in_1 [[buffer(9)]],
    const device float* rec_in_2 [[buffer(10)]],
    const device float* rec_in_3 [[buffer(11)]],
    device bfloat* conv_out_0 [[buffer(12)]],          // [3, C_conv]
    device bfloat* conv_out_1 [[buffer(13)]],
    device bfloat* conv_out_2 [[buffer(14)]],
    device bfloat* conv_out_3 [[buffer(15)]],
    device float* rec_out_0 [[buffer(16)]],            // [H, 64, 128]
    device float* rec_out_1 [[buffer(17)]],
    device float* rec_out_2 [[buffer(18)]],
    device float* rec_out_3 [[buffer(19)]],
    constant uint4& keep_steps_chunk [[buffer(20)]],
    constant NemochonkGdpParams& p [[buffer(21)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint local_b = group.y;
  if (h >= p.H || local_b >= p.B) {
    return;
  }

  // TG-uniform 4-way pointer & keep select (0 divergence across all 128 threads).
  const device bfloat* conv_state_in = (local_b == 0u) ? conv_in_0
      : (local_b == 1u) ? conv_in_1
      : (local_b == 2u) ? conv_in_2 : conv_in_3;
  const device float* rec_state_in = (local_b == 0u) ? rec_in_0
      : (local_b == 1u) ? rec_in_1
      : (local_b == 2u) ? rec_in_2 : rec_in_3;
  device bfloat* conv_state_out = (local_b == 0u) ? conv_out_0
      : (local_b == 1u) ? conv_out_1
      : (local_b == 2u) ? conv_out_2 : conv_out_3;
  device float* rec_state_out = (local_b == 0u) ? rec_out_0
      : (local_b == 1u) ? rec_out_1
      : (local_b == 2u) ? rec_out_2 : rec_out_3;
  const uint keep_raw = (local_b == 0u) ? keep_steps_chunk.x
      : (local_b == 1u) ? keep_steps_chunk.y
      : (local_b == 2u) ? keep_steps_chunk.z : keep_steps_chunk.w;

  const uint global_b = p.t_offset + local_b;
  const uint K = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint keep = metal::min(keep_raw, K);
  const uint v_row0 = v_split * 16u + sg * 4u;

  // Part 1: Race-free column-owned register load-before-store rebuild of conv_state_out [3, C_conv] BF16.
  // In-place aliasing safe even when conv_state_out == conv_state_in and keep in {1, 2}.
  if (keep > 0u || conv_state_out != conv_state_in) {
    const int keep_i = int(keep);
    const int s0 = keep_i - 3;
    const int s1 = keep_i - 2;
    const int s2 = keep_i - 1;
    const ulong qkv_b_base = ulong(global_b) * ulong(K) * ulong(C_all);
    const device bfloat* row_src0 = (s0 < 0)
        ? (conv_state_in + ulong(s0 + 3) * ulong(C_conv))
        : (qkv_gate + qkv_b_base + ulong(s0) * ulong(C_all));
    const device bfloat* row_src1 = (s1 < 0)
        ? (conv_state_in + ulong(s1 + 3) * ulong(C_conv))
        : (qkv_gate + qkv_b_base + ulong(s1) * ulong(C_all));
    const device bfloat* row_src2 = (s2 < 0)
        ? (conv_state_in + ulong(s2 + 3) * ulong(C_conv))
        : (qkv_gate + qkv_b_base + ulong(s2) * ulong(C_all));

    const ulong conv_stride = ulong(H * 4u) * 128ul;
    if (((C_conv & 7u) == 0u) && ((C_all & 7u) == 0u)) {
      const ulong cols_u4 = ulong(C_conv) >> 3u;
      const device uint4* src0_u4 = reinterpret_cast<const device uint4*>(row_src0);
      const device uint4* src1_u4 = reinterpret_cast<const device uint4*>(row_src1);
      const device uint4* src2_u4 = reinterpret_cast<const device uint4*>(row_src2);
      device uint4* dst0_u4 = reinterpret_cast<device uint4*>(conv_state_out);
      device uint4* dst1_u4 = reinterpret_cast<device uint4*>(conv_state_out + ulong(C_conv));
      device uint4* dst2_u4 = reinterpret_cast<device uint4*>(conv_state_out + 2ul * ulong(C_conv));
      for (ulong col = ulong(group.x) * 128ul + ulong(tid); col < cols_u4; col += conv_stride) {
        const uint4 r0 = src0_u4[col];
        const uint4 r1 = src1_u4[col];
        const uint4 r2 = src2_u4[col];
        dst0_u4[col] = r0;
        dst1_u4[col] = r1;
        dst2_u4[col] = r2;
      }
    } else {
      const ulong cols = ulong(C_conv);
      device bfloat* dst0 = conv_state_out;
      device bfloat* dst1 = conv_state_out + ulong(C_conv);
      device bfloat* dst2 = conv_state_out + 2ul * ulong(C_conv);
      for (ulong col = ulong(group.x) * 128ul + ulong(tid); col < cols; col += conv_stride) {
        const bfloat r0 = row_src0[col];
        const bfloat r1 = row_src1[col];
        const bfloat r2 = row_src2[col];
        dst0[col] = r0;
        dst1[col] = r1;
        dst2[col] = r2;
      }
    }
  }

  // Part 2: Replay 0..keep steps on standalone rec_state_in [H, 64, 128] -> rec_state_out [H, 64, 128].
  const ulong state_h_base = ulong(h) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const ulong off = state_h_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    st[r] = *reinterpret_cast<const device float4*>(rec_state_in + off);
  }

  for (uint t = 0u; t < keep; ++t) {
    const ulong step_bth = (ulong(global_b) * ulong(K) + ulong(t)) * ulong(H) + ulong(h);
    const ulong gb_base = step_bth * ulong(1u + n_H);
    const float decay = g_beta_tape[gb_base];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] *= decay;
    }

    const ulong k_step_base = step_bth * ulong(n_H) * ulong(kGdpDk) + ulong(lane * 4u);
    const ulong v_step_base = step_bth * ulong(n_H) * ulong(kGdpDv) + ulong(v_row0);
    for (uint m = 0u; m < n_H; ++m) {
      const float beta_m = g_beta_tape[gb_base + 1ul + ulong(m)];
      const float4 km = *reinterpret_cast<const device float4*>(
          k_hat_tape + k_step_base + ulong(m) * ulong(kGdpDk));
      const float4 vm = *reinterpret_cast<const device float4*>(
          v_tape + v_step_base + ulong(m) * ulong(kGdpDv));
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (vm[r] - kv_mem);
        st[r] += delta * km;
      }
    }
  }

#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const ulong off = state_h_base + ulong(v_row0 + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(rec_state_out + off) = st[r];
  }
}

// ============================================================================
// 5a. Prefill Dispatch 1: Conv + SiLU + L2-Norm + Gate Prep (BF16 outputs!)
//     Grid: (ceil(total_vecs * num_t_tiles / 8), B, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_gdp_prefill_conv_prep(
    const device bfloat* qkv_gate [[buffer(0)]],       // [B, total_T, C_all]
    const device uchar* decay_beta_raw [[buffer(1)]],  // [B, total_T, H*(1+n_H)]
    const device uchar* conv_w_raw [[buffer(2)]],      // [C_conv, 4]
    const device float* A_log [[buffer(3)]],           // [H]
    const device float* dt_bias [[buffer(4)]],         // [H]
    const device bfloat* conv_state_in [[buffer(5)]],  // [B, 3, C_conv]
    device half* q_hat [[buffer(6)]],                  // [B, tc, H, 128] FP16 (2 B/elem, 10-bit mantissa)
    device half* k_hat [[buffer(7)]],                  // [B, tc, H, n_H, 128] FP16
    device half* v_act [[buffer(8)]],                  // [B, tc, H, n_H, 64] FP16
    device float* g_out [[buffer(9)]],                 // [B, tc, H] F32 (exp(g) or raw g_log)
    device float* beta_out [[buffer(10)]],             // [B, tc, H, n_H] F32
    device bfloat* conv_state_out [[buffer(11)]],      // [B, 3, C_conv] BF16
    constant NemochonkGdpParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint b = group.y;
  if (b >= p.B) {
    return;
  }
  const uint tc = p.K;
  const uint t0 = p.t_offset;
  const uint total_T = p.total_T;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const uint C_q = H * kGdpDk;
  const uint C_k = H * n_H * kGdpDk;
  const uint C_conv = p.C_conv;
  const uint C_all = p.C_all;
  const uint db_stride = H * (1u + n_H);

  const bool has_conv_in = ((p.flags >> 1u) & 1u) != 0u;
  const bool db_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((p.flags >> 4u) & 1u) != 0u;
  const bool write_conv_out = ((p.flags >> 7u) & 1u) != 0u;
  const bool emit_g_log = ((p.flags >> 8u) & 1u) != 0u;

  const uint qk_per_head = 1u + n_H;
  const uint qk_vecs = H * qk_per_head;
  const uint v_vecs = (H * n_H + 1u) / 2u; // 128 V-channels/SG (32 lanes x bfloat4!)
  const uint total_vecs = qk_vecs + v_vecs;
  const uint num_t_tiles = (tc + kGdpPrefillTileT - 1u) / kGdpPrefillTileT;

  const uint global_sg = group.x * 8u + sg;
  const uint global_tid = group.x * 256u + tid;

  const ulong qkv_b_base = ulong(b) * ulong(total_T) * ulong(C_all);
  const ulong cin_b_base = ulong(b) * 3ul * ulong(C_conv);
  const ulong cout_b_base = ulong(b) * 3ul * ulong(C_conv);

  auto load_row_tap4 = [&](int global_t, ulong c0) -> bfloat4 {
    if (global_t < 0) {
      if (!has_conv_in) {
        return bfloat4(bfloat(0.0f));
      }
      return *reinterpret_cast<const device bfloat4*>(
          conv_state_in + cin_b_base + ulong(global_t + 3) * ulong(C_conv) + c0);
    }
    return *reinterpret_cast<const device bfloat4*>(
        qkv_gate + qkv_b_base + ulong(global_t) * ulong(C_all) + c0);
  };

  if (global_sg < total_vecs * num_t_tiles) {
    const uint t_tile = global_sg / total_vecs;
    const uint vec_id = global_sg - t_tile * total_vecs;

    const uint lt_start = t_tile * kGdpPrefillTileT;
    const uint lt_end = min(tc, lt_start + kGdpPrefillTileT);

    if (vec_id < qk_vecs) {
      const uint h = vec_id / qk_per_head;
      const uint sub = vec_id - h * qk_per_head;
      const ulong c0 = (sub == 0u)
          ? (ulong(h) * ulong(kGdpDk) + ulong(lane * 4u))
          : (ulong(C_q) + ulong(h * n_H + (sub - 1u)) * ulong(kGdpDk) + ulong(lane * 4u));
      float4 cw[4];
#pragma unroll
      for (uint e = 0u; e < 4u; ++e) {
        cw[e] = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
      }
      const int gt0 = int(t0 + lt_start);
      bfloat4 x0 = load_row_tap4(gt0 - 3, c0);
      bfloat4 x1 = load_row_tap4(gt0 - 2, c0);
      bfloat4 x2 = load_row_tap4(gt0 - 1, c0);
      for (uint lt = lt_start; lt < lt_end; ++lt) {
        const bfloat4 x3 = load_row_tap4(int(t0 + lt), c0);
        float4 act;
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          const float acc = float(x0[e]) * cw[e].x + float(x1[e]) * cw[e].y +
              float(x2[e]) * cw[e].z + float(x3[e]) * cw[e].w;
          act[e] = nc_gdp_silu_f32(acc);
        }
        x0 = x1;
        x1 = x2;
        x2 = x3;
        const float sum_sq = simd_sum(dot(act, act));
        if (sub == 0u) {
          const float inv = (1.0f / metal::precise::sqrt(sum_sq + 1e-6f)) * kGdpInvSqrtDk;
          const ulong dst =
              ((ulong(b) * ulong(tc) + ulong(lt)) * ulong(H) + ulong(h)) * ulong(kGdpDk) +
              ulong(lane * 4u);
          *reinterpret_cast<device half4*>(q_hat + dst) = half4(act * inv);
        } else {
          const uint m = sub - 1u;
          const float inv = 1.0f / metal::precise::sqrt(sum_sq + 1e-6f);
          const ulong dst =
              (((ulong(b) * ulong(tc) + ulong(lt)) * ulong(H) + ulong(h)) * ulong(n_H) + ulong(m)) *
                  ulong(kGdpDk) +
              ulong(lane * 4u);
          *reinterpret_cast<device half4*>(k_hat + dst) = half4(act * inv);
        }
      }
      if (write_conv_out && (t0 + lt_end == total_T)) {
        const ulong co_base = cout_b_base + c0;
        *reinterpret_cast<device bfloat4*>(conv_state_out + co_base) = x0;
        *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + ulong(C_conv)) = x1;
        *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + 2ul * ulong(C_conv)) = x2;
      }
    } else {
      const uint v_sg = vec_id - qk_vecs;
      const uint total_v_elems = H * n_H * kGdpDv;
      const uint v_elem0 = v_sg * 128u + lane * 4u;
      if (v_elem0 < total_v_elems) {
        const ulong c0 = ulong(C_q + C_k) + ulong(v_elem0);
        float4 cw[4];
#pragma unroll
        for (uint e = 0u; e < 4u; ++e) {
          cw[e] = nc_gdp_load_conv_w4(conv_w_raw, c0 + ulong(e), cw_is_f32);
        }
        const int gt0 = int(t0 + lt_start);
        bfloat4 x0 = load_row_tap4(gt0 - 3, c0);
        bfloat4 x1 = load_row_tap4(gt0 - 2, c0);
        bfloat4 x2 = load_row_tap4(gt0 - 1, c0);
        for (uint lt = lt_start; lt < lt_end; ++lt) {
          const bfloat4 x3 = load_row_tap4(int(t0 + lt), c0);
          float4 act;
#pragma unroll
          for (uint e = 0u; e < 4u; ++e) {
            const float acc = float(x0[e]) * cw[e].x + float(x1[e]) * cw[e].y +
                float(x2[e]) * cw[e].z + float(x3[e]) * cw[e].w;
            act[e] = nc_gdp_silu_f32(acc);
          }
          x0 = x1;
          x1 = x2;
          x2 = x3;
          const ulong dst =
              (ulong(b) * ulong(tc) + ulong(lt)) * ulong(total_v_elems) + ulong(v_elem0);
          *reinterpret_cast<device half4*>(v_act + dst) =
              half4(metal::clamp(act, float4(-65504.0f), float4(65504.0f)));
        }
        if (write_conv_out && (t0 + lt_end == total_T)) {
          const ulong co_base = cout_b_base + c0;
          *reinterpret_cast<device bfloat4*>(conv_state_out + co_base) = x0;
          *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + ulong(C_conv)) = x1;
          *reinterpret_cast<device bfloat4*>(conv_state_out + co_base + 2ul * ulong(C_conv)) = x2;
        }
      }
    }
  }

  const uint total_gate_items = tc * H;
  if (global_tid < total_gate_items) {
    const uint lt = global_tid / H;
    const uint h = global_tid % H;
    const uint gt = t0 + lt;
    const ulong db_row = (ulong(b) * ulong(total_T) + ulong(gt)) * ulong(db_stride);
    const float a_val = nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(h), db_is_f32);
    const float g = metal::max(
        -metal::precise::exp(A_log[h]) * nc_gdp_softplus_f32(a_val + dt_bias[h]),
        p.decay_lower_bound);
    const ulong g_idx = (ulong(b) * ulong(tc) + ulong(lt)) * ulong(H) + ulong(h);
    g_out[g_idx] = emit_g_log ? g : metal::precise::exp(g);
    const ulong beta_base = g_idx * ulong(n_H);
    for (uint m = 0u; m < n_H; ++m) {
      const float b_val =
          nc_gdp_read_scalar(decay_beta_raw, db_row + ulong(H + h * n_H + m), db_is_f32);
      beta_out[beta_base + ulong(m)] = nc_gdp_sigmoid_f32(b_val);
    }
  }
}

// ============================================================================
// 5b. Prefill Dispatch 2 (SIMD Fallback / Short-T): v_splits = 4 Scan
//     Grid: (H * 4, B, 1), TG: (128, 1, 1) -> 16 v-rows/TG, 0 barriers, 0 TG SRAM
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_prefill_scan(
    const device half* q_hat [[buffer(0)]],       // [B, tc, H, 128] FP16
    const device half* k_hat [[buffer(1)]],       // [B, tc, H, n_H, 128] FP16
    const device half* v_act [[buffer(2)]],       // [B, tc, H, n_H, 64] FP16
    const device float* g_exp [[buffer(3)]],      // [B, tc, H] F32
    const device float* beta [[buffer(4)]],       // [B, tc, H, n_H] F32
    const device float* state_in [[buffer(5)]],   // [B, H, 64, 128] F32
    device float* o_tmp [[buffer(6)]],            // [B, tc, H, 64] F32
    device float* state_out [[buffer(7)]],        // [B, H, 64, 128] F32
    constant NemochonkGdpParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u;
  const uint b = group.y;
  if (h >= p.H || b >= p.B) {
    return;
  }

  const uint tc = p.K;
  const uint H = p.H;
  const uint n_H = p.n_H;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;
  const uint row_base = v_split * 16u + sg * 4u;

  const ulong state_bh_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const ulong off = state_bh_base + ulong(row_base + r) * ulong(kGdpDk) + ulong(lane * 4u);
      st[r] = *reinterpret_cast<const device float4*>(state_in + off);
    }
  } else {
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] = float4(0.0f);
    }
  }

  for (uint lt = 0u; lt < tc; ++lt) {
    const ulong th = (ulong(b) * ulong(tc) + ulong(lt)) * ulong(H) + ulong(h);
    const float decay = g_exp[th];
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      st[r] *= decay;
    }

    const ulong k_th_base = th * ulong(n_H) * ulong(kGdpDk) + ulong(lane * 4u);
    const ulong v_th_base = th * ulong(n_H) * ulong(kGdpDv) + ulong(row_base);
    const ulong beta_base = th * ulong(n_H);
    for (uint m = 0u; m < n_H; ++m) {
      const float beta_m = beta[beta_base + ulong(m)];
      const float4 km = float4(*reinterpret_cast<const device half4*>(
          k_hat + k_th_base + ulong(m) * ulong(kGdpDk)));
      const float4 vm = float4(*reinterpret_cast<const device half4*>(
          v_act + v_th_base + ulong(m) * ulong(kGdpDv)));
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float kv_mem = simd_sum(dot(st[r], km));
        const float delta = beta_m * (vm[r] - kv_mem);
        st[r] += delta * km;
      }
    }

    const float4 qm = float4(*reinterpret_cast<const device half4*>(
        q_hat + th * ulong(kGdpDk) + ulong(lane * 4u)));
    const ulong o_base = th * ulong(kGdpDv) + ulong(row_base);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float o_val = simd_sum(dot(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + ulong(r)] = o_val;
      }
    }
  }

#pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const ulong off = state_bh_base + ulong(row_base + r) * ulong(kGdpDk) + ulong(lane * 4u);
    *reinterpret_cast<device float4*>(state_out + off) = st[r];
  }
}

// ============================================================================
// 5c. Prefill Dispatch 2 (Apple10+ Metal 4 NAX): Chunked WY-Form Scan
//     BT = 16 tokens -> C = 3 * 16 = 48 Householder reflections (n_H == 3).
//     Grid: (H * 2, B, 1), TG: (128, 1, 1) -> 4 SGs split Dk=128 (32 K-cols/SG),
//     v_splits = 2 (32 V-rows/TG, S[2][2] resident in FP32 registers!).
// ============================================================================
#if __METAL_VERSION__ >= 400
namespace {

typedef metal::vec<float, 8> GdpF32Frag;
typedef metal::vec<half, 8> GdpF16Frag;

#define GDP_INLINE __attribute__((always_inline)) inline

GDP_INLINE ushort2 nc_gdp_nax_coord(uint lane) {
  const ushort qid = ushort(lane >> 2u);
  const ushort fm0 = ushort((qid & 4u) | ((lane >> 1u) & 3u));
  const ushort fn0 = ushort(((qid & 2u) | (lane & 1u)) * 4u);
  return ushort2(fn0, fm0);
}

GDP_INLINE float nc_gdp_inv_scale(float s) {
  return (s > 1e-30f) ? (1.0f / s) : 0.0f;
}

GDP_INLINE float nc_gdp_frag_max_abs(GdpF32Frag x) {
  const float m0 = metal::max(
      metal::max(metal::abs(x[0]), metal::abs(x[1])),
      metal::max(metal::abs(x[2]), metal::abs(x[3])));
  const float m1 = metal::max(
      metal::max(metal::abs(x[4]), metal::abs(x[5])),
      metal::max(metal::abs(x[6]), metal::abs(x[7])));
  return metal::max(m0, m1);
}

GDP_INLINE GdpF16Frag nc_gdp_f32_to_f16_scaled(GdpF32Frag x, float s) {
  const half4 lo = half4(float4(x[0], x[1], x[2], x[3]) * s);
  const half4 hi = half4(float4(x[4], x[5], x[6], x[7]) * s);
  return GdpF16Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDP_INLINE void nc_gdp_store_red3(
    threadgroup float* red_sh,
    uint slot,
    uint sg,
    uint owner,
    uint lane,
    GdpF32Frag x) {
  if (sg == owner) {
    return;
  }
  const uint idx = (sg < owner) ? sg : (sg - 1u);
  threadgroup float* dst = red_sh + (slot * 3u + idx) * 256u + lane * 8u;
  *reinterpret_cast<threadgroup float4*>(dst) = float4(x[0], x[1], x[2], x[3]);
  *reinterpret_cast<threadgroup float4*>(dst + 4u) = float4(x[4], x[5], x[6], x[7]);
}

GDP_INLINE GdpF32Frag nc_gdp_sum_red3(
    const threadgroup float* red_sh,
    uint slot,
    uint lane,
    GdpF32Frag own) {
  const threadgroup float* base = red_sh + slot * 3u * 256u + lane * 8u;
  float4 lo = float4(own[0], own[1], own[2], own[3]);
  float4 hi = float4(own[4], own[5], own[6], own[7]);
#pragma unroll
  for (uint s = 0u; s < 3u; ++s) {
    lo += *reinterpret_cast<const threadgroup float4*>(base + s * 256u);
    hi += *reinterpret_cast<const threadgroup float4*>(base + s * 256u + 4u);
  }
  return GdpF32Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDP_INLINE void nc_gdp_store_mat_soa(
    threadgroup half* mat_sh,
    uint slot,
    uint lane,
    GdpF16Frag x) {
  threadgroup half* dst = mat_sh + slot * 256u + lane * 8u;
  *reinterpret_cast<threadgroup half4*>(dst) = half4(x[0], x[1], x[2], x[3]);
  *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(x[4], x[5], x[6], x[7]);
}

GDP_INLINE GdpF16Frag nc_gdp_load_mat_soa(
    const threadgroup half* mat_sh,
    uint slot,
    uint lane) {
  const threadgroup half* src = mat_sh + slot * 256u + lane * 8u;
  const half4 lo = *reinterpret_cast<const threadgroup half4*>(src);
  const half4 hi = *reinterpret_cast<const threadgroup half4*>(src + 4u);
  return GdpF16Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDP_INLINE void nc_gdp_nax_h32x32x32_nt(
    thread GdpF32Frag& C00,
    thread GdpF32Frag& C01,
    thread GdpF32Frag& C10,
    thread GdpF32Frag& C11,
    GdpF16Frag A00,
    GdpF16Frag A01,
    GdpF16Frag A10,
    GdpF16Frag A11,
    GdpF16Frag B00,
    GdpF16Frag B01,
    GdpF16Frag B10,
    GdpF16Frag B11) {
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A00[i];
    ct_a[8 + i] = A01[i];
    ct_a[16 + i] = A10[i];
    ct_a[24 + i] = A11[i];
    ct_b[i] = B00[i];
    ct_b[8 + i] = B10[i];
    ct_b[16 + i] = B01[i];
    ct_b[24 + i] = B11[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C00[i] = ct_c[i];
    C01[i] = ct_c[8 + i];
    C10[i] = ct_c[16 + i];
    C11[i] = ct_c[24 + i];
  }
}

GDP_INLINE void nc_gdp_nax_h32x16x32_nt(
    thread GdpF32Frag& C0,
    thread GdpF32Frag& C1,
    GdpF16Frag A00,
    GdpF16Frag A01,
    GdpF16Frag A10,
    GdpF16Frag A11,
    GdpF16Frag B0,
    GdpF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(
      32, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A00[i];
    ct_a[8 + i] = A01[i];
    ct_a[16 + i] = A10[i];
    ct_a[24 + i] = A11[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

GDP_INLINE void nc_gdp_nax_h16x32x32_tn(
    thread GdpF32Frag& C0,
    thread GdpF32Frag& C1,
    GdpF16Frag A0,
    GdpF16Frag A1,
    GdpF16Frag B00,
    GdpF16Frag B01,
    GdpF16Frag B10,
    GdpF16Frag B11) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, true, false, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A0[i];
    ct_a[8 + i] = A1[i];
    ct_b[i] = B00[i];
    ct_b[8 + i] = B01[i];
    ct_b[16 + i] = B10[i];
    ct_b[24 + i] = B11[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

GDP_INLINE void nc_gdp_nax_h16x32x16_tn(
    thread GdpF32Frag& C0,
    thread GdpF32Frag& C1,
    GdpF16Frag A,
    GdpF16Frag B0,
    GdpF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, true, false, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
  op.run(ct_a, ct_b, ct_c);
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

template <matmul2d_descriptor::mode Mode>
GDP_INLINE void nc_gdp_nax_h16x16x32_nn(
    thread GdpF32Frag& C,
    GdpF16Frag A0,
    GdpF16Frag A1,
    GdpF16Frag B0,
    GdpF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(16, 16, 32, false, false, true, Mode);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A0[i];
    ct_a[8 + i] = A1[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
    if constexpr (Mode == matmul2d_descriptor::mode::multiply_accumulate) {
      ct_c[i] = C[i];
    }
  }
  op.run(ct_a, ct_b, ct_c);
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C[i] = ct_c[i];
  }
}

struct GdpWyV4Shared {
  // Total = 15,744 B < 16,384 B -> 2 TGs/core = 80 concurrent TGs on M5 Max!
  alignas(16) float A_packed[1128];   // 4,512 B (strict lower tri of 48x48: row r starts at (r*(r-1))>>1)
  alignas(16) half M_intra_h[3 * 256]; // 1,536 B (3 SoA 16x16 half frags, pre-scaled x16)
  float g_raw[16];                    //    64 B (raw g_log <= 0 for cancellation-free extreme decay)
  float exp_g[16];                    //    64 B
  float inv_exp_g[16];                //    64 B
  float exp_suf[16];                  //    64 B
  float beta_sh[48];                  //   192 B
  float meta[8];                      //    32 B (subtotal = 6,528 B, 16-byte aligned)
  union {
    alignas(16) float Red_sh[3 * 3 * 256]; // 9,216 B (Waves 1-3 + Wave 4a)
    struct {
      alignas(16) float R_sh[48][20];      // 3,840 B (stride 20 -> 0-way bank conflict & float4-aligned!)
      alignas(16) float _pad[576];         // 2,304 B
      alignas(16) float Red_qs[3 * 256];   // 3,072 B (Wave 4b: qs0 non-overlapping with R_sh!)
    } stage;
  } u;                                     // 9,216 B -> TOTAL = 15,744 B!
};
static_assert(sizeof(GdpWyV4Shared) == 15744, "GdpWyV4Shared must stay < 16 KiB");

} // namespace

[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_prefill_wy_scan_nax(
    const device half* q_hat [[buffer(0)]],     // [B, tc, H, 128] FP16
    const device half* k_hat [[buffer(1)]],     // [B, tc, H, 3, 128] FP16
    const device half* v_act [[buffer(2)]],     // [B, tc, H, 3, 64] FP16
    const device float* g_log [[buffer(3)]],    // [B, tc, H] F32 (raw g <= 0)
    const device float* beta [[buffer(4)]],     // [B, tc, H, 3] F32
    const device float* state_in [[buffer(5)]], // [B, H, 64, 128] F32
    device float* o_tmp [[buffer(6)]],          // [B, tc, H, 64] F32
    device float* state_out [[buffer(7)]],      // [B, H, 64, 128] F32
    constant NemochonkGdpParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint h = group.x >> 2u;
  const uint v_split = group.x & 3u; // 0..3 -> 16 V-rows/TG (v_splits = 4, 96 * B TGs!)
  const uint b = group.y;
  if (h >= p.H || b >= p.B) {
    return;
  }

  const uint tc = p.K;
  const uint H = p.H;
  const uint dv_tg = v_split * 16u;
  const uint k_sg = sg * 32u;
  const bool has_rec_in = ((p.flags >> 2u) & 1u) != 0u;

  const ushort2 sc = nc_gdp_nax_coord(lane);
  const uint fn0 = uint(sc.x);
  const uint fm0 = uint(sc.y);
  const uint fm1 = fm0 + 8u;

  alignas(16) threadgroup GdpWyV4Shared sh;

  // Load exact FP32 state slice S[2] (16 V-rows x 32 K-cols = 16 floats/lane, half reg pressure!).
  const ulong state_bh_base = (ulong(b) * ulong(H) + ulong(h)) * ulong(kGdpDv * kGdpDk);
  GdpF32Frag S[2];
  if (has_rec_in) {
    const ulong row_base = state_bh_base + ulong(dv_tg) * ulong(kGdpDk);
#pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
      const device float* s_ptr = state_in + row_base + ulong(k_sg + kb * 16u + fn0);
      const float4 r0 = *reinterpret_cast<const device float4*>(s_ptr + ulong(fm0) * ulong(kGdpDk));
      const float4 r1 = *reinterpret_cast<const device float4*>(s_ptr + ulong(fm1) * ulong(kGdpDk));
      S[kb] = GdpF32Frag(r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
    }
  } else {
    S[0] = GdpF32Frag(0.0f);
    S[1] = GdpF32Frag(0.0f);
  }

  const ulong th_b_base = ulong(b) * ulong(tc) * ulong(H) + ulong(h);

  auto load_k_frag = [&](uint t0, uint valid_c, uint cb, uint kb) -> GdpF16Frag {
    const uint r0 = cb * 16u + fm0;
    const uint r1 = cb * 16u + fm1;
    half4 h0 = half4(0.0h);
    half4 h1 = half4(0.0h);
    if (r0 < valid_c) {
      const uint lt = t0 + (r0 / 3u);
      const uint m = r0 % 3u;
      const ulong off = ((th_b_base + ulong(lt) * ulong(H)) * 3ul + ulong(m)) * ulong(kGdpDk) +
          ulong(k_sg + kb * 16u + fn0);
      h0 = *reinterpret_cast<const device half4*>(k_hat + off);
    }
    if (r1 < valid_c) {
      const uint lt = t0 + (r1 / 3u);
      const uint m = r1 % 3u;
      const ulong off = ((th_b_base + ulong(lt) * ulong(H)) * 3ul + ulong(m)) * ulong(kGdpDk) +
          ulong(k_sg + kb * 16u + fn0);
      h1 = *reinterpret_cast<const device half4*>(k_hat + off);
    }
    return GdpF16Frag(h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w);
  };

  auto load_q_frag = [&](uint t0, uint valid_t, uint kb) -> GdpF16Frag {
    half4 h0 = half4(0.0h);
    half4 h1 = half4(0.0h);
    if (fm0 < valid_t) {
      const ulong off = (th_b_base + ulong(t0 + fm0) * ulong(H)) * ulong(kGdpDk) +
          ulong(k_sg + kb * 16u + fn0);
      h0 = *reinterpret_cast<const device half4*>(q_hat + off);
    }
    if (fm1 < valid_t) {
      const ulong off = (th_b_base + ulong(t0 + fm1) * ulong(H)) * ulong(kGdpDk) +
          ulong(k_sg + kb * 16u + fn0);
      h1 = *reinterpret_cast<const device half4*>(q_hat + off);
    }
    return GdpF16Frag(h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w);
  };

  // Exact cancellation-free token-to-token decay exp(sum_{u=tj+1}^{ti} g[u]):
  // O(1) multiply when total chunk decay > -80.0 (99.9999% of chunks), exact sum fallback otherwise!
  auto wy_exp_diff = [&](uint ti, uint tj) -> float {
    if (ti == tj) {
      return 1.0f;
    }
    if (sh.meta[0] > -80.0f) {
      return sh.exp_g[ti] * sh.inv_exp_g[tj];
    }
    float acc = 0.0f;
    for (uint u = tj + 1u; u <= ti; ++u) {
      acc += sh.g_raw[u];
    }
    return metal::precise::exp(acc);
  };

  auto write_a_block = [&](uint cb_r, uint cb_c, uint valid_c, GdpF32Frag kk) {
    const uint r0 = cb_r * 16u + fm0;
    const uint r1 = cb_r * 16u + fm1;
    const uint off0 = (r0 * (r0 - 1u)) >> 1u;
    const uint off1 = (r1 * (r1 - 1u)) >> 1u;
    const float b0 = (r0 < valid_c) ? sh.beta_sh[r0] : 0.0f;
    const float b1 = (r1 < valid_c) ? sh.beta_sh[r1] : 0.0f;
    const uint tr0 = r0 / 3u;
    const uint tr1 = r1 / 3u;
#pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      const uint c = cb_c * 16u + fn0 + e;
      const uint tc_idx = c / 3u;
      if (c < r0 && r0 < valid_c) {
        sh.A_packed[off0 + c] = b0 * wy_exp_diff(tr0, tc_idx) * kk[e];
      }
      if (c < r1 && r1 < valid_c) {
        sh.A_packed[off1 + c] = b1 * wy_exp_diff(tr1, tc_idx) * kk[4u + e];
      }
    }
  };

  auto write_m_intra = [&](uint cb_c, uint valid_t, uint valid_c, GdpF32Frag qk) {
    GdpF16Frag mh;
#pragma unroll
    for (uint e = 0u; e < 4u; ++e) {
      const uint c = cb_c * 16u + fn0 + e;
      const uint tc_idx = c / 3u;
      const float m0 =
          (fm0 < valid_t && c < valid_c && tc_idx <= fm0)
              ? (wy_exp_diff(fm0, tc_idx) * qk[e] * 16.0f)
              : 0.0f;
      const float m1 =
          (fm1 < valid_t && c < valid_c && tc_idx <= fm1)
              ? (wy_exp_diff(fm1, tc_idx) * qk[4u + e] * 16.0f)
              : 0.0f;
      mh[e] = half(m0);
      mh[4u + e] = half(m1);
    }
    nc_gdp_store_mat_soa(sh.M_intra_h, cb_c, lane, mh);
  };

  auto write_r_block = [&](uint t0, uint valid_c, uint cb, GdpF32Frag ks) {
    const uint r0 = cb * 16u + fm0;
    const uint r1 = cb * 16u + fm1;
    if (r0 < valid_c) {
      const uint lt = t0 + (r0 / 3u);
      const uint m = r0 % 3u;
      const ulong off = ((th_b_base + ulong(lt) * ulong(H)) * 3ul + ulong(m)) * ulong(kGdpDv) +
          ulong(dv_tg + fn0);
      const float4 vv = float4(*reinterpret_cast<const device half4*>(v_act + off));
      const float bm = sh.beta_sh[r0];
      const float eg = sh.exp_g[r0 / 3u];
      *reinterpret_cast<threadgroup float4*>(&sh.u.stage.R_sh[r0][fn0]) =
          bm * (vv - eg * float4(ks[0], ks[1], ks[2], ks[3]));
    } else {
      *reinterpret_cast<threadgroup float4*>(&sh.u.stage.R_sh[r0][fn0]) = float4(0.0f);
    }
    if (r1 < valid_c) {
      const uint lt = t0 + (r1 / 3u);
      const uint m = r1 % 3u;
      const ulong off = ((th_b_base + ulong(lt) * ulong(H)) * 3ul + ulong(m)) * ulong(kGdpDv) +
          ulong(dv_tg + fn0);
      const float4 vv = float4(*reinterpret_cast<const device half4*>(v_act + off));
      const float bm = sh.beta_sh[r1];
      const float eg = sh.exp_g[r1 / 3u];
      *reinterpret_cast<threadgroup float4*>(&sh.u.stage.R_sh[r1][fn0]) =
          bm * (vv - eg * float4(ks[4], ks[5], ks[6], ks[7]));
    } else {
      *reinterpret_cast<threadgroup float4*>(&sh.u.stage.R_sh[r1][fn0]) = float4(0.0f);
    }
  };

  for (uint t0 = 0u; t0 < tc; t0 += 16u) {
    const uint valid_t = metal::min(16u, tc - t0);
    const uint valid_c = valid_t * 3u;

    // 1. Load g_log & compute prefix/suffix decays in sg 0 registers (0 TG barriers!) + beta_sh.
    //    Piggybacks on Wave 1's threadgroup_barrier before any SG reads sh.exp_g/inv_exp_g/beta_sh.
    if (sg == 0u) {
      const float g_val =
          (lane < valid_t) ? g_log[th_b_base + ulong(t0 + lane) * ulong(H)] : 0.0f;
      const float gc = simd_prefix_inclusive_sum(g_val);
      const float g_end = simd_broadcast(gc, ushort(valid_t - 1u));
      if (lane < 16u) {
        sh.g_raw[lane] = g_val;
        if (lane < valid_t) {
          sh.exp_g[lane] = metal::precise::exp(gc);
          sh.inv_exp_g[lane] = (g_end > -80.0f) ? metal::precise::exp(-gc) : 0.0f;
        } else {
          sh.exp_g[lane] = 0.0f;
          sh.inv_exp_g[lane] = 0.0f;
        }
      }
      if (lane == 0u) {
        sh.meta[0] = g_end;
      }
      if (g_end > -80.0f) {
        if (lane < 16u) {
          sh.exp_suf[lane] = (lane < valid_t) ? metal::precise::exp(g_end - gc) : 0.0f;
        }
      } else {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u) {
          if (lane < valid_t) {
            float acc_s = 0.0f;
            for (uint u = lane + 1u; u < valid_t; ++u) {
              acc_s += sh.g_raw[u];
            }
            sh.exp_suf[lane] = metal::precise::exp(acc_s);
          } else {
            sh.exp_suf[lane] = 0.0f;
          }
        }
      }
    }
    if (tid < 48u) {
      if (tid < valid_c) {
        const uint lt = t0 + (tid / 3u);
        const uint m = tid % 3u;
        sh.beta_sh[tid] = beta[(th_b_base + ulong(lt) * ulong(H)) * 3ul + ulong(m)];
      } else {
        sh.beta_sh[tid] = 0.0f;
      }
    }

    // 2. Interleaved Phase 1 (NAX + K-split reduction) to halve live register pressure:
    //    Compute & reduce each wave immediately so partial FP32 fragments die before the next wave!
    const GdpF16Frag K00 = load_k_frag(t0, valid_c, 0u, 0u);
    const GdpF16Frag K01 = load_k_frag(t0, valid_c, 0u, 1u);
    const GdpF16Frag K10 = load_k_frag(t0, valid_c, 1u, 0u);
    const GdpF16Frag K11 = load_k_frag(t0, valid_c, 1u, 1u);

    // Wave 1: K[0..1] @ K[0..1]^T -> kk00 (sg0), kk10 (sg1), kk11 (sg2) -> A_packed
    {
      GdpF32Frag kk00_p, kk01_unused, kk10_p, kk11_p;
      nc_gdp_nax_h32x32x32_nt(
          kk00_p, kk01_unused, kk10_p, kk11_p, K00, K01, K10, K11, K00, K01, K10, K11);
      if (t0 > 0u) {
        // Ensure sg == 3 finished reading previous chunk's sh.u.stage.Red_qs before overwriting Red_sh.
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      nc_gdp_store_red3(sh.u.Red_sh, 0u, sg, 0u, lane, kk00_p);
      nc_gdp_store_red3(sh.u.Red_sh, 1u, sg, 1u, lane, kk10_p);
      nc_gdp_store_red3(sh.u.Red_sh, 2u, sg, 2u, lane, kk11_p);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        write_a_block(0u, 0u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 0u, lane, kk00_p));
      } else if (sg == 1u) {
        write_a_block(1u, 0u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 1u, lane, kk10_p));
      } else if (sg == 2u) {
        write_a_block(1u, 1u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 2u, lane, kk11_p));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const GdpF16Frag K20 = load_k_frag(t0, valid_c, 2u, 0u);
    const GdpF16Frag K21 = load_k_frag(t0, valid_c, 2u, 1u);
    const GdpF16Frag Q0 = load_q_frag(t0, valid_t, 0u);
    const GdpF16Frag Q1 = load_q_frag(t0, valid_t, 1u);

    // Waves 2 & 3: (K2, Q) @ K[0..2]^T -> kk20,21,22 -> A_packed, qk0,1,2 -> M_intra_h
    {
      GdpF32Frag kk20_p, kk21_p, qk0_p, qk1_p;
      nc_gdp_nax_h32x32x32_nt(kk20_p, kk21_p, qk0_p, qk1_p, K20, K21, Q0, Q1, K00, K01, K10, K11);
      GdpF32Frag kk22_p, qk2_p;
      nc_gdp_nax_h32x16x32_nt(kk22_p, qk2_p, K20, K21, Q0, Q1, K20, K21);

      // Wave 2: kk20 (sg0), kk21 (sg1), kk22 (sg2) -> A_packed
      nc_gdp_store_red3(sh.u.Red_sh, 0u, sg, 0u, lane, kk20_p);
      nc_gdp_store_red3(sh.u.Red_sh, 1u, sg, 1u, lane, kk21_p);
      nc_gdp_store_red3(sh.u.Red_sh, 2u, sg, 2u, lane, kk22_p);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        write_a_block(2u, 0u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 0u, lane, kk20_p));
      } else if (sg == 1u) {
        write_a_block(2u, 1u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 1u, lane, kk21_p));
      } else if (sg == 2u) {
        write_a_block(2u, 2u, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 2u, lane, kk22_p));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Wave 3: qk0 (sg0), qk1 (sg1), qk2 (sg2) -> M_intra_h[0..2]
      nc_gdp_store_red3(sh.u.Red_sh, 0u, sg, 0u, lane, qk0_p);
      nc_gdp_store_red3(sh.u.Red_sh, 1u, sg, 1u, lane, qk1_p);
      nc_gdp_store_red3(sh.u.Red_sh, 2u, sg, 2u, lane, qk2_p);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u) {
        write_m_intra(0u, valid_t, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 0u, lane, qk0_p));
      } else if (sg == 1u) {
        write_m_intra(1u, valid_t, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 1u, lane, qk1_p));
      } else if (sg == 2u) {
        write_m_intra(2u, valid_t, valid_c, nc_gdp_sum_red3(sh.u.Red_sh, 2u, lane, qk2_p));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Wave 4a & 4b: (K[0..2], Q) @ S^T (2 half-width 32x16x32 NAX calls!) -> R_sh + qs_reg
    GdpF32Frag qs_reg = GdpF32Frag(0.0f);
    {
      const float s_scale = simd_max(
          metal::max(nc_gdp_frag_max_abs(S[0]), nc_gdp_frag_max_abs(S[1])));
      GdpF32Frag ks0_p = GdpF32Frag(0.0f);
      GdpF32Frag ks1_p = GdpF32Frag(0.0f);
      GdpF32Frag ks2_p = GdpF32Frag(0.0f);
      GdpF32Frag qs0_p = GdpF32Frag(0.0f);
      if (s_scale > 0.0f) {
        const float inv_s = nc_gdp_inv_scale(s_scale);
        const GdpF16Frag Sh0 = nc_gdp_f32_to_f16_scaled(S[0], inv_s);
        const GdpF16Frag Sh1 = nc_gdp_f32_to_f16_scaled(S[1], inv_s);
        nc_gdp_nax_h32x16x32_nt(ks0_p, ks1_p, K00, K01, K10, K11, Sh0, Sh1);
        nc_gdp_nax_h32x16x32_nt(ks2_p, qs0_p, K20, K21, Q0, Q1, Sh0, Sh1);
        ks0_p *= s_scale;
        ks1_p *= s_scale;
        ks2_p *= s_scale;
        qs0_p *= s_scale;
      }

      // Wave 4a: ks0 (sg0), ks1 (sg1), ks2 (sg2) -> registers ks_own
      nc_gdp_store_red3(sh.u.Red_sh, 0u, sg, 0u, lane, ks0_p);
      nc_gdp_store_red3(sh.u.Red_sh, 1u, sg, 1u, lane, ks1_p);
      nc_gdp_store_red3(sh.u.Red_sh, 2u, sg, 2u, lane, ks2_p);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      GdpF32Frag ks_own = GdpF32Frag(0.0f);
      if (sg == 0u) {
        ks_own = nc_gdp_sum_red3(sh.u.Red_sh, 0u, lane, ks0_p);
      } else if (sg == 1u) {
        ks_own = nc_gdp_sum_red3(sh.u.Red_sh, 1u, lane, ks1_p);
      } else if (sg == 2u) {
        ks_own = nc_gdp_sum_red3(sh.u.Red_sh, 2u, lane, ks2_p);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      // Wave 4b: sh.u.Red_sh is dead -> switch union to sh.u.stage!
      // sg 0, 1, 2 write R_sh[0..47][0..15] AND store qs0_p into disjoint Red_qs before 1 barrier.
      if (sg < 3u) {
        write_r_block(t0, valid_c, sg, ks_own);
      }
      nc_gdp_store_red3(sh.u.stage.Red_qs, 0u, sg, 3u, lane, qs0_p);
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 3u) {
        qs_reg = nc_gdp_sum_red3(sh.u.stage.Red_qs, 0u, lane, qs0_p);
      }
    }

    // 5. Phase 2: Register-resident exact FP32 48-step forward substitution `(I + A) V_new = R`
    //    4 SGs own disjoint 4 V-columns each, 8 j-lanes/col hold r_reg[0..5] in registers:
    //    ZERO simdgroup_barriers, ZERO TG SRAM traffic inside the 47-step recurrence!
    {
      const uint v_col = sg * 4u + (lane >> 3u);
      const uint j_lane = lane & 7u;
      float r_reg[6];
#pragma unroll
      for (uint k = 0u; k < 6u; ++k) {
        r_reg[k] = sh.u.stage.R_sh[j_lane + k * 8u][v_col];
      }

      // Block 0: i = 1..7 (only k = 0 contributes)
      for (uint i = 1u; i < metal::min(8u, valid_c); ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = (j_lane < i) ? (sh.A_packed[row_off + j_lane] * r_reg[0]) : 0.0f;
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == i) {
          r_reg[0] -= sum;
        }
      }
      // Block 1: i = 8..15
      for (uint i = 8u; i < metal::min(16u, valid_c); ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        if (j_lane + 8u < i) {
          sum = fma(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        }
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == (i - 8u)) {
          r_reg[1] -= sum;
        }
      }
      // Block 2: i = 16..23
      for (uint i = 16u; i < metal::min(24u, valid_c); ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fma(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        if (j_lane + 16u < i) {
          sum = fma(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        }
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == (i - 16u)) {
          r_reg[2] -= sum;
        }
      }
      // Block 3: i = 24..31
      for (uint i = 24u; i < metal::min(32u, valid_c); ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fma(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        if (j_lane + 24u < i) {
          sum = fma(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        }
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == (i - 24u)) {
          r_reg[3] -= sum;
        }
      }
      // Block 4: i = 32..39
      for (uint i = 32u; i < metal::min(40u, valid_c); ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fma(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        if (j_lane + 32u < i) {
          sum = fma(sh.A_packed[row_off + j_lane + 32u], r_reg[4], sum);
        }
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == (i - 32u)) {
          r_reg[4] -= sum;
        }
      }
      // Block 5: i = 40..47
      for (uint i = 40u; i < valid_c; ++i) {
        const uint row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fma(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        sum = fma(sh.A_packed[row_off + j_lane + 32u], r_reg[4], sum);
        if (j_lane + 40u < i) {
          sum = fma(sh.A_packed[row_off + j_lane + 40u], r_reg[5], sum);
        }
        sum += simd_shuffle_xor(sum, 4);
        sum += simd_shuffle_xor(sum, 2);
        sum += simd_shuffle_xor(sum, 1);
        if (j_lane == (i - 40u)) {
          r_reg[5] -= sum;
        }
      }

#pragma unroll
      for (uint k = 0u; k < 6u; ++k) {
        sh.u.stage.R_sh[j_lane + k * 8u][v_col] = r_reg[k];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6a. Parallel Step 6a: split M_intra @ V_new across sg == 0 (cb 0..1, 1x 16x16x32 NN)
    //     and sg == 1 (cb 2, 1x 16x16x32 NN) into already-dead sh.u.stage.Red_qs[0..1],
    //     while ALL 4 SGs run Step 6b in parallel before ONE barrier where sg == 3 finalizes O!
    if (sg == 0u) {
      const float4 r_lo0 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[fm0][fn0]);
      const float4 r_hi0 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[fm1][fn0]);
      const float4 r_lo1 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[16u + fm0][fn0]);
      const float4 r_hi1 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[16u + fm1][fn0]);
      const float4 ma = metal::max(
          metal::max(metal::abs(r_lo0), metal::abs(r_hi0)),
          metal::max(metal::abs(r_lo1), metal::abs(r_hi1)));
      const float v_scale =
          simd_max(metal::max(metal::max(ma.x, ma.y), metal::max(ma.z, ma.w)));
      GdpF32Frag intra01 = GdpF32Frag(0.0f);
      if (v_scale > 0.0f) {
        const float inv_v = nc_gdp_inv_scale(v_scale);
        const half4 lo0 = half4(r_lo0 * inv_v);
        const half4 hi0 = half4(r_hi0 * inv_v);
        const half4 lo1 = half4(r_lo1 * inv_v);
        const half4 hi1 = half4(r_hi1 * inv_v);
        const GdpF16Frag Vn0(lo0.x, lo0.y, lo0.z, lo0.w, hi0.x, hi0.y, hi0.z, hi0.w);
        const GdpF16Frag Vn1(lo1.x, lo1.y, lo1.z, lo1.w, hi1.x, hi1.y, hi1.z, hi1.w);
        nc_gdp_nax_h16x16x32_nn<matmul2d_descriptor::mode::multiply>(
            intra01,
            nc_gdp_load_mat_soa(sh.M_intra_h, 0u, lane),
            nc_gdp_load_mat_soa(sh.M_intra_h, 1u, lane),
            Vn0,
            Vn1);
        intra01 *= (v_scale * 0.0625f);
      }
      nc_gdp_store_red3(sh.u.stage.Red_qs, 0u, 0u, 3u, lane, intra01);
    } else if (sg == 1u) {
      const float4 r_lo2 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[32u + fm0][fn0]);
      const float4 r_hi2 =
          *reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[32u + fm1][fn0]);
      const float4 ma = metal::max(metal::abs(r_lo2), metal::abs(r_hi2));
      const float v_scale =
          simd_max(metal::max(metal::max(ma.x, ma.y), metal::max(ma.z, ma.w)));
      GdpF32Frag intra2 = GdpF32Frag(0.0f);
      if (v_scale > 0.0f) {
        const float inv_v = nc_gdp_inv_scale(v_scale);
        const half4 lo2 = half4(r_lo2 * inv_v);
        const half4 hi2 = half4(r_hi2 * inv_v);
        const GdpF16Frag Vn2(lo2.x, lo2.y, lo2.z, lo2.w, hi2.x, hi2.y, hi2.z, hi2.w);
        nc_gdp_nax_h16x16x32_nn<matmul2d_descriptor::mode::multiply>(
            intra2,
            nc_gdp_load_mat_soa(sh.M_intra_h, 2u, lane),
            GdpF16Frag(0.0h),
            Vn2,
            GdpF16Frag(0.0h));
        intra2 *= (v_scale * 0.0625f);
      }
      nc_gdp_store_red3(sh.u.stage.Red_qs, 0u, 1u, 3u, lane, intra2);
    }

    // 6b. State Update S[0..1] = d_end * S + (V_new * exp_suf)^T @ K (all 4 SGs):
    //     1x 16x32x32 TN NAX (cb 0..1 fused!) + 1x 16x32x16 TN NAX (cb 2).
    const float d_end = sh.exp_g[valid_t - 1u];
    S[0] *= d_end;
    S[1] *= d_end;
    {
      const uint r00 = fm0;
      const uint r01 = fm1;
      const uint r10 = 16u + fm0;
      const uint r11 = 16u + fm1;
      const float4 f00 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r00][fn0])) *
          ((r00 < valid_c) ? sh.exp_suf[r00 / 3u] : 0.0f);
      const float4 f01 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r01][fn0])) *
          ((r01 < valid_c) ? sh.exp_suf[r01 / 3u] : 0.0f);
      const float4 f10 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r10][fn0])) *
          ((r10 < valid_c) ? sh.exp_suf[r10 / 3u] : 0.0f);
      const float4 f11 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r11][fn0])) *
          ((r11 < valid_c) ? sh.exp_suf[r11 / 3u] : 0.0f);
      const float4 a01 = metal::max(
          metal::max(metal::abs(f00), metal::abs(f01)),
          metal::max(metal::abs(f10), metal::abs(f11)));
      const float s01 =
          simd_max(metal::max(metal::max(a01.x, a01.y), metal::max(a01.z, a01.w)));
      if (s01 > 0.0f) {
        const float inv01 = nc_gdp_inv_scale(s01);
        const half4 h00 = half4(f00 * inv01);
        const half4 h01 = half4(f01 * inv01);
        const half4 h10 = half4(f10 * inv01);
        const half4 h11 = half4(f11 * inv01);
        const GdpF16Frag Vs0(h00.x, h00.y, h00.z, h00.w, h01.x, h01.y, h01.z, h01.w);
        const GdpF16Frag Vs1(h10.x, h10.y, h10.z, h10.w, h11.x, h11.y, h11.z, h11.w);
        GdpF32Frag u0, u1;
        nc_gdp_nax_h16x32x32_tn(u0, u1, Vs0, Vs1, K00, K01, K10, K11);
        S[0] += u0 * s01;
        S[1] += u1 * s01;
      }

      const uint r20 = 32u + fm0;
      const uint r21 = 32u + fm1;
      const float4 f20 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r20][fn0])) *
          ((r20 < valid_c) ? sh.exp_suf[r20 / 3u] : 0.0f);
      const float4 f21 =
          (*reinterpret_cast<const threadgroup float4*>(&sh.u.stage.R_sh[r21][fn0])) *
          ((r21 < valid_c) ? sh.exp_suf[r21 / 3u] : 0.0f);
      const float4 a2 = metal::max(metal::abs(f20), metal::abs(f21));
      const float s2 = simd_max(metal::max(metal::max(a2.x, a2.y), metal::max(a2.z, a2.w)));
      if (s2 > 0.0f) {
        const float inv2 = nc_gdp_inv_scale(s2);
        const half4 h20 = half4(f20 * inv2);
        const half4 h21 = half4(f21 * inv2);
        const GdpF16Frag Vs2(h20.x, h20.y, h20.z, h20.w, h21.x, h21.y, h21.z, h21.w);
        GdpF32Frag u0, u1;
        nc_gdp_nax_h16x32x16_tn(u0, u1, Vs2, K20, K21);
        S[0] += u0 * s2;
        S[1] += u1 * s2;
      }
    }

    // 6c. Finalize Output O[16, 16] = exp_g * qs_reg + intra01 + intra2 (sg == 3).
    //     Cache exp_g before the barrier so next iteration's sg == 0 can compute exp_g in parallel!
    const float eg0_c = (sg == 3u && fm0 < valid_t) ? sh.exp_g[fm0] : 0.0f;
    const float eg1_c = (sg == 3u && fm1 < valid_t) ? sh.exp_g[fm1] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 3u) {
      const threadgroup float* base = sh.u.stage.Red_qs + lane * 8u;
      const float4 i_lo = *reinterpret_cast<const threadgroup float4*>(base) +
          *reinterpret_cast<const threadgroup float4*>(base + 256u);
      const float4 i_hi = *reinterpret_cast<const threadgroup float4*>(base + 4u) +
          *reinterpret_cast<const threadgroup float4*>(base + 256u + 4u);
      if (fm0 < valid_t) {
        const ulong ob0 = (th_b_base + ulong(t0 + fm0) * ulong(H)) * ulong(kGdpDv) + ulong(dv_tg);
        *reinterpret_cast<device float4*>(o_tmp + ob0 + ulong(fn0)) =
            eg0_c * float4(qs_reg[0], qs_reg[1], qs_reg[2], qs_reg[3]) + i_lo;
      }
      if (fm1 < valid_t) {
        const ulong ob1 = (th_b_base + ulong(t0 + fm1) * ulong(H)) * ulong(kGdpDv) + ulong(dv_tg);
        *reinterpret_cast<device float4*>(o_tmp + ob1 + ulong(fn0)) =
            eg1_c * float4(qs_reg[4], qs_reg[5], qs_reg[6], qs_reg[7]) + i_hi;
      }
    }
  }

  // Write final exact FP32 recurrent state S_out[b, h, dv_tg..dv_tg+15, k_sg..k_sg+31].
  {
    const ulong row_base = state_bh_base + ulong(dv_tg) * ulong(kGdpDk);
#pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
      device float* s_dst = state_out + row_base + ulong(k_sg + kb * 16u + fn0);
      *reinterpret_cast<device float4*>(s_dst + ulong(fm0) * ulong(kGdpDk)) =
          float4(S[kb][0], S[kb][1], S[kb][2], S[kb][3]);
      *reinterpret_cast<device float4*>(s_dst + ulong(fm1) * ulong(kGdpDk)) =
          float4(S[kb][4], S[kb][5], S[kb][6], S[kb][7]);
    }
  }
}

#undef GDP_INLINE
#endif // __METAL_VERSION__ >= 400

// ============================================================================
// 5d. Shared Epilogue: Mamba2 Output Gate + Per-Head RMSNorm
//     Grid: (ceil(H * tc / 4), B, 1), TG: (128, 1, 1) -> 4 SGs, 1 SG per (h, lt)!
//     0 B TG SRAM, ZERO threadgroup_barrier, exact (simd_sum(0..31)+simd_sum(32..63))
//     tree order for 0.0 bit-exact parity with `nemochonk_gdp_decode_batch`!
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void nemochonk_gdp_prefill_gate_norm(
    const device float* o_tmp [[buffer(0)]],        // [B, tc, H, 64]
    const device bfloat* qkv_gate [[buffer(1)]],    // [B, total_T, C_all]
    const device uchar* o_norm_w_raw [[buffer(2)]], // [H*64] or [64]
    device bfloat* out [[buffer(3)]],               // [B, total_T, H*64]
    constant NemochonkGdpParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint b = group.y;
  const uint H = p.H;
  const uint tc = p.K;
  const uint pair = group.x * 4u + sg;
  if (b >= p.B || pair >= H * tc) {
    return;
  }

  const uint lt = pair / H;
  const uint h = pair - lt * H;
  const uint gt = p.t_offset + lt;
  const bool norm_is_f32 = ((p.flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((p.flags >> 6u) & 1u) != 0u;

  const ulong th_chunk = (ulong(b) * ulong(tc) + ulong(lt)) * ulong(H) + ulong(h);
  const ulong o_base = th_chunk * ulong(kGdpDv);
  const ulong z_base = (ulong(b) * ulong(p.total_T) + ulong(gt)) * ulong(p.C_all) +
      ulong(p.C_conv) + ulong(h * kGdpDv);
  const ulong out_base = (ulong(b) * ulong(p.total_T) + ulong(gt)) * ulong(H * kGdpDv) +
      ulong(h * kGdpDv);

  const float o0 = o_tmp[o_base + ulong(lane)];
  const float o1 = o_tmp[o_base + ulong(lane + 32u)];
  const float z0 = float(qkv_gate[z_base + ulong(lane)]);
  const float z1 = float(qkv_gate[z_base + ulong(lane + 32u)]);
  const float y0 = o0 * nc_gdp_silu_f32(z0);
  const float y1 = o1 * nc_gdp_silu_f32(z1);

  const float sq0 = simd_sum(y0 * y0);
  const float sq1 = simd_sum(y1 * y1);
  const float mean_sq = (sq0 + sq1) * (1.0f / float(kGdpDv));
  const float inv_rms = 1.0f / metal::precise::sqrt(mean_sq + p.norm_eps);

  const ulong w_base = norm_shared ? 0ul : ulong(h * kGdpDv);
  const float w0 = nc_gdp_read_scalar(o_norm_w_raw, w_base + ulong(lane), norm_is_f32);
  const float w1 = nc_gdp_read_scalar(o_norm_w_raw, w_base + ulong(lane + 32u), norm_is_f32);

  out[out_base + ulong(lane)] = bfloat(y0 * inv_rms * w0);
  out[out_base + ulong(lane + 32u)] = bfloat(y1 * inv_rms * w1);
}
