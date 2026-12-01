#pragma once
#include <metal_stdlib>

// Shared safe AOT MoE Metal scaffolding for Splash MoE, Inkling-2 MoE, and Qwen4 MoE.
//
// NOTE: Do NOT place `#pragma clang fp contract(off)` at file scope in this
// header, because `splash_moe/moe.metal` and `qwen4/qwen4_moe.metal` compile
// without global FP contraction disabled while Inkling-2 kernels require it.
// Any helper needing strict no-FMA semantics scopes `#pragma clang fp contract(off)`
// inside its body. Helpers that perform only loads, bitcasts, integer shifts, or
// pure additions (no multiplies) are invariant to FP contraction.

// Round a live tile row count up to the smallest supported NAX/MPP matmul
// tile height (8, 16, or `tile_rows`).
inline uint moe_matmul_rows(uint rows, uint tile_rows) {
  return metal::min(tile_rows, rows <= 8u ? 8u : rows <= 16u ? 16u : tile_rows);
}

// Exclusive prefix sum across a 256-thread (8-simdgroup) threadgroup.
inline uint moe_exclusive_prefix_sum_256(
    uint value,
    threadgroup uint (&totals)[8],
    uint lane,
    uint sg) {
  uint start = metal::simd_prefix_exclusive_sum(value);
  if (lane == 31u) {
    totals[sg] = start + value;
  }
  metal::threadgroup_barrier(metal::mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    start += totals[i];
  }
  return start;
}

// Explicit top-K comparison with tie-break polarity baked into the template
// parameter so callers cannot silently mix conventions:
//   TieBreakSmaller = true  -> Inkling-2 (smaller expert id wins ties: `<`)
//   TieBreakSmaller = false -> Splash    (larger  expert id wins ties: `>`)
template <bool TieBreakSmaller>
inline bool moe_topk_better(float cand_v, uint cand_e, float best_v, uint best_e) {
  if constexpr (TieBreakSmaller) {
    return cand_v > best_v || (cand_v == best_v && cand_e < best_e);
  } else {
    return cand_v > best_v || (cand_v == best_v && cand_e > best_e);
  }
}

inline float moe_read_f32(device const uchar *ptr, ulong idx, uint is_f32) {
  if (is_f32 != 0u) {
    return reinterpret_cast<device const float *>(ptr)[idx];
  }
  return float(reinterpret_cast<device const bfloat *>(ptr)[idx]);
}

// Load 32 BF16 activations into two float4[4] packs using 4 parallel 128-bit
// uint4 loads. Pure bitcast + exact BF16->FP32 widen (invariant to fp contract).
inline void moe_load_bf16_32(
    device const bfloat *src,
    thread float4 (&x0)[4],
    thread float4 (&x1)[4]) {
  const device uint4 *p = reinterpret_cast<device const uint4 *>(src);
  const uint4 a = p[0];
  const uint4 b = p[1];
  const uint4 c = p[2];
  const uint4 d = p[3];
  x0[0] = float4(as_type<bfloat4>(a.xy));
  x0[1] = float4(as_type<bfloat4>(a.zw));
  x0[2] = float4(as_type<bfloat4>(b.xy));
  x0[3] = float4(as_type<bfloat4>(b.zw));
  x1[0] = float4(as_type<bfloat4>(c.xy));
  x1[1] = float4(as_type<bfloat4>(c.zw));
  x1[2] = float4(as_type<bfloat4>(d.xy));
  x1[3] = float4(as_type<bfloat4>(d.zw));
}

// Unpack 4 consecutive 5-bit unsigned codes (0..31) from the low 20 bits of
// `bits20`. Pure integer bit manipulation (zero FP ops).
inline uchar4 moe_unpack_q5_4(uint bits20) {
  return uchar4(
      uchar(bits20 & 31u),
      uchar((bits20 >> 5u) & 31u),
      uchar((bits20 >> 10u) & 31u),
      uchar((bits20 >> 15u) & 31u));
}

// Unpack one 32-element RowMajor 5-bit group (5 uint32 words = 160 bits,
// LSB-first) into 8 uchar4 registers. Pure integer bit manipulation.
inline void moe_decode_q5_32_regs(const device uint *w_ptr, thread uchar4 (&cw)[8]) {
  const uint w0 = w_ptr[0];
  const uint w1 = w_ptr[1];
  const uint w2 = w_ptr[2];
  const uint w3 = w_ptr[3];
  const uint w4 = w_ptr[4];
  cw[0] = moe_unpack_q5_4(w0);
  cw[1] = moe_unpack_q5_4((w0 >> 20u) | (w1 << 12u));
  cw[2] = moe_unpack_q5_4(w1 >> 8u);
  cw[3] = moe_unpack_q5_4((w1 >> 28u) | (w2 << 4u));
  cw[4] = moe_unpack_q5_4((w2 >> 16u) | (w3 << 16u));
  cw[5] = moe_unpack_q5_4(w3 >> 4u);
  cw[6] = moe_unpack_q5_4((w3 >> 24u) | (w4 << 8u));
  cw[7] = moe_unpack_q5_4(w4 >> 12u);
}

// Ordered simd_shuffle_down tree reduction across KLanes (power of 2 in 1..32).
// Pure FP32 additions (no multiplies, invariant to `#pragma clang fp contract`).
template <int KLanes>
inline float moe_reduce_k_lanes(float v) {
  if constexpr (KLanes >= 32) v += metal::simd_shuffle_down(v, 16);
  if constexpr (KLanes >= 16) v += metal::simd_shuffle_down(v, 8);
  if constexpr (KLanes >= 8)  v += metal::simd_shuffle_down(v, 4);
  if constexpr (KLanes >= 4)  v += metal::simd_shuffle_down(v, 2);
  if constexpr (KLanes >= 2)  v += metal::simd_shuffle_down(v, 1);
  return v;
}

// Single-simdgroup (32-lane) exact FP32 sigmoid + optional bias + 5-step
// butterfly top-K selection + sum normalization + route_scale + optional
// per-expert down_scale. Calls `emit(k, eid, w)` on `lane == 0u` for each
// `k in 0..K`.
template <uint MaxSlots, bool TieBreakSmaller, typename EmitFn>
inline void moe_sigmoid_bias_topk_row(
    device const uchar *logits_raw,
    ulong row_base,
    device const uchar *bias_raw,
    device const uchar *down_scale_raw,
    uint E,
    uint K,
    float route_scale,
    uint logits_f32,
    bool has_bias,
    uint bias_f32,
    bool has_down_scale,
    uint ds_f32,
    uint lane,
    EmitFn emit) {
  #pragma clang fp contract(off)
  float local_s[MaxSlots];
  float local_p[MaxSlots];
  int32_t local_id[MaxSlots];
  uint count = 0u;

  for (uint e = lane; e < E; e += 32u) {
    const float z = moe_read_f32(logits_raw, row_base + e, logits_f32);
    const float p = 1.0f / (1.0f + metal::exp(-z));
    const float s = has_bias ? (p + moe_read_f32(bias_raw, ulong(e), bias_f32)) : p;
    local_s[count] = s;
    local_p[count] = p;
    local_id[count] = int32_t(e);
    ++count;
  }

  int32_t sel_idx[16];
  float sel_p[16];
  float sum_p = 0.0f;

  for (uint k = 0u; k < K; ++k) {
    float best_s = -INFINITY;
    int32_t best_i = -1;
    float best_p = 0.0f;
    for (uint j = 0u; j < count; ++j) {
      const int32_t cid = local_id[j];
      if (cid >= 0) {
        const float cs = local_s[j];
        if (best_i < 0 ||
            moe_topk_better<TieBreakSmaller>(cs, uint(cid), best_s, uint(best_i))) {
          best_s = cs;
          best_i = cid;
          best_p = local_p[j];
        }
      }
    }

    // 5-step butterfly simdgroup reduction with explicit tie-break polarity.
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const float os = metal::simd_shuffle_xor(best_s, mask);
      const int32_t oi = metal::simd_shuffle_xor(best_i, mask);
      const float op = metal::simd_shuffle_xor(best_p, mask);
      if (oi >= 0 &&
          (best_i < 0 ||
           moe_topk_better<TieBreakSmaller>(os, uint(oi), best_s, uint(best_i)))) {
        best_s = os;
        best_i = oi;
        best_p = op;
      }
    }

    // Mark winner as picked in owning lane.
    for (uint j = 0u; j < count; ++j) {
      if (local_id[j] == best_i) {
        local_id[j] = -1;
      }
    }

    if (lane == 0u) {
      sel_idx[k] = best_i;
      sel_p[k] = best_p;
      sum_p += best_p;
    }
  }

  if (lane == 0u) {
    const float denom = sum_p + 1e-20f;
    for (uint k = 0u; k < K; ++k) {
      const int32_t eid = sel_idx[k];
      float w = (sel_p[k] / denom) * route_scale;
      if (has_down_scale) {
        w *= moe_read_f32(down_scale_raw, ulong(uint32_t(eid)), ds_f32);
      }
      emit(k, eid, w);
    }
  }
}
