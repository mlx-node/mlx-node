// Unified AOT Splash-Layout Tiled64 Q8_0 Linear Kernels for Qwen3.8-Flash-Next.
// Dual-target: compiles cleanly under BOTH `-std=metal4.0 -O3` (Apple10+ NAX + universal)
// and `-std=metal3.2 -O3` (Apple7-9 universal SIMD fallback).
//
// Exact Splash MDGG0001 Q8_0 Tiled64 layout (`N % 64 == 0`, `K % 64 == 0`, `G = K / 32`):
//   plane0: uint8 [N/64, G, 64, 32]  (signed int8_t codes in lane-owned chunk order)
//   meta:   half  [N/64, G, 64]      (64 contiguous half scales = one 128B cache line)
//
// Zero biases (saves 6% VRAM vs affine Q8_0), zero XOR in hot loops, zero TG weight staging,
// zero barriers in K loops across all three regimes:
//   1. Repack:           `qwen4_repack_q8_to_tiled64` (universal)
//   2. INT8 quantize:    `qwen4_tiled64_int8_quantize` (universal)
//   3. M = 1..=2:        `qwen4_tiled64_q8_col_m{1,2}_{bf16,silu_div4,swiglu,hcmix}` (universal)
//   4. M >= 3 (SIMD):    `qwen4_tiled64_q8_mat_simd_{bf16,silu_div4,swiglu,hcmix}` (universal)
//   5. Split-K reduce:   `qwen4_tiled64_split_reduce` (universal)
//   6. M = 3..=64 (NAX): `qwen4_tiled64_q8_mat_nax_{bf16,silu_div4,swiglu,hcmix}_m{16,32,48,64}`
//                        (Metal 4.0 only; Splash register-dequant matmul2d(16,32,16), 0 barriers in K)
//   7. M > 64 (NAX):     `qwen4_tiled64_q8_prefill_int8_nax_bf16{,_silu_div4,_swiglu,_hcmix}`
//                        (Metal 4.0 only; Splash INT8-act matmul2d(16,32,16), 0 TG mem, 0 barriers)

#pragma clang fp reassociate(off)

#include "qwen4_tiled64_abi.h"
#include <metal_simdgroup>
#include <metal_stdlib>
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

namespace {

constant constexpr uint kT64ColSplits = 8u;
constant constexpr uint kT64ColCols = 32u;
constant constexpr uint kT64SimdTileRows = 8u;

// Bit-exact MLX BF16 sigmoid / SiLU / SwiGLU epilogues (immune to `-O3` fast-math
// contraction and reciprocal approximations).
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline bfloat q4_t64_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(fabs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

inline bfloat q4_t64_silu_div4_bf16(float v) {
  const bfloat rounded = bfloat(v);
  const bfloat scaled = bfloat(float(rounded) * 0.25f);
  return bfloat(float(scaled) * float(q4_t64_sigmoid_bf16(scaled)));
}

inline bfloat q4_t64_swiglu_bf16(bfloat gate, float up) {
  return bfloat(float(bfloat(float(q4_t64_sigmoid_bf16(gate)) * float(gate))) * float(bfloat(up)));
}
#pragma clang fp contract(fast)

template <uint Ep>
struct Q4T64ScalarEp;

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_NONE> {
  static inline bfloat apply(float v, const device bfloat*, ulong) {
    return bfloat(v);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_SILU_DIV4> {
  static inline bfloat apply(float v, const device bfloat*, ulong) {
    return q4_t64_silu_div4_bf16(v);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_SWIGLU> {
  static inline bfloat apply(float v, const device bfloat* aux, ulong idx) {
    return q4_t64_swiglu_bf16(aux[idx], v);
  }
};

template <uint Ep>
inline bfloat q4_t64_apply_epilogue(float v, const device bfloat* aux, ulong idx) {
  return Q4T64ScalarEp<Ep>::apply(v, aux, idx);
}

// Dot one 32-element Tiled64 Q8_0 group `(cur_a, cur_b)` against 32 BF16 activations `xr[0..3]`.
// `cur_a = (e0..3, e16..19, e4..7, e20..23)`, `cur_b = (e8..11, e24..27, e12..15, e28..31)`.
inline float q4_t64_dot32_packed(
    uint4 cur_a,
    uint4 cur_b,
    const device uint4* xr) {
  const uint4 q0 = xr[0];
  const uint4 q1 = xr[1];
  const uint4 q2 = xr[2];
  const uint4 q3 = xr[3];
  float acc = dot(float4(as_type<char4>(cur_a.x)), float4(as_type<bfloat4>(q0.xy)));
  acc += dot(float4(as_type<char4>(cur_a.z)), float4(as_type<bfloat4>(q0.zw)));
  acc += dot(float4(as_type<char4>(cur_b.x)), float4(as_type<bfloat4>(q1.xy)));
  acc += dot(float4(as_type<char4>(cur_b.z)), float4(as_type<bfloat4>(q1.zw)));
  acc += dot(float4(as_type<char4>(cur_a.y)), float4(as_type<bfloat4>(q2.xy)));
  acc += dot(float4(as_type<char4>(cur_a.w)), float4(as_type<bfloat4>(q2.zw)));
  acc += dot(float4(as_type<char4>(cur_b.y)), float4(as_type<bfloat4>(q3.xy)));
  acc += dot(float4(as_type<char4>(cur_b.w)), float4(as_type<bfloat4>(q3.zw)));
  return acc;
}

// ============================================================================
// Regime 1: M = 1..=2 Splash Column Kernel (1 lane = 1 col, 8 SGs/TG split-K)
// ============================================================================

template <ushort Rows>
inline void q4_t64_col_dot(
    const device bfloat* x,
    uint K,
    const device uchar* plane0,
    const device half* meta,
    uint col,
    uint first,
    uint last,
    thread float (&sums)[Rows]) {
  const uint G = K >> 5u;
  const uint tile = col >> 6u;
  const uint row = col & 63u;
  const ulong base_idx = ulong(tile) * ulong(G) * 64ul + ulong(row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    sums[r] = 0.0f;
  }
  if (first >= last) {
    return;
  }

  uint4 wa = p0_base[ulong(first) * 128ul];
  uint4 wb = p0_base[ulong(first) * 128ul + 1ul];
  half md = m_base[ulong(first) * 64ul];

  for (uint g = first; g < last; ++g) {
    const uint4 cur_a = wa;
    const uint4 cur_b = wb;
    const float d = float(md);
    if (g + 1u < last) {
      const ulong next_off = ulong(g + 1u) * 128ul;
      wa = p0_base[next_off];
      wb = p0_base[next_off + 1ul];
      md = m_base[ulong(g + 1u) * 64ul];
    }
    const float4 w0 = float4(as_type<char4>(cur_a.x));
    const float4 w4 = float4(as_type<char4>(cur_a.y));
    const float4 w1 = float4(as_type<char4>(cur_a.z));
    const float4 w5 = float4(as_type<char4>(cur_a.w));
    const float4 w2 = float4(as_type<char4>(cur_b.x));
    const float4 w6 = float4(as_type<char4>(cur_b.y));
    const float4 w3 = float4(as_type<char4>(cur_b.z));
    const float4 w7 = float4(as_type<char4>(cur_b.w));
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      const device uint4* xr =
          reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + ulong(g) * 32ul);
      const uint4 q0 = xr[0];
      const uint4 q1 = xr[1];
      const uint4 q2 = xr[2];
      const uint4 q3 = xr[3];
      float acc = dot(w0, float4(as_type<bfloat4>(q0.xy)));
      acc += dot(w1, float4(as_type<bfloat4>(q0.zw)));
      acc += dot(w2, float4(as_type<bfloat4>(q1.xy)));
      acc += dot(w3, float4(as_type<bfloat4>(q1.zw)));
      acc += dot(w4, float4(as_type<bfloat4>(q2.xy)));
      acc += dot(w5, float4(as_type<bfloat4>(q2.zw)));
      acc += dot(w6, float4(as_type<bfloat4>(q3.xy)));
      acc += dot(w7, float4(as_type<bfloat4>(q3.zw)));
      sums[r] = fma(d, acc, sums[r]);
    }
  }
}

template <ushort Rows, uint Ep>
inline void q4_t64_col_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[Rows][32],
    uint2 group,
    uint sg,
    uint lane) {
  const uint K = p.K;
  const uint N = p.N;
  const uint G = K >> 5u;
  const uint col = group.x * kT64ColCols + lane;
  const uint split = group.y;
  if (col >= N || split >= p.splits) {
    return;
  }

  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint first = begin + (sg * (end - begin)) / kT64ColSplits;
  const uint last = begin + ((sg + 1u) * (end - begin)) / kT64ColSplits;

  float sums[Rows];
  q4_t64_col_dot<Rows>(x, K, plane0, meta, col, first, last, sums);

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    parts[sg][r][lane] = sums[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) {
    return;
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < kT64ColSplits; ++s) {
      total += parts[s][r][lane];
    }
    if (p.splits > 1u) {
      partials[(ulong(split) * ulong(p.M) + ulong(r)) * ulong(N) + ulong(col)] = total;
    } else {
      const ulong at = ulong(r) * ulong(N) + ulong(col);
      y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at);
    }
  }
}

template <ushort Rows>
inline void q4_t64_col_hcmix_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[4][Rows][32],
    uint2 group,
    uint sg,
    uint lane) {
  const uint K = p.K;
  const uint N = p.N;
  const uint H = N >> 2u;
  const uint G = K >> 5u;
  const uint d = group.x * kT64ColCols + lane;
  if (d >= H) {
    return;
  }

  const uint first = (sg * G) / kT64ColSplits;
  const uint last = ((sg + 1u) * G) / kT64ColSplits;

  const uint h_tiles = H >> 6u;
  const uint tile_d = d >> 6u;
  const uint row_d = d & 63u;
  const ulong stream_stride_recs = ulong(h_tiles) * ulong(G) * 64ul;
  const ulong base_d = ulong(tile_d) * ulong(G) * 64ul + ulong(row_d);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_d * 2ul;
  const device half* m_base = meta + base_d;

  float sums[4][Rows];
#pragma unroll
  for (uint s = 0u; s < 4u; ++s) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      sums[s][r] = 0.0f;
    }
  }

  // Share each 32-element activation slice across all 4 hyper-connection streams!
  for (uint g = first; g < last; ++g) {
    const ulong g_rec = ulong(g) * 64ul;
    uint4 xq[Rows][4];
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      const device uint4* xr =
          reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + ulong(g) * 32ul);
      xq[r][0] = xr[0];
      xq[r][1] = xr[1];
      xq[r][2] = xr[2];
      xq[r][3] = xr[3];
    }
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const ulong s_rec = ulong(s) * stream_stride_recs + g_rec;
      const uint4 cur_a = p0_base[s_rec * 2ul];
      const uint4 cur_b = p0_base[s_rec * 2ul + 1ul];
      const float sc = float(m_base[s_rec]);
      const float4 w0 = float4(as_type<char4>(cur_a.x));
      const float4 w4 = float4(as_type<char4>(cur_a.y));
      const float4 w1 = float4(as_type<char4>(cur_a.z));
      const float4 w5 = float4(as_type<char4>(cur_a.w));
      const float4 w2 = float4(as_type<char4>(cur_b.x));
      const float4 w6 = float4(as_type<char4>(cur_b.y));
      const float4 w3 = float4(as_type<char4>(cur_b.z));
      const float4 w7 = float4(as_type<char4>(cur_b.w));
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        float acc = dot(w0, float4(as_type<bfloat4>(xq[r][0].xy)));
        acc += dot(w1, float4(as_type<bfloat4>(xq[r][0].zw)));
        acc += dot(w2, float4(as_type<bfloat4>(xq[r][1].xy)));
        acc += dot(w3, float4(as_type<bfloat4>(xq[r][1].zw)));
        acc += dot(w4, float4(as_type<bfloat4>(xq[r][2].xy)));
        acc += dot(w5, float4(as_type<bfloat4>(xq[r][2].zw)));
        acc += dot(w6, float4(as_type<bfloat4>(xq[r][3].xy)));
        acc += dot(w7, float4(as_type<bfloat4>(xq[r][3].zw)));
        sums[s][r] = fma(sc, acc, sums[s][r]);
      }
    }
  }

#pragma unroll
  for (uint s = 0u; s < 4u; ++s) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      parts[sg][s][r][lane] = sums[s][r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) {
    return;
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    bfloat total = bfloat(0.0f);
#pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      float sum = 0.0f;
#pragma unroll
      for (uint k = 0u; k < kT64ColSplits; ++k) {
        sum += parts[k][s][r][lane];
      }
      const bfloat sg_v = q4_t64_sigmoid_bf16(bfloat(sum));
      const bfloat n_v = aux[ulong(r) * ulong(N) + ulong(s) * ulong(H) + ulong(d)];
      total = bfloat(total + bfloat(sg_v * n_v));
    }
    y[ulong(r) * ulong(H) + ulong(d)] = bfloat(total * bfloat(0.25f));
  }
}

// ============================================================================
// Regime 2B: Universal Non-NAX SIMD Tiled Kernel (M >= 3, BM = 8, BN = 32)
// ============================================================================

template <ushort TileRows>
inline void q4_t64_simd_tile_dot(
    const device bfloat* x,
    uint M,
    uint K,
    uint row0,
    const device uchar* plane0,
    const device half* meta,
    uint col,
    uint first,
    uint last,
    thread float (&sums)[TileRows]) {
  const uint G = K >> 5u;
  const uint tile = col >> 6u;
  const uint row = col & 63u;
  const ulong base_idx = ulong(tile) * ulong(G) * 64ul + ulong(row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;

#pragma unroll
  for (ushort r = 0; r < TileRows; ++r) {
    sums[r] = 0.0f;
  }
  if (first >= last) {
    return;
  }

  for (uint g = first; g < last; ++g) {
    const uint4 cur_a = p0_base[ulong(g) * 128ul];
    const uint4 cur_b = p0_base[ulong(g) * 128ul + 1ul];
    const float d = float(m_base[ulong(g) * 64ul]);
#pragma unroll
    for (ushort r = 0; r < TileRows; ++r) {
      const uint m = min(row0 + uint(r), M - 1u);
      const device uint4* xr =
          reinterpret_cast<const device uint4*>(x + ulong(m) * ulong(K) + ulong(g) * 32ul);
      sums[r] = fma(d, q4_t64_dot32_packed(cur_a, cur_b, xr), sums[r]);
    }
  }
}

template <uint Ep>
inline void q4_t64_mat_simd_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64SimdTileRows][32],
    uint3 group,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint N = p.N;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint row0 = group.z * kT64SimdTileRows;
  const uint col = group.x * kT64ColCols + lane;
  const uint split = group.y;
  if (row0 >= M || col >= N || split >= p.splits) {
    return;
  }
  const uint live = min(kT64SimdTileRows, M - row0);
  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint first = begin + (sg * (end - begin)) / kT64ColSplits;
  const uint last = begin + ((sg + 1u) * (end - begin)) / kT64ColSplits;

  if (live <= 4u) {
    float sums[4];
    q4_t64_simd_tile_dot<4>(x, M, K, row0, plane0, meta, col, first, last, sums);
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      parts[sg][r][lane] = sums[r];
    }
  } else {
    float sums[8];
    q4_t64_simd_tile_dot<8>(x, M, K, row0, plane0, meta, col, first, last, sums);
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      parts[sg][r][lane] = sums[r];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // All 256 threads reduce 8 rows x 32 cols in parallel (sg -> row, lane -> col).
  const uint r = sg;
  if (r >= live) {
    return;
  }
  float total = 0.0f;
#pragma unroll
  for (uint s = 0u; s < kT64ColSplits; ++s) {
    total += parts[s][r][lane];
  }
  const uint m = row0 + r;
  if (p.splits > 1u) {
    partials[(ulong(split) * ulong(M) + ulong(m)) * ulong(N) + ulong(col)] = total;
  } else {
    const ulong at = ulong(m) * ulong(N) + ulong(col);
    y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at);
  }
}

inline void q4_t64_mat_simd_hcmix_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64SimdTileRows][32],
    uint3 group,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint N = p.N;
  const uint H = N >> 2u;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint row0 = group.z * kT64SimdTileRows;
  const uint d = group.x * kT64ColCols + lane;
  if (row0 >= M || d >= H) {
    return;
  }
  const uint live = min(kT64SimdTileRows, M - row0);
  const uint first = (sg * G) / kT64ColSplits;
  const uint last = ((sg + 1u) * G) / kT64ColSplits;

  bfloat mix_acc = bfloat(0.0f);
  const uint r_out = sg;
  const uint m_out = row0 + r_out;

  for (uint stream = 0u; stream < 4u; ++stream) {
    const uint col_s = stream * H + d;
    if (live <= 4u) {
      float sums[4];
      q4_t64_simd_tile_dot<4>(x, M, K, row0, plane0, meta, col_s, first, last, sums);
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        parts[sg][r][lane] = sums[r];
      }
    } else {
      float sums[8];
      q4_t64_simd_tile_dot<8>(x, M, K, row0, plane0, meta, col_s, first, last, sums);
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        parts[sg][r][lane] = sums[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r_out < live) {
      float total = 0.0f;
#pragma unroll
      for (uint k = 0u; k < kT64ColSplits; ++k) {
        total += parts[k][r_out][lane];
      }
      const bfloat sg_v = q4_t64_sigmoid_bf16(bfloat(total));
      const bfloat n_v =
          aux[ulong(m_out) * ulong(N) + ulong(stream) * ulong(H) + ulong(d)];
      mix_acc = bfloat(mix_acc + bfloat(sg_v * n_v));
    }
    if (stream + 1u < 4u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (r_out < live) {
    y[ulong(m_out) * ulong(H) + ulong(d)] = bfloat(mix_acc * bfloat(0.25f));
  }
}

#if __METAL_VERSION__ >= 400
// ============================================================================
// Metal 4.0 NAX Helpers & Kernels (Apple10+ / M5+)
// ============================================================================

constant constexpr uint kT64ColThreads = kT64ColSplits * 32u;  // 256
constant constexpr ushort kT64MatFragRows = 16;
constant constexpr ushort kT64MatStep = 16;
constant constexpr uint kT64MatOutputs =
    (uint(kT64MatFragRows) * kT64ColCols) / kT64ColThreads;  // 2

constant constexpr uint kT64I8FragM = 16u;
constant constexpr uint kT64I8FragN = 32u;
constant constexpr uint kT64I8FragK = 16u;
constant constexpr uint kT64I8RowFrags = 2u;
constant constexpr uint kT64I8Elements = 16u;
constant constexpr uint kT64I8BM = kT64I8RowFrags * kT64I8FragM;  // 32
constant constexpr uint kT64I8BN = 64u;
constant constexpr uint kT64I8Walk = 16u;

// Lane's (col, row) in matmul2d(16, 32, 16) simdgroup layouts (identical for half and int8).
// coord.x in {0, 4, 8, 12}, coord.y in {0..7}.
inline ushort2 q4_t64_coord(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Walk-16 L2 tile schedule: 16 consecutive threadgroups along grid.x process
// up to 16 row tiles of the same 64-column weight tile.
inline uint2 q4_t64_walk(uint at, uint2 grid) {
  const uint block = at / (kT64I8Walk * grid.x);
  const uint height = min(kT64I8Walk, grid.y - block * kT64I8Walk);
  const uint i = at - block * kT64I8Walk * grid.x;
  return uint2(i / height, block * kT64I8Walk + i % height);
}

// Regime 2A: Splash Register-Dequant Matrix Tile (M = 3..=64, 0 TG staging & 0 barriers in K).
// Grid: (N/32, splits, ceil(M / (16*Fragments))), TG: (256, 1, 1) = 8 SGs.
template <ushort Fragments, uint Ep>
inline void q4_t64_mat_nax_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64MatFragRows][kT64ColCols],
    threadgroup bfloat* mix_tg,
    uint3 group,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint N = p.N;
  const uint K = p.K;
  const uint G = K >> 5u;
  constexpr uint kGroupRows = uint(Fragments) * uint(kT64MatFragRows);
  const uint row0 = group.z * kGroupRows;
  const uint split = group.y;
  if (row0 >= M || split >= p.splits) {
    return;
  }

  constexpr bool kHcMix = (Ep == QWEN4_TILED64_EP_HCMIX);
  const uint H = kHcMix ? (N >> 2u) : N;
  const uint col0 = group.x * kT64ColCols;
  if (col0 >= H) {
    return;
  }

  const uint live = min(kGroupRows, M - row0);
  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint tid = sg * 32u + lane;
  const ushort2 coord = q4_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;

  constexpr auto desc = matmul2d_descriptor(
      kT64MatFragRows,
      kT64ColCols,
      kT64MatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  device bfloat* x_rows = const_cast<device bfloat*>(x + ulong(row0) * ulong(K));
  const array<int, 2> x_strides{1, int(K)};
  // Full 16-row fragments use Splash's zero-bounds-check static extents;
  // partial tail fragments (live % 16 != 0) use dynamic extents so MPP
  // hardware zero-fills rows >= live with zero OOB device memory loads.
  const auto step_full = [&](uint input, ushort fi) __attribute__((always_inline)) {
    return tensor(
        x_rows + ulong(input) + ulong(fi) * ulong(kT64MatFragRows) * ulong(K),
        extents<int, kT64MatStep, kT64MatFragRows>(),
        x_strides);
  };
  const auto step_tail = [&](uint input, ushort fi, uint frag_rows) __attribute__((always_inline)) {
    return tensor<device bfloat, dextents<int, 2>, tensor_inline>(
        x_rows + ulong(input) + ulong(fi) * ulong(kT64MatFragRows) * ulong(K),
        dextents<int, 2>{int(kT64MatStep), int(frag_rows)},
        x_strides);
  };

  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice_proto = step_full(0u, ushort(0));
  auto s0 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
  auto s1 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
  auto s2 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
  auto s3 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();

  const auto each = [&](auto fn) __attribute__((always_inline)) {
    fn(ushort(0), s0);
    if constexpr (Fragments > 1) fn(ushort(1), s1);
    if constexpr (Fragments > 2) fn(ushort(2), s2);
    if constexpr (Fragments > 3) fn(ushort(3), s3);
  };

  constexpr uint kStreams = kHcMix ? 4u : 1u;
  for (uint stream = 0u; stream < kStreams; ++stream) {
    each([&](ushort, thread auto& sums) __attribute__((always_inline)) {
#pragma unroll
      for (ushort e = 0; e < sums.get_capacity(); ++e) {
        sums[e] = 0.0f;
      }
    });

    const uint w_col0 = kHcMix ? (stream * H + col0) : col0;
    const uint plane_tile = w_col0 >> 6u;
    const uint plane_row = (w_col0 & 63u) + uint(coord.y);
    const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
    const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
    const device half* cm = meta + base_rec;

    // Zero TG staging and zero barriers inside the K loop!
    for (uint g = begin + sg; g < end; g += kT64ColSplits) {
      const device uchar* g0 = c0 + ulong(g) * 64ul * 32ul;
      const device half* gm = cm + ulong(g) * 64ul;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const uint2 q =
            *reinterpret_cast<const device uint2*>(g0 + ulong(8u * uint(j)) * 32ul);
        const half d = gm[8u * uint(j)];
        const half4 lo = half4(as_type<char4>(q.x)) * d;
        const half4 hi = half4(as_type<char4>(q.y)) * d;
#pragma unroll
        for (ushort i = 0; i < 4; ++i) {
          first[4u * j + i] = lo[i];
          second[4u * j + i] = hi[i];
        }
      }
      each([&](ushort fi, thread auto& sums) __attribute__((always_inline)) {
        const uint frag_first = uint(fi) * uint(kT64MatFragRows);
        if (frag_first < live) {
          const uint frag_rows = live - frag_first;
          if (frag_rows >= uint(kT64MatFragRows)) {
            auto a = step_full(g * 32u, fi);
            op.run(a, first, sums);
            auto b = step_full(g * 32u + kT64MatStep, fi);
            op.run(b, second, sums);
          } else {
            auto a = step_tail(g * 32u, fi, frag_rows);
            op.run(a, first, sums);
            auto b = step_tail(g * 32u + kT64MatStep, fi, frag_rows);
            op.run(b, second, sums);
          }
        }
      });
    }

    // Fold each 16-row fragment across the 8 simdgroups in ascending SG order.
    each([&](ushort fi, thread auto& sums) __attribute__((always_inline)) {
      const uint frag_first = uint(fi) * uint(kT64MatFragRows);
      if (frag_first >= live) {
        return;
      }
      const uint frag_rows = min(live - frag_first, uint(kT64MatFragRows));
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (ushort e = 0; e < 16; ++e) {
        const uint lr = uint(coord.y) + 8u * ((uint(e) >> 2u) & 1u);
        const uint lc = uint(coord.x) + 16u * (uint(e) >> 3u) + (uint(e) & 3u);
        if (lr < frag_rows) {
          parts[sg][lr][lc] = float(sums[e]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
      for (uint o = 0u; o < kT64MatOutputs; ++o) {
        const uint idx = tid + o * kT64ColThreads;
        const uint lr = idx >> 5u;
        const uint lc = idx & 31u;
        if (lr >= frag_rows) {
          continue;
        }
        float total = 0.0f;
#pragma unroll
        for (uint s = 0u; s < kT64ColSplits; ++s) {
          total += parts[s][lr][lc];
        }
        const uint r = row0 + frag_first + lr;
        if constexpr (kHcMix) {
          const bfloat sg_v = q4_t64_sigmoid_bf16(bfloat(total));
          const bfloat n_v =
              aux[ulong(r) * ulong(N) + ulong(stream) * ulong(H) + ulong(col0 + lc)];
          const uint m_idx = (uint(fi) * kT64MatOutputs + o) * kT64ColThreads + tid;
          const bfloat prev = (stream == 0u) ? bfloat(0.0f) : mix_tg[m_idx];
          const bfloat acc = bfloat(prev + bfloat(sg_v * n_v));
          if (stream == 3u) {
            y[ulong(r) * ulong(H) + ulong(col0 + lc)] = bfloat(acc * bfloat(0.25f));
          } else {
            mix_tg[m_idx] = acc;
          }
        } else if (p.splits > 1u) {
          partials[(ulong(split) * ulong(M) + ulong(r)) * ulong(N) + ulong(col0 + lc)] =
              total;
        } else {
          const ulong at = ulong(r) * ulong(N) + ulong(col0 + lc);
          y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at);
        }
      }
    });
  }
}

template <uint Ep>
inline void q4_t64_i8_store_quad(
    device bfloat* y,
    const device bfloat* aux,
    ulong o0,
    float v0,
    float v1,
    float v2,
    float v3) {
  if constexpr (Ep == QWEN4_TILED64_EP_NONE) {
    *reinterpret_cast<device bfloat4*>(y + o0) =
        bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
  } else if constexpr (Ep == QWEN4_TILED64_EP_SILU_DIV4) {
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_t64_silu_div4_bf16(v0),
        q4_t64_silu_div4_bf16(v1),
        q4_t64_silu_div4_bf16(v2),
        q4_t64_silu_div4_bf16(v3));
  } else {
    static_assert(Ep == QWEN4_TILED64_EP_SWIGLU, "unsupported quad epilogue");
    const bfloat4 g4 = *reinterpret_cast<const device bfloat4*>(aux + o0);
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_t64_swiglu_bf16(g4.x, v0),
        q4_t64_swiglu_bf16(g4.y, v1),
        q4_t64_swiglu_bf16(g4.z, v2),
        q4_t64_swiglu_bf16(g4.w, v3));
  }
}

// Regime 3: Splash INT8-Activation NAX Prefill Tile (M > 64, BM=32, BN=64, BK=64).
// Zero threadgroup memory and zero barriers in the entire kernel!
template <uint Ep>
inline void q4_t64_prefill_int8_nax_impl(
    const device int8_t* xq,
    const device float* x_sa,
    const device uchar* plane0,
    const device half* meta,
    device bfloat* y,
    const device bfloat* aux,
    constant Qwen4Tiled64LinearParams& p,
    uint2 group,
    ushort lane,
    ushort sg) {
  constexpr bool kHcMix = (Ep == QWEN4_TILED64_EP_HCMIX);
  const uint M = p.M;
  const uint M_pad = p.M_pad;
  const uint N = p.N;
  const uint H = kHcMix ? (N >> 2u) : N;
  const uint K = p.K;

  const uint col_tiles = H / kT64I8BN;
  const uint row_tiles = (M + kT64I8BM - 1u) / kT64I8BM;
  const uint at = group.y * kT64I8Walk + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint2 tile = q4_t64_walk(at, uint2(col_tiles, row_tiles));
  const uint row_base = tile.y * kT64I8BM;
  const uint col_local = uint(sg) * kT64I8FragN;
  const ushort2 coord = q4_t64_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kT64I8BN + n_run_local;

  constexpr auto desc = matmul2d_descriptor(
      kT64I8FragM,
      kT64I8FragN,
      kT64I8FragK,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(
      kT64I8FragM,
      kT64I8FragN,
      kT64I8FragK,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  matmul2d<desc_set, execution_simdgroup> op_set;

  auto ct_a =
      op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto ct_b =
      op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto acc0 = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), int32_t>();

  const uint groups64 = K >> 6u;
  const uint G = K >> 5u;
  const device int8_t* x_base = xq + ulong(m_base) * ulong(K) + ulong(cx * 4u);
  const ulong x_s8 = ulong(8u) * ulong(K);
  const ulong x_s16 = ulong(16u) * ulong(K);
  const uint plane_row_b = col_local + uint(coord.y);

  bfloat mix_acc[kT64I8RowFrags][kT64I8Elements];
  if constexpr (kHcMix) {
#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint e = 0u; e < kT64I8Elements; ++e) {
        mix_acc[i][e] = bfloat(0.0f);
      }
    }
  }

  constexpr uint kStreams = kHcMix ? 4u : 1u;
  for (uint stream = 0u; stream < kStreams; ++stream) {
    float cf[kT64I8RowFrags][kT64I8Elements];
#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint e = 0u; e < kT64I8Elements; ++e) {
        cf[i][e] = 0.0f;
      }
    }

    const uint w_tile = kHcMix ? (stream * col_tiles + tile.x) : tile.x;
    const ulong tile_rec0 = ulong(w_tile) * ulong(G) * 64ul;
    const device uchar* wq =
        plane0 + (tile_rec0 + ulong(plane_row_b)) * 32ul + ulong(cx) * 8ul;
    const device half* mq = meta + tile_rec0 + ulong(n_run_local);

    for (uint g64 = 0u; g64 < groups64; ++g64) {
      const device float* xsg = x_sa + ulong(g64) * ulong(M_pad) + ulong(m_base);
      const float sa00 = xsg[0];
      const float sa01 = xsg[8];
      const float sa10 = xsg[16];
      const float sa11 = xsg[24];

#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint g32 = g64 * 2u + h;
        const ulong g32_off = ulong(g32) * 64ul;
        uint2 wv[4];
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          // wv[q].x = sequential elements 4*cx..4*cx+3; wv[q].y = 16+4*cx..16+4*cx+3.
          wv[q] = *reinterpret_cast<const device uint2*>(
              wq + (g32_off + ulong(q) * 8ul) * 32ul);
        }

#pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const char4 quad = as_type<char4>(t ? wv[q].y : wv[q].x);
            const uint base = q * 4u;
            ct_b[base + 0u] = quad.x;
            ct_b[base + 1u] = quad.y;
            ct_b[base + 2u] = quad.z;
            ct_b[base + 3u] = quad.w;
          }
          const ulong xo = ulong(g32) * 32ul + ulong(t * 16u);
#pragma unroll
          for (uint hf = 0u; hf < kT64I8RowFrags; ++hf) {
            const device int8_t* xa = x_base + ulong(hf) * x_s16 + xo;
            const char4 a0 = as_type<char4>(*reinterpret_cast<const device uint*>(xa));
            const char4 a1 =
                as_type<char4>(*reinterpret_cast<const device uint*>(xa + x_s8));
            ct_a[0] = a0.x;
            ct_a[1] = a0.y;
            ct_a[2] = a0.z;
            ct_a[3] = a0.w;
            ct_a[4] = a1.x;
            ct_a[5] = a1.y;
            ct_a[6] = a1.z;
            ct_a[7] = a1.w;
            if (t == 0u) {
              if (hf == 0u) {
                op_set.run(ct_a, ct_b, acc0);
              } else {
                op_set.run(ct_a, ct_b, acc1);
              }
            } else {
              if (hf == 0u) {
                op.run(ct_a, ct_b, acc0);
              } else {
                op.run(ct_a, ct_b, acc1);
              }
            }
          }
        }

        // Direct coalesced load from the single 128B cache line of `meta[w_tile, g32, 0..63]`!
        const half4 d0 = *reinterpret_cast<const device half4*>(mq + g32_off);
        const half4 d1 = *reinterpret_cast<const device half4*>(mq + g32_off + 16ul);
#pragma unroll
        for (uint e = 0u; e < kT64I8Elements; ++e) {
          const uint r = (e & 7u) >> 2u;
          const float d = float((e >> 3u) ? d1[e & 3u] : d0[e & 3u]);
          cf[0][e] = fma((r ? sa01 : sa00) * d, float(acc0[e]), cf[0][e]);
          cf[1][e] = fma((r ? sa11 : sa10) * d, float(acc1[e]), cf[1][e]);
        }
      }
    }

    if constexpr (kHcMix) {
#pragma unroll
      for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
          const uint m = m_base + i * kT64I8FragM + r * 8u;
          if (m >= M) {
            continue;
          }
#pragma unroll
          for (uint hh = 0u; hh < 2u; ++hh) {
            const uint eb = hh * 8u + r * 4u;
            const ulong a_off =
                ulong(m) * ulong(N) + ulong(stream) * ulong(H) + ulong(n_run + hh * 16u);
            const bfloat4 a4 = *reinterpret_cast<const device bfloat4*>(aux + a_off);
            mix_acc[i][eb + 0u] = bfloat(
                mix_acc[i][eb + 0u] + bfloat(q4_t64_sigmoid_bf16(bfloat(cf[i][eb + 0u])) * a4.x));
            mix_acc[i][eb + 1u] = bfloat(
                mix_acc[i][eb + 1u] + bfloat(q4_t64_sigmoid_bf16(bfloat(cf[i][eb + 1u])) * a4.y));
            mix_acc[i][eb + 2u] = bfloat(
                mix_acc[i][eb + 2u] + bfloat(q4_t64_sigmoid_bf16(bfloat(cf[i][eb + 2u])) * a4.z));
            mix_acc[i][eb + 3u] = bfloat(
                mix_acc[i][eb + 3u] + bfloat(q4_t64_sigmoid_bf16(bfloat(cf[i][eb + 3u])) * a4.w));
          }
        }
      }
    } else {
#pragma unroll
      for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
          const uint m = m_base + i * kT64I8FragM + r * 8u;
          if (m >= M) {
            continue;
          }
#pragma unroll
          for (uint hh = 0u; hh < 2u; ++hh) {
            const uint eb = hh * 8u + r * 4u;
            const ulong o0 = ulong(m) * ulong(N) + ulong(n_run + hh * 16u);
            q4_t64_i8_store_quad<Ep>(
                y,
                aux,
                o0,
                cf[i][eb + 0u],
                cf[i][eb + 1u],
                cf[i][eb + 2u],
                cf[i][eb + 3u]);
          }
        }
      }
    }
  }

  if constexpr (kHcMix) {
#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        const uint m = m_base + i * kT64I8FragM + r * 8u;
        if (m >= M) {
          continue;
        }
#pragma unroll
        for (uint hh = 0u; hh < 2u; ++hh) {
          const uint eb = hh * 8u + r * 4u;
          const ulong o0 = ulong(m) * ulong(H) + ulong(n_run + hh * 16u);
          *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
              bfloat(mix_acc[i][eb + 0u] * bfloat(0.25f)),
              bfloat(mix_acc[i][eb + 1u] * bfloat(0.25f)),
              bfloat(mix_acc[i][eb + 2u] * bfloat(0.25f)),
              bfloat(mix_acc[i][eb + 3u] * bfloat(0.25f)));
        }
      }
    }
  }
}
#endif  // __METAL_VERSION__ >= 400

}  // namespace

// ============================================================================
// Universal Kernels (Metal 3.2 & Metal 4.0)
// ============================================================================

// Repack row-major `q8_symmetric_128` (`w [N, K/4]` u32, `scales [N, K/32]` f16)
// into Splash exact Tiled64 Q8_0 (`plane0 [N/64, K/32, 64, 32]` u8, `meta [N/64, K/32, 64]` f16).
// Grid: (N / 64, ceil(G / 4), 1), TG: (256, 1, 1) -> 100% coalesced tile stores!
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_repack_q8_to_tiled64(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    device uchar* plane0 [[buffer(2)]],
    device half* meta [[buffer(3)]],
    constant Qwen4Tiled64RepackParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint row_in_tile = tid & 63u;
  const uint g = group.y * 4u + (tid >> 6u);
  const uint G = p.groups;
  if (g >= G || group.x >= (p.N >> 6u)) {
    return;
  }
  const uint n = group.x * 64u + row_in_tile;
  const device uint4* src =
      reinterpret_cast<const device uint4*>(w) + ulong(n) * ulong(G * 2u) + ulong(g) * 2ul;
  const uint4 a = src[0] ^ 0x80808080u;  // elements [0..3, 4..7, 8..11, 12..15]
  const uint4 b = src[1] ^ 0x80808080u;  // elements [16..19, 20..23, 24..27, 28..31]

  const ulong idx = (ulong(group.x) * ulong(G) + ulong(g)) * 64ul + ulong(row_in_tile);
  device uint4* dst = reinterpret_cast<device uint4*>(plane0) + idx * 2ul;
  dst[0] = uint4(a.x, b.x, a.y, b.y);  // chunk 0 (0..3, 16..19), chunk 1 (4..7, 20..23)
  dst[1] = uint4(a.z, b.z, a.w, b.w);  // chunk 2 (8..11, 24..27), chunk 3 (12..15, 28..31)
  meta[idx] = scales[ulong(n) * ulong(G) + ulong(g)];
}

// Per-64 symmetric INT8 activation quantizer (exact Splash `int8_activations.h` rule).
// Grid: (K / 64, M_pad / 4, 1), TG: (32, 4, 1) = 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_int8_quantize(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* x_sa [[buffer(2)]],
    constant Qwen4Tiled64QuantParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g64 = group.x;
  const uint m = group.y * 4u + sg;
  if (g64 >= (p.K >> 6u) || m >= p.M_pad) {
    return;
  }

  const ulong row_base = ulong(m) * ulong(p.K) + ulong(g64) * 64ul;
  device uint* sa_out =
      reinterpret_cast<device uint*>(x_sa) + ulong(g64) * ulong(p.M_pad);

  if (m >= p.M) {
    xq[row_base + ulong(lane)] = int8_t(0);
    xq[row_base + 32ul + ulong(lane)] = int8_t(0);
    if (lane == 0u) {
      sa_out[m] = 0u;
    }
    return;
  }

  const bfloat b0 = x[row_base + ulong(lane)];
  const bfloat b1 = x[row_base + 32ul + ulong(lane)];
  const bool nf0 = (as_type<ushort>(b0) & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf1 = (as_type<ushort>(b1) & ushort(0x7f80u)) == ushort(0x7f80u);
  const float f0 = float(b0);
  const float f1 = float(b1);
  const float ax = max(nf0 ? 0.0f : fabs(f0), nf1 ? 0.0f : fabs(f1));
  const float amax = simd_max(ax);
  const bool any_nf = simd_any(nf0 || nf1);
  const bool coded = (!any_nf) && (amax > 0x1p-100f);
  const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
  const float inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;
  const int q0 = coded ? int(clamp(rint(f0 * inv), -127.0f, 127.0f)) : 0;
  const int q1 = coded ? int(clamp(rint(f1 * inv), -127.0f, 127.0f)) : 0;

  xq[row_base + ulong(lane)] = int8_t(q0);
  xq[row_base + 32ul + ulong(lane)] = int8_t(q1);
  if (lane == 0u) {
    sa_out[m] = any_nf ? 0x7fc00000u : as_type<uint>(scale);
  }
}

// Regime 1 (M = 1..=2) Column Kernels (Grid: (N/32, splits, 1), TG: (256, 1, 1))
#define QWEN4_T64_COL_KERNEL(Name, Rows, Ep)                                       \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                    \
      const device bfloat* x [[buffer(0)]],                                        \
      const device uchar* plane0 [[buffer(1)]],                                    \
      const device half* meta [[buffer(2)]],                                       \
      const device bfloat* aux [[buffer(3)]],                                      \
      device bfloat* y [[buffer(4)]],                                              \
      device float* partials [[buffer(5)]],                                        \
      constant Qwen4Tiled64LinearParams& p [[buffer(6)]],                          \
      uint2 group [[threadgroup_position_in_grid]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]]) {                                   \
    threadgroup float parts[kT64ColSplits][Rows][32];                              \
    q4_t64_col_impl<Rows, Ep>(                                                     \
        x, plane0, meta, aux, y, partials, p, parts, group, sg, lane);             \
  }

QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m1_bf16, 1, QWEN4_TILED64_EP_NONE)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m1_silu_div4, 1, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m1_swiglu, 1, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_bf16, 2, QWEN4_TILED64_EP_NONE)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_silu_div4, 2, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_swiglu, 2, QWEN4_TILED64_EP_SWIGLU)
#undef QWEN4_T64_COL_KERNEL

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_tiled64_q8_col_m1_hcmix(
    const device bfloat* x [[buffer(0)]],
    const device uchar* plane0 [[buffer(1)]],
    const device half* meta [[buffer(2)]],
    const device bfloat* aux [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[kT64ColSplits][4][1][32];
  q4_t64_col_hcmix_impl<1>(x, plane0, meta, aux, y, p, parts, group, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_tiled64_q8_col_m2_hcmix(
    const device bfloat* x [[buffer(0)]],
    const device uchar* plane0 [[buffer(1)]],
    const device half* meta [[buffer(2)]],
    const device bfloat* aux [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[kT64ColSplits][4][2][32];
  q4_t64_col_hcmix_impl<2>(x, plane0, meta, aux, y, p, parts, group, sg, lane);
}

// Regime 2B (Non-NAX Universal SIMD M >= 3) (Grid: (N/32, splits, ceil(M/8)), TG: (256, 1, 1))
#define QWEN4_T64_SIMD_KERNEL(Name, Ep)                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                    \
      const device bfloat* x [[buffer(0)]],                                        \
      const device uchar* plane0 [[buffer(1)]],                                    \
      const device half* meta [[buffer(2)]],                                       \
      const device bfloat* aux [[buffer(3)]],                                      \
      device bfloat* y [[buffer(4)]],                                              \
      device float* partials [[buffer(5)]],                                        \
      constant Qwen4Tiled64LinearParams& p [[buffer(6)]],                          \
      uint3 group [[threadgroup_position_in_grid]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]]) {                                   \
    threadgroup float parts[kT64ColSplits][kT64SimdTileRows][32];                  \
    q4_t64_mat_simd_impl<Ep>(                                                      \
        x, plane0, meta, aux, y, partials, p, parts, group, sg, lane);             \
  }

QWEN4_T64_SIMD_KERNEL(qwen4_tiled64_q8_mat_simd_bf16, QWEN4_TILED64_EP_NONE)
QWEN4_T64_SIMD_KERNEL(qwen4_tiled64_q8_mat_simd_silu_div4, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_SIMD_KERNEL(qwen4_tiled64_q8_mat_simd_swiglu, QWEN4_TILED64_EP_SWIGLU)
#undef QWEN4_T64_SIMD_KERNEL

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_tiled64_q8_mat_simd_hcmix(
    const device bfloat* x [[buffer(0)]],
    const device uchar* plane0 [[buffer(1)]],
    const device half* meta [[buffer(2)]],
    const device bfloat* aux [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float parts[kT64ColSplits][kT64SimdTileRows][32];
  q4_t64_mat_simd_hcmix_impl(x, plane0, meta, aux, y, p, parts, group, sg, lane);
}

// Deterministic ascending split-K reducer with fused epilogue (0, 1, 2).
// Grid: (ceil(M * N / 256), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_tiled64_split_reduce(
    const device float* partials [[buffer(0)]],
    const device bfloat* aux [[buffer(1)]],
    device bfloat* y [[buffer(2)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.M) * ulong(p.N);
  const ulong idx = ulong(gid);
  if (idx >= total) {
    return;
  }
  float acc = 0.0f;
  for (uint s = 0u; s < p.splits; ++s) {
    acc += partials[ulong(s) * total + idx];
  }
  if (p.epilogue == QWEN4_TILED64_EP_SILU_DIV4) {
    y[idx] = q4_t64_silu_div4_bf16(acc);
  } else if (p.epilogue == QWEN4_TILED64_EP_SWIGLU) {
    y[idx] = q4_t64_swiglu_bf16(aux[idx], acc);
  } else {
    y[idx] = bfloat(acc);
  }
}

// ============================================================================
// Metal 4.0 NAX Kernels (Apple10+ / M5+)
// ============================================================================
#if __METAL_VERSION__ >= 400

// Regime 2A: Splash Register-Dequant Matrix Tile (M = 3..=64, and BF16 M > 64 fallback).
#define QWEN4_T64_MAT_NAX_KERNEL(Name, Frags, Ep)                                  \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                    \
      const device bfloat* x [[buffer(0)]],                                        \
      const device uchar* plane0 [[buffer(1)]],                                    \
      const device half* meta [[buffer(2)]],                                       \
      const device bfloat* aux [[buffer(3)]],                                      \
      device bfloat* y [[buffer(4)]],                                              \
      device float* partials [[buffer(5)]],                                        \
      constant Qwen4Tiled64LinearParams& p [[buffer(6)]],                          \
      uint3 group [[threadgroup_position_in_grid]],                                \
      uint sg [[simdgroup_index_in_threadgroup]],                                  \
      uint lane [[thread_index_in_simdgroup]]) {                                   \
    threadgroup float parts[kT64ColSplits][kT64MatFragRows][kT64ColCols];          \
    threadgroup bfloat mix_tg[(Ep) == QWEN4_TILED64_EP_HCMIX                       \
                                  ? (uint(Frags) * kT64MatOutputs * kT64ColThreads)\
                                  : 1u];                                           \
    q4_t64_mat_nax_impl<Frags, Ep>(                                                \
        x, plane0, meta, aux, y, partials, p, parts, mix_tg, group, sg, lane);     \
  }

#define QWEN4_T64_MAT_NAX_ROW_GROUP(Frags, R)                                      \
  QWEN4_T64_MAT_NAX_KERNEL(qwen4_tiled64_q8_mat_nax_bf16_m##R, Frags, QWEN4_TILED64_EP_NONE) \
  QWEN4_T64_MAT_NAX_KERNEL(qwen4_tiled64_q8_mat_nax_silu_div4_m##R, Frags, QWEN4_TILED64_EP_SILU_DIV4) \
  QWEN4_T64_MAT_NAX_KERNEL(qwen4_tiled64_q8_mat_nax_swiglu_m##R, Frags, QWEN4_TILED64_EP_SWIGLU) \
  QWEN4_T64_MAT_NAX_KERNEL(qwen4_tiled64_q8_mat_nax_hcmix_m##R, Frags, QWEN4_TILED64_EP_HCMIX)

QWEN4_T64_MAT_NAX_ROW_GROUP(1, 16)
QWEN4_T64_MAT_NAX_ROW_GROUP(2, 32)
QWEN4_T64_MAT_NAX_ROW_GROUP(3, 48)
QWEN4_T64_MAT_NAX_ROW_GROUP(4, 64)
#undef QWEN4_T64_MAT_NAX_ROW_GROUP
#undef QWEN4_T64_MAT_NAX_KERNEL

// Regime 3: Splash INT8-Act Prefill GEMM (M > 64, 0 TG mem, 0 barriers, walk-16 L2).
#define QWEN4_T64_PREFILL_INT8_KERNEL(Name, Ep)                                    \
  [[kernel, max_total_threads_per_threadgroup(64)]] void Name(                     \
      const device int8_t* xq [[buffer(0)]],                                       \
      const device float* x_sa [[buffer(1)]],                                      \
      const device uchar* plane0 [[buffer(2)]],                                    \
      const device half* meta [[buffer(3)]],                                       \
      device bfloat* y [[buffer(4)]],                                              \
      const device bfloat* aux [[buffer(5)]],                                      \
      constant Qwen4Tiled64LinearParams& p [[buffer(6)]],                          \
      uint2 group [[threadgroup_position_in_grid]],                                \
      ushort lane [[thread_index_in_simdgroup]],                                   \
      ushort sg [[simdgroup_index_in_threadgroup]]) {                              \
    q4_t64_prefill_int8_nax_impl<Ep>(                                              \
        xq, x_sa, plane0, meta, y, aux, p, group, lane, sg);                       \
  }

QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16, QWEN4_TILED64_EP_NONE)
QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16_silu_div4, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16_swiglu, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16_hcmix, QWEN4_TILED64_EP_HCMIX)
#undef QWEN4_T64_PREFILL_INT8_KERNEL

#endif  // __METAL_VERSION__ >= 400
