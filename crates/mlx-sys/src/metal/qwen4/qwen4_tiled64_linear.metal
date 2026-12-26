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
constant constexpr uint kT64ColCols16 = 16u;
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

inline bfloat q4_t64_bias_bf16(float v, bfloat bias) {
  return bfloat(v + float(bias));
}

inline bfloat q4_t64_gelu_approx_bf16(float x) {
  const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
  return bfloat(0.5f * x * (1.0f + metal::precise::tanh(inner)));
}

inline bfloat q4_t64_bias_gelu_approx_bf16(float v, bfloat bias) {
  return q4_t64_gelu_approx_bf16(v + float(bias));
}
#pragma clang fp contract(fast)

// Fast FP32 SiLU SwiGLU epilogue (single BF16 cast, avoids precise::exp/divide + 7 BF16 round-trips).
inline bfloat q4_t64_swiglu_bf16(bfloat gate, float up) {
  const float g = float(gate);
  return bfloat((g / (1.0f + metal::fast::exp2(-g * 1.4426950408889634f))) * up);
}

template <uint Ep>
struct Q4T64ScalarEp;

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_NONE> {
  static inline bfloat apply(float v, const device bfloat*, ulong, uint) {
    return bfloat(v);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_SILU_DIV4> {
  static inline bfloat apply(float v, const device bfloat*, ulong, uint) {
    return q4_t64_silu_div4_bf16(v);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_SWIGLU> {
  static inline bfloat apply(float v, const device bfloat* aux, ulong idx, uint) {
    return q4_t64_swiglu_bf16(aux[idx], v);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_BIAS> {
  static inline bfloat apply(float v, const device bfloat* aux, ulong, uint col) {
    return q4_t64_bias_bf16(v, aux[col]);
  }
};

template <>
struct Q4T64ScalarEp<QWEN4_TILED64_EP_BIAS_GELU_APPROX> {
  static inline bfloat apply(float v, const device bfloat* aux, ulong, uint col) {
    return q4_t64_bias_gelu_approx_bf16(v, aux[col]);
  }
};

template <uint Ep>
inline bfloat q4_t64_apply_epilogue(float v, const device bfloat* aux, ulong idx, uint col) {
  return Q4T64ScalarEp<Ep>::apply(v, aux, idx, col);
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
      y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col);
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
    threadgroup float (*parts)[2][Rows][32],
    uint2 group,
    uint sg,
    uint lane) {
  // 8 SGs = 4 streams x 2 K-splits: identical K-partition & reduction order to
  // `q4_t64_col16_m1_hcmix_impl` (guaranteed 0-ULP bit-exact on row 0 across M=1 vs M=2!).
  const uint K = p.K;
  const uint N = p.N;
  const uint H = N >> 2u;
  const uint G = K >> 5u;
  const uint d = group.x * kT64ColCols + lane;
  if (d >= H) {
    return;
  }

  const uint s = sg >> 1u;
  const uint ks = sg & 1u;
  const uint first = (ks * G) / 2u;
  const uint last = ((ks + 1u) * G) / 2u;

  const uint h_tiles = H >> 6u;
  const ulong s_base =
      (ulong(s) * ulong(h_tiles) + ulong(d >> 6u)) * ulong(G) * 64ul + ulong(d & 63u);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + s_base * 2ul;
  const device half* m_base = meta + s_base;

  float sums[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    sums[r] = 0.0f;
  }

  if (first < last) {
    uint4 wa = p0_base[ulong(first) * 128ul];
    uint4 wb = p0_base[ulong(first) * 128ul + 1ul];
    half md = m_base[ulong(first) * 64ul];
    for (uint g = first; g < last; ++g) {
      const uint4 cur_a = wa;
      const uint4 cur_b = wb;
      const float sc = float(md);
      if (g + 1u < last) {
        const ulong next_off = ulong(g + 1u) * 128ul;
        wa = p0_base[next_off];
        wb = p0_base[next_off + 1ul];
        md = m_base[ulong(g + 1u) * 64ul];
      }
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        const device uint4* xr =
            reinterpret_cast<const device uint4*>(x + ulong(r) * ulong(K) + ulong(g) * 32ul);
        sums[r] = fma(sc, q4_t64_dot32_packed(cur_a, cur_b, xr), sums[r]);
      }
    }
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    parts[s][ks][r][lane] = sums[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (ks == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      const float sum = parts[s][0][r][lane] + parts[s][1][r][lane];
      const bfloat sg_v = q4_t64_sigmoid_bf16(bfloat(sum));
      const bfloat n_v = aux[ulong(r) * ulong(N) + ulong(s) * ulong(H) + ulong(d)];
      parts[s][0][r][lane] = float(bfloat(sg_v * n_v));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u) {
    return;
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    bfloat total = bfloat(bfloat(parts[0][0][r][lane]) + bfloat(parts[1][0][r][lane]));
    total = bfloat(total + bfloat(parts[2][0][r][lane]));
    total = bfloat(total + bfloat(parts[3][0][r][lane]));
    y[ulong(r) * ulong(H) + ulong(d)] = bfloat(total * bfloat(0.25f));
  }
}

// 16-cols/TG occupancy variant for M = 1 (`TG = 128`, 4 SGs x 2 K-splits/SG = 8 K-splits).
// Preserves the exact 8-way K-partition & ascending reduction order of `q4_t64_col_impl`
// -> 0-ULP bit-identical to 32-cols/TG while doubling TG count (e.g. N=2048 -> 128 TGs).
template <uint Ep>
inline void q4_t64_col16_m1_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64ColCols16],
    uint2 group,
    uint sg,
    uint lane) {
  const uint K = p.K;
  const uint N = p.N;
  const uint G = K >> 5u;
  const uint col_local = lane & 15u;
  const uint sub = lane >> 4u;
  const uint k_id = sg * 2u + sub;  // 0..7
  const uint col = group.x * kT64ColCols16 + col_local;
  const uint split = group.y;
  if (col >= N || split >= p.splits) {
    return;
  }

  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint first = begin + (k_id * (end - begin)) / kT64ColSplits;
  const uint last = begin + ((k_id + 1u) * (end - begin)) / kT64ColSplits;

  float sums[1];
  q4_t64_col_dot<1>(x, K, plane0, meta, col, first, last, sums);

  parts[k_id][col_local] = sums[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u || sub != 0u) {
    return;
  }

  float total = 0.0f;
#pragma unroll
  for (uint s = 0u; s < kT64ColSplits; ++s) {
    total += parts[s][col_local];
  }
  if (p.splits > 1u) {
    partials[ulong(split) * ulong(N) + ulong(col)] = total;
  } else {
    y[ulong(col)] = q4_t64_apply_epilogue<Ep>(total, aux, ulong(col), col);
  }
}

inline void q4_t64_col16_m1_hcmix_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup bfloat (*prod)[kT64ColCols16],
    uint2 group,
    uint sg,
    uint lane) {
  // 4 SGs = 1 SG per stream, sub = {0, 1} splits G in 2 -> zero K-reduce TG mem,
  // 128 B TG prod buffer, 1 single barrier, 0-ULP bit-exact with `q4_t64_col_hcmix_impl`.
  const uint K = p.K;
  const uint N = p.N;
  const uint H = N >> 2u;
  const uint G = K >> 5u;
  const uint col_local = lane & 15u;
  const uint sub = lane >> 4u;
  const uint d = group.x * kT64ColCols16 + col_local;
  if (d >= H) {
    return;
  }

  const uint s = sg;
  const uint first = (sub * G) / 2u;
  const uint last = ((sub + 1u) * G) / 2u;

  const uint h_tiles = H >> 6u;
  const ulong s_base =
      (ulong(s) * ulong(h_tiles) + ulong(d >> 6u)) * ulong(G) * 64ul + ulong(d & 63u);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + s_base * 2ul;
  const device half* m_base = meta + s_base;

  float acc = 0.0f;
  if (first < last) {
    uint4 wa = p0_base[ulong(first) * 128ul];
    uint4 wb = p0_base[ulong(first) * 128ul + 1ul];
    half md = m_base[ulong(first) * 64ul];
    for (uint g = first; g < last; ++g) {
      const uint4 cur_a = wa;
      const uint4 cur_b = wb;
      const float sc = float(md);
      if (g + 1u < last) {
        const ulong next_off = ulong(g + 1u) * 128ul;
        wa = p0_base[next_off];
        wb = p0_base[next_off + 1ul];
        md = m_base[ulong(g + 1u) * 64ul];
      }
      const device uint4* xr =
          reinterpret_cast<const device uint4*>(x + ulong(g) * 32ul);
      acc = fma(sc, q4_t64_dot32_packed(cur_a, cur_b, xr), acc);
    }
  }

  const float other = simd_shuffle_xor(acc, 16u);
  if (sub == 0u) {
    const bfloat n_v = aux[ulong(s) * ulong(H) + ulong(d)];
    prod[s][col_local] = bfloat(q4_t64_sigmoid_bf16(bfloat(acc + other)) * n_v);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0u || sub != 0u) {
    return;
  }

  bfloat total = bfloat(prod[0][col_local] + prod[1][col_local]);
  total = bfloat(total + prod[2][col_local]);
  total = bfloat(total + prod[3][col_local]);
  y[ulong(d)] = bfloat(total * bfloat(0.25f));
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
    y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col);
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
constant constexpr uint kT64I8BM64 = 64u;
constant constexpr uint kT64I8BN = 64u;
constant constexpr uint kT64I8Walk = 16u;
constant constexpr uint kT64I8Walk64 = 32u;

// Lane's (col, row) in matmul2d(16, 32, 16) simdgroup layouts (identical for half and int8).
// coord.x in {0, 4, 8, 12}, coord.y in {0..7}.
inline ushort2 q4_t64_coord(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Walk-W L2 tile schedule: W consecutive threadgroups along grid.x process
// up to W row tiles of the same 64-column weight tile.
template <uint Walk>
inline uint2 q4_t64_walk_w(uint at, uint2 grid) {
  const uint block = at / (Walk * grid.x);
  const uint height = min(Walk, grid.y - block * Walk);
  const uint i = at - block * Walk * grid.x;
  return uint2(i / height, block * Walk + i % height);
}

inline uint2 q4_t64_walk(uint at, uint2 grid) {
  return q4_t64_walk_w<kT64I8Walk>(at, grid);
}

// Fast-path matmul2d(8, 32, 16) for single-fragment M <= 8 dense projections:
// halves NAX compute and eliminates hardware dextents bounds checks at M == 8.
template <uint Ep>
inline void q4_t64_mat_nax_m8_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64MatFragRows][kT64ColCols],
    uint row0,
    uint col0,
    uint split,
    uint live,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint N = p.N;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint tid = sg * 32u + lane;
  const ushort2 coord = q4_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;

  constexpr auto desc = matmul2d_descriptor(
      8, kT64ColCols, kT64MatStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat* x_rows = const_cast<device bfloat*>(x + ulong(row0) * ulong(K));
  const array<int, 2> x_strides{1, int(K)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice_proto = tensor(x_rows, extents<int, kT64MatStep, 8>(), x_strides);
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
  const device half* cm = meta + base_rec;
  const bool full = (live == 8u);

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
    if (full) {
      auto a = tensor(x_rows + ulong(g * 32u), extents<int, kT64MatStep, 8>(), x_strides);
      op.run(a, first, sums);
      auto b = tensor(
          x_rows + ulong(g * 32u + kT64MatStep), extents<int, kT64MatStep, 8>(), x_strides);
      op.run(b, second, sums);
    } else {
      auto a = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u), dextents<int, 2>{int(kT64MatStep), int(live)}, x_strides);
      op.run(a, first, sums);
      auto b = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u + kT64MatStep),
          dextents<int, 2>{int(kT64MatStep), int(live)},
          x_strides);
      op.run(b, second, sums);
    }
  }

#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    if (!sums.is_valid_element(e)) {
      continue;
    }
    const auto idx = sums.get_multidimensional_index(e);
    const uint lr = uint(idx[1]);
    const uint lc = uint(idx[0]);
    if (lr < live) {
      parts[sg][lr][lc] = float(sums[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lr = tid >> 5u;
  const uint lc = tid & 31u;
  if (lr >= live) {
    return;
  }
  float total = 0.0f;
#pragma unroll
  for (uint s = 0u; s < kT64ColSplits; ++s) {
    total += parts[s][lr][lc];
  }
  const uint r = row0 + lr;
  if (p.splits > 1u) {
    partials[(ulong(split) * ulong(M) + ulong(r)) * ulong(N) + ulong(col0 + lc)] = total;
  } else {
    const ulong at = ulong(r) * ulong(N) + ulong(col0 + lc);
    y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col0 + lc);
  }
}

// Fast-path 1-barrier NAX hcmix for M <= 16: 8 SGs = 4 streams x 2 K-splits!
// Eliminates 7 of 8 threadgroup barriers, halves NAX compute at M <= 8, and
// overlaps all 4 aux stream loads in the epilogue.
template <ushort FragRows>
inline void q4_t64_mat_nax_hcmix_fast_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64MatFragRows][kT64ColCols],
    uint row0,
    uint col0,
    uint live,
    uint sg,
    uint lane) {
  const uint N = p.N;
  const uint H = N >> 2u;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint s = sg >> 1u;
  const uint ks = sg & 1u;
  const uint tid = sg * 32u + lane;
  const ushort2 coord = q4_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;

  constexpr auto desc = matmul2d_descriptor(
      FragRows, kT64ColCols, kT64MatStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat* x_rows = const_cast<device bfloat*>(x + ulong(row0) * ulong(K));
  const array<int, 2> x_strides{1, int(K)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice_proto = tensor(x_rows, extents<int, kT64MatStep, FragRows>(), x_strides);
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const uint w_col0 = s * H + col0;
  const uint plane_tile = w_col0 >> 6u;
  const uint plane_row = (w_col0 & 63u) + uint(coord.y);
  const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
  const device half* cm = meta + base_rec;
  const bool full = (live == uint(FragRows));

  for (uint g = ks; g < G; g += 2u) {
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
    if (full) {
      auto a = tensor(x_rows + ulong(g * 32u), extents<int, kT64MatStep, FragRows>(), x_strides);
      op.run(a, first, sums);
      auto b = tensor(
          x_rows + ulong(g * 32u + kT64MatStep),
          extents<int, kT64MatStep, FragRows>(),
          x_strides);
      op.run(b, second, sums);
    } else {
      auto a = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u), dextents<int, 2>{int(kT64MatStep), int(live)}, x_strides);
      op.run(a, first, sums);
      auto b = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u + kT64MatStep),
          dextents<int, 2>{int(kT64MatStep), int(live)},
          x_strides);
      op.run(b, second, sums);
    }
  }

#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    if (!sums.is_valid_element(e)) {
      continue;
    }
    const auto idx = sums.get_multidimensional_index(e);
    const uint lr = uint(idx[1]);
    const uint lc = uint(idx[0]);
    if (lr < live) {
      parts[sg][lr][lc] = float(sums[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kTotalOut = uint(FragRows) * kT64ColCols;
  for (uint idx = tid; idx < kTotalOut; idx += kT64ColThreads) {
    const uint lr = idx >> 5u;
    const uint lc = idx & 31u;
    if (lr >= live) {
      continue;
    }
    const uint r = row0 + lr;
    const ulong base_aux = ulong(r) * ulong(N) + ulong(col0 + lc);
    const bfloat n0 = aux[base_aux];
    const bfloat n1 = aux[base_aux + ulong(H)];
    const bfloat n2 = aux[base_aux + ulong(2u * H)];
    const bfloat n3 = aux[base_aux + ulong(3u * H)];
    const float s0 = parts[0][lr][lc] + parts[1][lr][lc];
    const float s1 = parts[2][lr][lc] + parts[3][lr][lc];
    const float s2 = parts[4][lr][lc] + parts[5][lr][lc];
    const float s3 = parts[6][lr][lc] + parts[7][lr][lc];
    bfloat acc = bfloat(q4_t64_sigmoid_bf16(bfloat(s0)) * n0);
    acc = bfloat(acc + bfloat(q4_t64_sigmoid_bf16(bfloat(s1)) * n1));
    acc = bfloat(acc + bfloat(q4_t64_sigmoid_bf16(bfloat(s2)) * n2));
    acc = bfloat(acc + bfloat(q4_t64_sigmoid_bf16(bfloat(s3)) * n3));
    y[ulong(r) * ulong(H) + ulong(col0 + lc)] = bfloat(acc * bfloat(0.25f));
  }
}

// Fast-path 16+8 NAX tile for M = 17..=24 (non-hcmix): reads weights ONCE across
// rows 0..15 (`matmul2d(16,32,16)`) and rows 16..M-1 (`matmul2d(8,32,16)`), saving
// 25% accumulator registers, halving tail NAX compute, and using exact 16 KiB TG mem.
template <uint Ep>
inline void q4_t64_mat_nax_m24_impl(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* aux,
    device bfloat* y,
    device float* partials,
    constant Qwen4Tiled64LinearParams& p,
    threadgroup float (*parts)[kT64MatFragRows][kT64ColCols],
    uint3 group,
    uint sg,
    uint lane) {
  static_assert(Ep != QWEN4_TILED64_EP_HCMIX, "hcmix uses m16 grid.z tiling");
  const uint M = p.M;
  const uint N = p.N;
  const uint K = p.K;
  const uint G = K >> 5u;
  constexpr uint kGroupRows = 24u;
  const uint row0 = group.z * kGroupRows;
  const uint split = group.y;
  const uint col0 = group.x * kT64ColCols;
  if (row0 >= M || split >= p.splits || col0 >= N) {
    return;
  }

  const uint live = min(kGroupRows, M - row0);
  const uint live_lo = min(live, uint(kT64MatFragRows));
  const bool has_hi = (live > uint(kT64MatFragRows));
  const uint live_hi = has_hi ? (live - uint(kT64MatFragRows)) : 0u;
  const bool full_lo = (live_lo == uint(kT64MatFragRows));
  const bool full_hi = (live_hi == 8u);

  const uint begin = (split * G) / p.splits;
  const uint end = ((split + 1u) * G) / p.splits;
  const uint tid = sg * 32u + lane;
  const ushort2 coord = q4_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;

  constexpr auto desc16 = matmul2d_descriptor(
      kT64MatFragRows,
      kT64ColCols,
      kT64MatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc8 = matmul2d_descriptor(
      8,
      kT64ColCols,
      kT64MatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc16, execution_simdgroup> op16;
  matmul2d<desc8, execution_simdgroup> op8;

  device bfloat* x_rows0 = const_cast<device bfloat*>(x + ulong(row0) * ulong(K));
  device bfloat* x_rows1 = x_rows0 + ulong(kT64MatFragRows) * ulong(K);
  const array<int, 2> x_strides{1, int(K)};

  auto first = op16.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op16.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto first8 = op8.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second8 = op8.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto proto16 = tensor(x_rows0, extents<int, kT64MatStep, kT64MatFragRows>(), x_strides);
  auto proto8 = tensor(x_rows1, extents<int, kT64MatStep, 8>(), x_strides);
  auto s0 = op16.template get_destination_cooperative_tensor<
      decltype(proto16), decltype(first), float>();
  auto s1 = op8.template get_destination_cooperative_tensor<
      decltype(proto8), decltype(first8), float>();
#pragma unroll
  for (ushort e = 0; e < s0.get_capacity(); ++e) {
    s0[e] = 0.0f;
  }
#pragma unroll
  for (ushort e = 0; e < s1.get_capacity(); ++e) {
    s1[e] = 0.0f;
  }

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
  const device half* cm = meta + base_rec;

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
        first8[4u * j + i] = lo[i];
        second8[4u * j + i] = hi[i];
      }
    }
    const ulong in0 = ulong(g * 32u);
    const ulong in1 = in0 + ulong(kT64MatStep);
    if (full_lo) {
      auto a0 = tensor(x_rows0 + in0, extents<int, kT64MatStep, kT64MatFragRows>(), x_strides);
      op16.run(a0, first, s0);
      auto b0 = tensor(x_rows0 + in1, extents<int, kT64MatStep, kT64MatFragRows>(), x_strides);
      op16.run(b0, second, s0);
    } else {
      auto a0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows0 + in0, dextents<int, 2>{int(kT64MatStep), int(live_lo)}, x_strides);
      op16.run(a0, first, s0);
      auto b0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows0 + in1, dextents<int, 2>{int(kT64MatStep), int(live_lo)}, x_strides);
      op16.run(b0, second, s0);
    }
    if (has_hi) {
      if (full_hi) {
        auto a1 = tensor(x_rows1 + in0, extents<int, kT64MatStep, 8>(), x_strides);
        op8.run(a1, first8, s1);
        auto b1 = tensor(x_rows1 + in1, extents<int, kT64MatStep, 8>(), x_strides);
        op8.run(b1, second8, s1);
      } else {
        auto a1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            x_rows1 + in0, dextents<int, 2>{int(kT64MatStep), int(live_hi)}, x_strides);
        op8.run(a1, first8, s1);
        auto b1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            x_rows1 + in1, dextents<int, 2>{int(kT64MatStep), int(live_hi)}, x_strides);
        op8.run(b1, second8, s1);
      }
    }
  }

  // Fold s0 (rows 0..live_lo-1): no barrier needed before first write into parts.
#pragma unroll
  for (ushort e = 0; e < 16; ++e) {
    const uint lr = uint(coord.y) + 8u * ((uint(e) >> 2u) & 1u);
    const uint lc = uint(coord.x) + 16u * (uint(e) >> 3u) + (uint(e) & 3u);
    if (lr < live_lo) {
      parts[sg][lr][lc] = float(s0[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (uint o = 0u; o < kT64MatOutputs; ++o) {
    const uint idx = tid + o * kT64ColThreads;
    const uint lr = idx >> 5u;
    const uint lc = idx & 31u;
    if (lr >= live_lo) {
      continue;
    }
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < kT64ColSplits; ++s) {
      total += parts[s][lr][lc];
    }
    const uint r = row0 + lr;
    if (p.splits > 1u) {
      partials[(ulong(split) * ulong(M) + ulong(r)) * ulong(N) + ulong(col0 + lc)] = total;
    } else {
      const ulong at = ulong(r) * ulong(N) + ulong(col0 + lc);
      y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col0 + lc);
    }
  }

  if (!has_hi) {
    return;
  }

  // Fold s1 (rows 16..16+live_hi-1, <= 8 rows): 1 output per thread, 2 barriers.
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (ushort e = 0; e < s1.get_capacity(); ++e) {
    if (!s1.is_valid_element(e)) {
      continue;
    }
    const auto idx = s1.get_multidimensional_index(e);
    const uint lr = uint(idx[1]);
    const uint lc = uint(idx[0]);
    if (lr < live_hi) {
      parts[sg][lr][lc] = float(s1[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint lr = tid >> 5u;
  const uint lc = tid & 31u;
  if (lr >= live_hi) {
    return;
  }
  float total = 0.0f;
#pragma unroll
  for (uint s = 0u; s < kT64ColSplits; ++s) {
    total += parts[s][lr][lc];
  }
  const uint r = row0 + uint(kT64MatFragRows) + lr;
  if (p.splits > 1u) {
    partials[(ulong(split) * ulong(M) + ulong(r)) * ulong(N) + ulong(col0 + lc)] = total;
  } else {
    const ulong at = ulong(r) * ulong(N) + ulong(col0 + lc);
    y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col0 + lc);
  }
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
  if constexpr (Fragments == 1 && kHcMix) {
    if (live <= 8u) {
      q4_t64_mat_nax_hcmix_fast_impl<8>(
          x, plane0, meta, aux, y, p, parts, row0, col0, live, sg, lane);
    } else {
      q4_t64_mat_nax_hcmix_fast_impl<16>(
          x, plane0, meta, aux, y, p, parts, row0, col0, live, sg, lane);
    }
    return;
  }
  if constexpr (Fragments == 1 && !kHcMix) {
    if (live <= 8u) {
      q4_t64_mat_nax_m8_impl<Ep>(
          x, plane0, meta, aux, y, partials, p, parts, row0, col0, split, live, sg, lane);
      return;
    }
  }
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
      if (stream > 0u || fi > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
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
          y[at] = q4_t64_apply_epilogue<Ep>(total, aux, at, col0 + lc);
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
    uint col,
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
  } else if constexpr (Ep == QWEN4_TILED64_EP_SWIGLU) {
    const bfloat4 g4 = *reinterpret_cast<const device bfloat4*>(aux + o0);
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_t64_swiglu_bf16(g4.x, v0),
        q4_t64_swiglu_bf16(g4.y, v1),
        q4_t64_swiglu_bf16(g4.z, v2),
        q4_t64_swiglu_bf16(g4.w, v3));
  } else if constexpr (Ep == QWEN4_TILED64_EP_BIAS) {
    const bfloat4 b4 = *reinterpret_cast<const device bfloat4*>(aux + ulong(col));
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_t64_bias_bf16(v0, b4.x),
        q4_t64_bias_bf16(v1, b4.y),
        q4_t64_bias_bf16(v2, b4.z),
        q4_t64_bias_bf16(v3, b4.w));
  } else {
    static_assert(Ep == QWEN4_TILED64_EP_BIAS_GELU_APPROX, "unsupported quad epilogue");
    const bfloat4 b4 = *reinterpret_cast<const device bfloat4*>(aux + ulong(col));
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_t64_bias_gelu_approx_bf16(v0, b4.x),
        q4_t64_bias_gelu_approx_bf16(v1, b4.y),
        q4_t64_bias_gelu_approx_bf16(v2, b4.z),
        q4_t64_bias_gelu_approx_bf16(v3, b4.w));
  }
}

// Fast NaN-free FP32 reciprocal sigmoid for prefill `hc_up (hcmix)` epilogue
// (exhaustively verified over all 65,536 BF16 values + -1e38/+1e38/+-inf/NaN:
// max err 9e-8 vs exact FP64 sigmoid, 0 spurious NaNs, NaN propagates cleanly).
__attribute__((always_inline)) inline float q4_t64_fast_sigmoid_f32(float x) {
  return metal::fast::divide(1.0f, 1.0f + metal::fast::exp2(-x * M_LOG2E_F));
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
            const float4 af = float4(*reinterpret_cast<const device bfloat4*>(aux + a_off));
            mix_acc[i][eb + 0u] = bfloat(
                fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 0u]), af.x, float(mix_acc[i][eb + 0u])));
            mix_acc[i][eb + 1u] = bfloat(
                fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 1u]), af.y, float(mix_acc[i][eb + 1u])));
            mix_acc[i][eb + 2u] = bfloat(
                fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 2u]), af.z, float(mix_acc[i][eb + 2u])));
            mix_acc[i][eb + 3u] = bfloat(
                fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 3u]), af.w, float(mix_acc[i][eb + 3u])));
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
            const uint col = n_run + hh * 16u;
            const ulong o0 = ulong(m) * ulong(N) + ulong(col);
            q4_t64_i8_store_quad<Ep>(
                y,
                aux,
                o0,
                col,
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
              bfloat(float(mix_acc[i][eb + 0u]) * 0.25f),
              bfloat(float(mix_acc[i][eb + 1u]) * 0.25f),
              bfloat(float(mix_acc[i][eb + 2u]) * 0.25f),
              bfloat(float(mix_acc[i][eb + 3u]) * 0.25f));
        }
      }
    }
  }
}

// Fused LoRA Up accumulation: cf[i][e] += (lora_h[row_base+i*16.., 0..R] @ lora_up[col_base..+32, 0..R]^T)[e].
// Runs after the INT8 K-loop finishes (when `acc`, `ct_a`, `ct_b` are dead) with zero TG mem & zero barriers.
// Exact 1-to-1 coordinate match: `q4_t64_coord(lane)` == `matmul2d(16, 32, K)` cooperative destination layout
// (`e = hh*8 + r*4 + c`).
//
// Uses a single `16x32x32` BF16 cooperative-tensor NAX descriptor looped sequentially over the two 16-row
// halves so only ONE 16-element `acc` lives at a time (never dual `acc0`/`acc1`), covering all ranks `R`
// (2 NAX ops/half for R=64, 1 for R<=32, exact tail handling via `dextents` / `extents<dynamic_extent, 32>`)
// with minimal AGX17 register footprint (101 regs, 0 B spill) and 2.8x smaller code size.
__attribute__((always_inline)) inline void q4_t64_bm64_add_lora(
    const device bfloat* lora_h,
    const device bfloat* lora_up,
    uint row_base,
    uint col_base,
    uint rows,
    uint R,
    uint h_ld,
    thread float (&cf)[kT64I8RowFrags][kT64I8Elements]) {
  if (R == 0u || rows == 0u) {
    return;
  }

  constexpr auto d = matmul2d_descriptor(
      16,
      32,
      32,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d, execution_simdgroup> op;

  device bfloat* h_sg = const_cast<device bfloat*>(lora_h) + ulong(row_base) * ulong(h_ld);
  device bfloat* u_sg = const_cast<device bfloat*>(lora_up) + ulong(col_base) * ulong(R);
  const array<int, 2> h_strides{1, int(h_ld)};
  const array<int, 2> u_strides{1, int(R)};

  for (uint ih = 0u; ih < kT64I8RowFrags; ++ih) {
    const uint off_r = ih * kT64I8FragM;
    if (off_r >= rows) {
      break;
    }
    const uint r_i = min(kT64I8FragM, rows - off_r);
    device bfloat* h_half = h_sg + ulong(off_r) * ulong(h_ld);

    auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    auto ct_b = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(ct_a), decltype(ct_b), float>();
#pragma unroll
    for (uint e = 0u; e < kT64I8Elements; ++e) {
      acc[e] = 0.0f;
    }

    for (uint k = 0u; k < R; k += 32u) {
      const uint k_len = min(32u, R - k);
      auto tA = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          h_half + k, dextents<int, 2>{int(k_len), int(r_i)}, h_strides);
      auto tB = tensor<device bfloat, extents<int, dynamic_extent, 32>, tensor_inline>(
          u_sg + k, extents<int, dynamic_extent, 32>{int(k_len)}, u_strides);
      ct_a.load(tA);
      ct_b.load(tB);
      op.run(ct_a, ct_b, acc);
    }

    if (ih == 0u) {
#pragma unroll
      for (uint e = 0u; e < kT64I8Elements; ++e) {
        cf[0][e] += float(acc[e]);
      }
    } else {
#pragma unroll
      for (uint e = 0u; e < kT64I8Elements; ++e) {
        cf[1][e] += float(acc[e]);
      }
    }
  }
}

// Regime 3B: Splash INT8-Activation NAX Prefill Tile (M >= 64, BM=64, BN=64, BK=64).
// 4 SGs = 128 threads in a 2x2 SG grid: (sg_m in {0,1} x 32 rows) x (sg_n in {0,1} x 32 cols).
// When `!kEmitInt8`: zero threadgroup memory and zero barriers -> per-SG early exit on
// `row_base >= M` is safe even when `M_pad` is padded only to 32.
// When `kEmitInt8`: 512 B TG (`tg_amax[2][2][32]`) + 1 barrier -> all 4 SGs reach the barrier
// (never early-exit on `row_base >= M`), emitting bit-exact Splash INT8 `(out_xq, out_x_sa)`
// (plus optional BF16 `y` when `QWEN4_T64_FLAG_EMIT_BF16` is set).
template <uint Ep, bool kHasLora = false, bool kEmitInt8 = false>
__attribute__((always_inline)) inline void q4_t64_prefill_int8_nax_bm64_impl(
    const device int8_t* xq,
    const device float* x_sa,
    const device uchar* plane0,
    const device half* meta,
    device bfloat* y,
    const device bfloat* aux,
    constant Qwen4Tiled64LinearParams& p,
    uint2 group,
    ushort lane,
    ushort sg,
    const device bfloat* lora_h = nullptr,
    const device bfloat* lora_up = nullptr,
    device int8_t* out_xq = nullptr,
    device float* out_x_sa = nullptr,
    threadgroup float (*tg_amax)[2][32] = nullptr) {
  constexpr bool kHcMix = (Ep == QWEN4_TILED64_EP_HCMIX);
  static_assert(
      !(kHcMix && (kHasLora || kEmitInt8)),
      "hcmix cannot be combined with LoRA or i8out");
  const uint M = p.M;
  const uint M_pad = p.M_pad;
  const uint N = p.N;
  const uint H = kHcMix ? (N >> 2u) : N;
  const uint K = p.K;

  const uint col_tiles = H / kT64I8BN;
  const uint row_tiles = (M + kT64I8BM64 - 1u) / kT64I8BM64;
  const uint at = group.y * kT64I8Walk64 + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint2 tile = q4_t64_walk_w<kT64I8Walk64>(at, uint2(col_tiles, row_tiles));
  const uint sg_m = uint(sg) >> 1u;  // 0 -> rows +0..+31, 1 -> rows +32..+63
  const uint sg_n = uint(sg) & 1u;   // 0 -> cols +0..+31, 1 -> cols +32..+63
  const uint row_base = tile.y * kT64I8BM64 + sg_m * kT64I8BM;

  if constexpr (!kEmitInt8) {
    if (row_base >= M) {
      // Zero barriers in this kernel: safe per-SG early exit; when row_base < M,
      // row_base is a multiple of 32 and M_pad >= ceil(M/32)*32 => row_base + 32 <= M_pad.
      return;
    }
  }
  const bool sg_has_rows = kEmitInt8 ? (row_base < M) : true;

  const uint col_local = sg_n * kT64I8FragN;
  const ushort2 coord = q4_t64_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kT64I8BN + n_run_local;

  const uint groups64 = K >> 6u;
  const uint G = K >> 5u;
  const device int8_t* x_base = xq + ulong(m_base) * ulong(K) + ulong(cx * 4u);
  const ulong x_s8 = ulong(8u) * ulong(K);
  const ulong x_s16 = ulong(16u) * ulong(K);
  const uint plane_row_b = col_local + uint(coord.y);

  // Existing non-LoRA / non-i8out path: preserved verbatim with zero overhead.
  if constexpr (!kHasLora && !kEmitInt8) {
    // Single 32x32x32 INT8->INT32 NAX op covers an entire g32 group (4x fewer NAX
    // dispatches than 16x32x16, hitting ~89-91 TFLOPS with 0 TG mem & 0 barriers).
    constexpr auto desc = matmul2d_descriptor(
        32,
        32,
        32,
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroup> op;

    auto ct_a =
        op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b =
        op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op.template get_destination_cooperative_tensor<
        decltype(ct_a), decltype(ct_b), int32_t>();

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
          // Hoist meta loads before B/A loads + 32x32x32 NAX op to hide L1/L2 latency.
          const half4 d0 = *reinterpret_cast<const device half4*>(mq + g32_off);
          const half4 d1 = *reinterpret_cast<const device half4*>(mq + g32_off + 16ul);
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const uint2 wv = *reinterpret_cast<const device uint2*>(
                wq + (g32_off + ulong(q) * 8ul) * 32ul);
            const char4 q0 = as_type<char4>(wv.x);
            const char4 q1 = as_type<char4>(wv.y);
            const uint base = q * 4u;
            ct_b[base + 0u] = q0.x;
            ct_b[base + 1u] = q0.y;
            ct_b[base + 2u] = q0.z;
            ct_b[base + 3u] = q0.w;
            ct_b[16u + base + 0u] = q1.x;
            ct_b[16u + base + 1u] = q1.y;
            ct_b[16u + base + 2u] = q1.z;
            ct_b[16u + base + 3u] = q1.w;
          }

          const device int8_t* xp0 = x_base + ulong(g32) * 32ul;
          const device int8_t* xp1 = xp0 + x_s16;
          const char4 a00 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0));
          const char4 a01 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8));
          const char4 a02 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + 16ul));
          const char4 a03 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8 + 16ul));
          const char4 a10 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1));
          const char4 a11 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8));
          const char4 a12 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + 16ul));
          const char4 a13 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8 + 16ul));

          ct_a[0] = a00.x;  ct_a[1] = a00.y;  ct_a[2] = a00.z;  ct_a[3] = a00.w;
          ct_a[4] = a01.x;  ct_a[5] = a01.y;  ct_a[6] = a01.z;  ct_a[7] = a01.w;
          ct_a[8] = a02.x;  ct_a[9] = a02.y;  ct_a[10] = a02.z; ct_a[11] = a02.w;
          ct_a[12] = a03.x; ct_a[13] = a03.y; ct_a[14] = a03.z; ct_a[15] = a03.w;
          ct_a[16] = a10.x; ct_a[17] = a10.y; ct_a[18] = a10.z; ct_a[19] = a10.w;
          ct_a[20] = a11.x; ct_a[21] = a11.y; ct_a[22] = a11.z; ct_a[23] = a11.w;
          ct_a[24] = a12.x; ct_a[25] = a12.y; ct_a[26] = a12.z; ct_a[27] = a12.w;
          ct_a[28] = a13.x; ct_a[29] = a13.y; ct_a[30] = a13.z; ct_a[31] = a13.w;

          op.run(ct_a, ct_b, acc);

#pragma unroll
          for (uint e = 0u; e < kT64I8Elements; ++e) {
            const uint r = (e & 7u) >> 2u;
            const float d = float((e >> 3u) ? d1[e & 3u] : d0[e & 3u]);
            cf[0][e] = fma((r ? sa01 : sa00) * d, float(acc[e]), cf[0][e]);
            cf[1][e] = fma((r ? sa11 : sa10) * d, float(acc[16u + e]), cf[1][e]);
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
              const float4 af = float4(*reinterpret_cast<const device bfloat4*>(aux + a_off));
              mix_acc[i][eb + 0u] = bfloat(
                  fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 0u]), af.x, float(mix_acc[i][eb + 0u])));
              mix_acc[i][eb + 1u] = bfloat(
                  fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 1u]), af.y, float(mix_acc[i][eb + 1u])));
              mix_acc[i][eb + 2u] = bfloat(
                  fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 2u]), af.z, float(mix_acc[i][eb + 2u])));
              mix_acc[i][eb + 3u] = bfloat(
                  fma(q4_t64_fast_sigmoid_f32(cf[i][eb + 3u]), af.w, float(mix_acc[i][eb + 3u])));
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
              const uint col = n_run + hh * 16u;
              const ulong o0 = ulong(m) * ulong(N) + ulong(col);
              q4_t64_i8_store_quad<Ep>(
                  y,
                  aux,
                  o0,
                  col,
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
                bfloat(float(mix_acc[i][eb + 0u]) * 0.25f),
                bfloat(float(mix_acc[i][eb + 1u]) * 0.25f),
                bfloat(float(mix_acc[i][eb + 2u]) * 0.25f),
                bfloat(float(mix_acc[i][eb + 3u]) * 0.25f));
          }
        }
      }
    }
    return;
  }

  // Fused LoRA and/or fused INT8 `(out_xq, out_x_sa)` emission path.
  float cf[kT64I8RowFrags][kT64I8Elements];
  if (sg_has_rows) {
#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint e = 0u; e < kT64I8Elements; ++e) {
        cf[i][e] = 0.0f;
      }
    }

    // Scoped INT8 K-loop so `ct_a`, `ct_b`, `acc` die cleanly before LoRA NAX ops.
    {
      constexpr auto desc = matmul2d_descriptor(
          32,
          32,
          32,
          false,
          true,
          false,
          matmul2d_descriptor::mode::multiply);
      matmul2d<desc, execution_simdgroup> op;

      auto ct_a =
          op.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
      auto ct_b =
          op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
      auto acc = op.template get_destination_cooperative_tensor<
          decltype(ct_a), decltype(ct_b), int32_t>();

      const ulong tile_rec0 = ulong(tile.x) * ulong(G) * 64ul;
      const device uchar* wq =
          plane0 + (tile_rec0 + ulong(plane_row_b)) * 32ul + ulong(cx) * 8ul;
      const device half* mq = meta + tile_rec0 + ulong(n_run_local);

      for (uint g64 = 0u; g64 < groups64; ++g64) {
        const device float* xsg = x_sa + ulong(g64) * ulong(M_pad) + ulong(m_base);

#pragma unroll
        for (uint h = 0u; h < 2u; ++h) {
          const uint g32 = g64 * 2u + h;
          const ulong g32_off = ulong(g32) * 64ul;
          const half4 d0 = *reinterpret_cast<const device half4*>(mq + g32_off);
          const half4 d1 = *reinterpret_cast<const device half4*>(mq + g32_off + 16ul);
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const uint2 wv = *reinterpret_cast<const device uint2*>(
                wq + (g32_off + ulong(q) * 8ul) * 32ul);
            const char4 q0 = as_type<char4>(wv.x);
            const char4 q1 = as_type<char4>(wv.y);
            const uint base = q * 4u;
            ct_b[base + 0u] = q0.x;
            ct_b[base + 1u] = q0.y;
            ct_b[base + 2u] = q0.z;
            ct_b[base + 3u] = q0.w;
            ct_b[16u + base + 0u] = q1.x;
            ct_b[16u + base + 1u] = q1.y;
            ct_b[16u + base + 2u] = q1.z;
            ct_b[16u + base + 3u] = q1.w;
          }

          const device int8_t* xp0 = x_base + ulong(g32) * 32ul;
          const device int8_t* xp1 = xp0 + x_s16;
          const char4 a00 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0));
          const char4 a01 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8));
          const char4 a02 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + 16ul));
          const char4 a03 = as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8 + 16ul));
          const char4 a10 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1));
          const char4 a11 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8));
          const char4 a12 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + 16ul));
          const char4 a13 = as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8 + 16ul));

          ct_a[0] = a00.x;  ct_a[1] = a00.y;  ct_a[2] = a00.z;  ct_a[3] = a00.w;
          ct_a[4] = a01.x;  ct_a[5] = a01.y;  ct_a[6] = a01.z;  ct_a[7] = a01.w;
          ct_a[8] = a02.x;  ct_a[9] = a02.y;  ct_a[10] = a02.z; ct_a[11] = a02.w;
          ct_a[12] = a03.x; ct_a[13] = a03.y; ct_a[14] = a03.z; ct_a[15] = a03.w;
          ct_a[16] = a10.x; ct_a[17] = a10.y; ct_a[18] = a10.z; ct_a[19] = a10.w;
          ct_a[20] = a11.x; ct_a[21] = a11.y; ct_a[22] = a11.z; ct_a[23] = a11.w;
          ct_a[24] = a12.x; ct_a[25] = a12.y; ct_a[26] = a12.z; ct_a[27] = a12.w;
          ct_a[28] = a13.x; ct_a[29] = a13.y; ct_a[30] = a13.z; ct_a[31] = a13.w;

          // Load activation scales right before NAX op so they do not stay live across
          // `wq`/`xp` loads, trimming K-loop peak register pressure for higher occupancy.
          const float sa00 = xsg[0];
          const float sa01 = xsg[8];
          const float sa10 = xsg[16];
          const float sa11 = xsg[24];
          op.run(ct_a, ct_b, acc);

#pragma unroll
          for (uint e = 0u; e < kT64I8Elements; ++e) {
            const uint r = (e & 7u) >> 2u;
            const float d = float((e >> 3u) ? d1[e & 3u] : d0[e & 3u]);
            cf[0][e] = fma((r ? sa01 : sa00) * d, float(acc[e]), cf[0][e]);
            cf[1][e] = fma((r ? sa11 : sa10) * d, float(acc[16u + e]), cf[1][e]);
          }
        }
      }
    }

    // Fused LoRA Up (`+ lora_h @ lora_up^T`) directly in FP32 registers.
    // Recover simdgroup-uniform `(row_base, col_base)` from lane 0 (`q4_t64_coord(0) == (0, 0)`)
    // after the K-loop so neither `row_base` nor `col_base` stays live across the INT8 K-loop.
    if constexpr (kHasLora) {
      const uint rb = simd_broadcast_first(m_base);
      const uint cb = simd_broadcast_first(n_run);
      const uint rows = min(kT64I8BM, M - rb);
      const uint h_ld = (p.lora_h_stride != 0u) ? p.lora_h_stride : p.lora_R;
      q4_t64_bm64_add_lora(lora_h, lora_up, rb, cb, rows, p.lora_R, h_ld, cf);
    }

    // Apply optional 1D bias directly into FP32 `cf` once before epilogue/store.
    // Bit-exact with `q4_t64_bias_bf16` / `q4_t64_bias_gelu_approx_bf16` while keeping
    // bias registers dead during GELU/store and eliminating duplicate GELU code paths.
    // Guarded against `QWEN4_TILED64_EP_SWIGLU` where `aux` is the `[M, N]` BF16 gate tensor.
    if constexpr (Ep != QWEN4_TILED64_EP_SWIGLU) {
      if ((p.epilogue & QWEN4_T64_FLAG_HAS_BIAS) != 0u) {
        const float4 b_lo = float4(*reinterpret_cast<const device bfloat4*>(aux + ulong(n_run)));
        const float4 b_hi = float4(*reinterpret_cast<const device bfloat4*>(aux + ulong(n_run + 16u)));
#pragma unroll
        for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
          for (uint r = 0u; r < 2u; ++r) {
            const uint eb0 = r * 4u;
            const uint eb1 = 8u + r * 4u;
            cf[i][eb0 + 0u] += b_lo.x;
            cf[i][eb0 + 1u] += b_lo.y;
            cf[i][eb0 + 2u] += b_lo.z;
            cf[i][eb0 + 3u] += b_lo.w;
            cf[i][eb1 + 0u] += b_hi.x;
            cf[i][eb1 + 1u] += b_hi.y;
            cf[i][eb1 + 2u] += b_hi.z;
            cf[i][eb1 + 3u] += b_hi.w;
          }
        }
      }
    }

    if constexpr (!kEmitInt8) {
#pragma unroll
      for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
        for (uint r = 0u; r < 2u; ++r) {
          const uint m = m_base + i * kT64I8FragM + r * 8u;
          if (m >= M) {
            continue;
          }
          const uint eb0 = r * 4u;
          const uint eb1 = 8u + r * 4u;
          bfloat4 bv0;
          bfloat4 bv1;
          if constexpr (Ep == QWEN4_TILED64_EP_BIAS_GELU_APPROX) {
            bv0 = bfloat4(
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 0u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 1u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 2u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 3u]));
            bv1 = bfloat4(
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 0u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 1u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 2u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 3u]));
          } else {
            bv0 = bfloat4(
                bfloat(cf[i][eb0 + 0u]),
                bfloat(cf[i][eb0 + 1u]),
                bfloat(cf[i][eb0 + 2u]),
                bfloat(cf[i][eb0 + 3u]));
            bv1 = bfloat4(
                bfloat(cf[i][eb1 + 0u]),
                bfloat(cf[i][eb1 + 1u]),
                bfloat(cf[i][eb1 + 2u]),
                bfloat(cf[i][eb1 + 3u]));
          }
          const ulong o0 = ulong(m) * ulong(N) + ulong(n_run);
          *reinterpret_cast<device bfloat4*>(y + o0) = bv0;
          *reinterpret_cast<device bfloat4*>(y + o0 + 16ul) = bv1;
        }
      }
      return;
    }

    // kEmitInt8 == true: apply GELU (bias already added into `cf`), round to BF16 first (bit-exact
    // match with `qwen4_tiled64_int8_quantize`), optionally write BF16 `y`, and reduce half-tile amax.
    const bool emit_bf16 = (p.epilogue & QWEN4_T64_FLAG_EMIT_BF16) != 0u;
#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        const uint local_r = i * kT64I8FragM + r * 8u + uint(coord.y);
        const uint m = row_base + local_r;
        const uint eb0 = r * 4u;
        const uint eb1 = 8u + r * 4u;
        float rmax = 0.0f;
        uint rnf = 0u;
        if (m < M) {
          const ulong o0 = ulong(m) * ulong(N) + ulong(n_run);
          bfloat4 bv0;
          bfloat4 bv1;
          if constexpr (Ep == QWEN4_TILED64_EP_BIAS_GELU_APPROX) {
            bv0 = bfloat4(
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 0u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 1u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 2u]),
                q4_t64_gelu_approx_bf16(cf[i][eb0 + 3u]));
            bv1 = bfloat4(
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 0u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 1u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 2u]),
                q4_t64_gelu_approx_bf16(cf[i][eb1 + 3u]));
          } else if constexpr (Ep == QWEN4_TILED64_EP_SWIGLU) {
            const bfloat4 g0 = *reinterpret_cast<const device bfloat4*>(aux + o0);
            const bfloat4 g1 = *reinterpret_cast<const device bfloat4*>(aux + o0 + 16ul);
            bv0 = bfloat4(
                q4_t64_swiglu_bf16(g0.x, cf[i][eb0 + 0u]),
                q4_t64_swiglu_bf16(g0.y, cf[i][eb0 + 1u]),
                q4_t64_swiglu_bf16(g0.z, cf[i][eb0 + 2u]),
                q4_t64_swiglu_bf16(g0.w, cf[i][eb0 + 3u]));
            bv1 = bfloat4(
                q4_t64_swiglu_bf16(g1.x, cf[i][eb1 + 0u]),
                q4_t64_swiglu_bf16(g1.y, cf[i][eb1 + 1u]),
                q4_t64_swiglu_bf16(g1.z, cf[i][eb1 + 2u]),
                q4_t64_swiglu_bf16(g1.w, cf[i][eb1 + 3u]));
          } else {
            bv0 = bfloat4(
                bfloat(cf[i][eb0 + 0u]),
                bfloat(cf[i][eb0 + 1u]),
                bfloat(cf[i][eb0 + 2u]),
                bfloat(cf[i][eb0 + 3u]));
            bv1 = bfloat4(
                bfloat(cf[i][eb1 + 0u]),
                bfloat(cf[i][eb1 + 1u]),
                bfloat(cf[i][eb1 + 2u]),
                bfloat(cf[i][eb1 + 3u]));
          }
          if (emit_bf16) {
            *reinterpret_cast<device bfloat4*>(y + o0) = bv0;
            *reinterpret_cast<device bfloat4*>(y + o0 + 16ul) = bv1;
          }
          const ushort4 u0 = as_type<ushort4>(bv0);
          const ushort4 u1 = as_type<ushort4>(bv1);
          const bool4 nf0 = (u0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
          const bool4 nf1 = (u1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
          rnf = uint(any(nf0) || any(nf1));
          const float4 f0 = float4(bv0);
          const float4 f1 = float4(bv1);
          const float a0 = max(
              max(nf0.x ? 0.0f : fabs(f0.x), nf0.y ? 0.0f : fabs(f0.y)),
              max(nf0.z ? 0.0f : fabs(f0.z), nf0.w ? 0.0f : fabs(f0.w)));
          const float a1 = max(
              max(nf1.x ? 0.0f : fabs(f1.x), nf1.y ? 0.0f : fabs(f1.y)),
              max(nf1.z ? 0.0f : fabs(f1.z), nf1.w ? 0.0f : fabs(f1.w)));
          rmax = max(a0, a1);
          // Reuse `cf` in-place to hold BF16-rounded floats across the barrier (0 extra regs).
          cf[i][eb0 + 0u] = f0.x;
          cf[i][eb0 + 1u] = f0.y;
          cf[i][eb0 + 2u] = f0.z;
          cf[i][eb0 + 3u] = f0.w;
          cf[i][eb1 + 0u] = f1.x;
          cf[i][eb1 + 1u] = f1.y;
          cf[i][eb1 + 2u] = f1.z;
          cf[i][eb1 + 3u] = f1.w;
        }
        // Butterfly reduce over the 4 lanes sharing `coord.y`:
        // `q4_t64_coord(lane)` encodes `coord.x` in lane bits 0 (`1u`) and 3 (`8u`).
        rmax = max(rmax, simd_shuffle_xor(rmax, 1u));
        rmax = max(rmax, simd_shuffle_xor(rmax, 8u));
        rnf |= simd_shuffle_xor(rnf, 1u);
        rnf |= simd_shuffle_xor(rnf, 8u);
        if (coord.x == 0u) {
          tg_amax[sg_m][sg_n][local_r] = (rnf != 0u) ? -1.0f : rmax;
        }
      }
    }
  }

  // All 4 SGs reach this single barrier unconditionally (no deadlock on M-tail when sg_m=1 is idle).
  if constexpr (kEmitInt8) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_has_rows) {
      return;
    }

    const uint out_M_pad = ((M + 31u) / 32u) * 32u;
    const uint g64 = tile.x;
    device uint* sa_out =
        reinterpret_cast<device uint*>(out_x_sa) + ulong(g64) * ulong(out_M_pad);

#pragma unroll
    for (uint i = 0u; i < kT64I8RowFrags; ++i) {
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        const uint local_r = i * kT64I8FragM + r * 8u + uint(coord.y);
        const uint m = row_base + local_r;
        const ulong o0 = ulong(m) * ulong(N) + ulong(n_run);
        if (m >= M) {
          *reinterpret_cast<device char4*>(out_xq + o0) = char4(0);
          *reinterpret_cast<device char4*>(out_xq + o0 + 16ul) = char4(0);
          if (sg_n == 0u && coord.x == 0u) {
            sa_out[m] = 0u;
          }
          continue;
        }
        const float my = tg_amax[sg_m][sg_n][local_r];
        const float peer = tg_amax[sg_m][sg_n ^ 1u][local_r];
        const bool full_nf = (my < 0.0f) || (peer < 0.0f);
        const float amax = full_nf ? 0.0f : max(my, peer);
        const bool coded = (!full_nf) && (amax > 0x1p-100f);
        const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
        const float inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;
        const uint eb0 = r * 4u;
        const uint eb1 = 8u + r * 4u;
        const char4 q0 = coded
            ? char4(
                  int8_t(int(clamp(rint(cf[i][eb0 + 0u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb0 + 1u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb0 + 2u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb0 + 3u] * inv), -127.0f, 127.0f))))
            : char4(0);
        const char4 q1 = coded
            ? char4(
                  int8_t(int(clamp(rint(cf[i][eb1 + 0u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb1 + 1u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb1 + 2u] * inv), -127.0f, 127.0f))),
                  int8_t(int(clamp(rint(cf[i][eb1 + 3u] * inv), -127.0f, 127.0f))))
            : char4(0);
        *reinterpret_cast<device char4*>(out_xq + o0) = q0;
        *reinterpret_cast<device char4*>(out_xq + o0 + 16ul) = q1;
        if (sg_n == 0u && coord.x == 0u) {
          sa_out[m] = full_nf ? 0x7fc00000u : as_type<uint>(scale);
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

// Vectorized per-64 symmetric INT8 activation quantizer (exact Splash `int8_activations.h` rule).
// 4 lanes per 64-element group (16B uint4 loads/stores: 8 groups/SG, 4 rows/TG).
// Grid: (((K / 64) + 7) / 8, M_pad / 4, 1), TG: (32, 4, 1) = 128 threads.
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_int8_quantize(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* x_sa [[buffer(2)]],
    constant Qwen4Tiled64QuantParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint num_g64 = p.K >> 6u;
  const uint g64 = group.x * 8u + (lane >> 2u);
  const uint m = group.y * 4u + sg;
  if (g64 >= num_g64 || m >= p.M_pad) {
    return;
  }

  const uint sub = lane & 3u;
  const bool is_leader = (sub == 0u);
  const ulong row_base = ulong(m) * ulong(p.K) + ulong(g64) * 64ul;
  device uint* sa_out =
      reinterpret_cast<device uint*>(x_sa) + ulong(g64) * ulong(p.M_pad);

  if (m >= p.M) {
    *reinterpret_cast<device uint4*>(xq + row_base + ulong(sub) * 16ul) = uint4(0u);
    if (is_leader) {
      sa_out[m] = 0u;
    }
    return;
  }

  const device uint4* x4 =
      reinterpret_cast<const device uint4*>(x + row_base + ulong(sub) * 16ul);
  const uint4 v0 = x4[0];
  const uint4 v1 = x4[1];

  const ushort4 u0 = as_type<ushort4>(v0.xy);
  const ushort4 u1 = as_type<ushort4>(v0.zw);
  const ushort4 u2 = as_type<ushort4>(v1.xy);
  const ushort4 u3 = as_type<ushort4>(v1.zw);
  const bool4 nf0 = (u0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf1 = (u1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf2 = (u2 & ushort4(0x7f80u)) == ushort4(0x7f80u);
  const bool4 nf3 = (u3 & ushort4(0x7f80u)) == ushort4(0x7f80u);

  const float4 f0 = float4(as_type<bfloat4>(v0.xy));
  const float4 f1 = float4(as_type<bfloat4>(v0.zw));
  const float4 f2 = float4(as_type<bfloat4>(v1.xy));
  const float4 f3 = float4(as_type<bfloat4>(v1.zw));

  const float4 a0 = select(fabs(f0), float4(0.0f), nf0);
  const float4 a1 = select(fabs(f1), float4(0.0f), nf1);
  const float4 a2 = select(fabs(f2), float4(0.0f), nf2);
  const float4 a3 = select(fabs(f3), float4(0.0f), nf3);
  const float4 am = max(max(a0, a1), max(a2, a3));
  float amax = max(max(am.x, am.y), max(am.z, am.w));
  uint nf_lane = (any(nf0) || any(nf1) || any(nf2) || any(nf3)) ? 1u : 0u;

  amax = max(amax, simd_shuffle_xor(amax, 1));
  amax = max(amax, simd_shuffle_xor(amax, 2));
  nf_lane |= simd_shuffle_xor(nf_lane, 1);
  nf_lane |= simd_shuffle_xor(nf_lane, 2);

  const bool any_nf = (nf_lane != 0u);
  const bool coded = (!any_nf) && (amax > 0x1p-100f);
  const float inv = simd_shuffle(
      (is_leader && coded) ? metal::precise::divide(127.0f, amax) : 0.0f,
      ushort(lane & ~3u));

  uint4 packed = uint4(0u);
  if (coded) {
    const int4 i0 = int4(clamp(rint(f0 * inv), -127.0f, 127.0f));
    const int4 i1 = int4(clamp(rint(f1 * inv), -127.0f, 127.0f));
    const int4 i2 = int4(clamp(rint(f2 * inv), -127.0f, 127.0f));
    const int4 i3 = int4(clamp(rint(f3 * inv), -127.0f, 127.0f));
    packed = uint4(
        as_type<uint>(char4(i0)),
        as_type<uint>(char4(i1)),
        as_type<uint>(char4(i2)),
        as_type<uint>(char4(i3)));
  }

  *reinterpret_cast<device uint4*>(xq + row_base + ulong(sub) * 16ul) = packed;
  if (is_leader) {
    const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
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
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m1_bias, 1, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m1_bias_gelu, 1, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_bf16, 2, QWEN4_TILED64_EP_NONE)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_silu_div4, 2, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_swiglu, 2, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_bias, 2, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_COL_KERNEL(qwen4_tiled64_q8_col_m2_bias_gelu, 2, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
#undef QWEN4_T64_COL_KERNEL

// Regime 1B (M = 1, 16 cols/TG occupancy variant) (Grid: (N/16, splits, 1), TG: (128, 1, 1))
#define QWEN4_T64_COL16_M1_KERNEL(Name, Ep)                                        \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name(                    \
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
    threadgroup float parts[kT64ColSplits][kT64ColCols16];                         \
    q4_t64_col16_m1_impl<Ep>(                                                      \
        x, plane0, meta, aux, y, partials, p, parts, group, sg, lane);             \
  }

QWEN4_T64_COL16_M1_KERNEL(qwen4_tiled64_q8_col_m1_16_bf16, QWEN4_TILED64_EP_NONE)
QWEN4_T64_COL16_M1_KERNEL(qwen4_tiled64_q8_col_m1_16_silu_div4, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_COL16_M1_KERNEL(qwen4_tiled64_q8_col_m1_16_swiglu, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_COL16_M1_KERNEL(qwen4_tiled64_q8_col_m1_16_bias, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_COL16_M1_KERNEL(qwen4_tiled64_q8_col_m1_16_bias_gelu, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
#undef QWEN4_T64_COL16_M1_KERNEL

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_col_m1_16_hcmix(
    const device bfloat* x [[buffer(0)]],
    const device uchar* plane0 [[buffer(1)]],
    const device half* meta [[buffer(2)]],
    const device bfloat* aux [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat prod[4][kT64ColCols16];
  q4_t64_col16_m1_hcmix_impl(x, plane0, meta, aux, y, p, prod, group, sg, lane);
}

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
  threadgroup float parts[4][2][1][32];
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
  threadgroup float parts[4][2][2][32];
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
QWEN4_T64_SIMD_KERNEL(qwen4_tiled64_q8_mat_simd_bias, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_SIMD_KERNEL(qwen4_tiled64_q8_mat_simd_bias_gelu, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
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
  } else if (p.epilogue == QWEN4_TILED64_EP_BIAS) {
    const uint col = uint(idx % ulong(p.N));
    y[idx] = q4_t64_bias_bf16(acc, aux[col]);
  } else if (p.epilogue == QWEN4_TILED64_EP_BIAS_GELU_APPROX) {
    const uint col = uint(idx % ulong(p.N));
    y[idx] = q4_t64_bias_gelu_approx_bf16(acc, aux[col]);
  } else {
    y[idx] = bfloat(acc);
  }
}

// ============================================================================
// Metal 4.0 NAX Kernels (Apple10+ / M5+)
// ============================================================================
#if __METAL_VERSION__ >= 400

// Regime 2A: Splash Register-Dequant Matrix Tile (M = 3..=64, and BF16 M > 64 fallback).
// Omit `mix_tg` completely whenever unused (all non-hcmix kernels and `m16` hcmix fast path)
// so static threadgroup memory is strictly 16,384 B (16 KiB -> 2 TGs/CU in 32 KiB SRAM).
#define QWEN4_T64_MAT_NAX_KERNEL_NOMIX(Name, Frags, Ep)                            \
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
    q4_t64_mat_nax_impl<Frags, Ep>(                                                \
        x, plane0, meta, aux, y, partials, p, parts, nullptr, group, sg, lane);    \
  }

#define QWEN4_T64_MAT_NAX_KERNEL_MIX(Name, Frags)                                  \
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
    threadgroup bfloat mix_tg[uint(Frags) * kT64MatOutputs * kT64ColThreads];      \
    q4_t64_mat_nax_impl<Frags, QWEN4_TILED64_EP_HCMIX>(                            \
        x, plane0, meta, aux, y, partials, p, parts, mix_tg, group, sg, lane);     \
  }

#define QWEN4_T64_MAT_NAX_M24_KERNEL(Name, Ep)                                     \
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
    q4_t64_mat_nax_m24_impl<Ep>(                                                   \
        x, plane0, meta, aux, y, partials, p, parts, group, sg, lane);             \
  }

#define QWEN4_T64_MAT_NAX_ROW_GROUP(Frags, R)                                      \
  QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bf16_m##R, Frags, QWEN4_TILED64_EP_NONE) \
  QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_silu_div4_m##R, Frags, QWEN4_TILED64_EP_SILU_DIV4) \
  QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_swiglu_m##R, Frags, QWEN4_TILED64_EP_SWIGLU) \
  QWEN4_T64_MAT_NAX_KERNEL_MIX(qwen4_tiled64_q8_mat_nax_hcmix_m##R, Frags)         \
  QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bias_m##R, Frags, QWEN4_TILED64_EP_BIAS) \
  QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bias_gelu_m##R, Frags, QWEN4_TILED64_EP_BIAS_GELU_APPROX)

QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bf16_m16, 1, QWEN4_TILED64_EP_NONE)
QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_silu_div4_m16, 1, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_swiglu_m16, 1, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_hcmix_m16, 1, QWEN4_TILED64_EP_HCMIX)
QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bias_m16, 1, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_MAT_NAX_KERNEL_NOMIX(qwen4_tiled64_q8_mat_nax_bias_gelu_m16, 1, QWEN4_TILED64_EP_BIAS_GELU_APPROX)

QWEN4_T64_MAT_NAX_M24_KERNEL(qwen4_tiled64_q8_mat_nax_bf16_m24, QWEN4_TILED64_EP_NONE)
QWEN4_T64_MAT_NAX_M24_KERNEL(qwen4_tiled64_q8_mat_nax_silu_div4_m24, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_MAT_NAX_M24_KERNEL(qwen4_tiled64_q8_mat_nax_swiglu_m24, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_MAT_NAX_M24_KERNEL(qwen4_tiled64_q8_mat_nax_bias_m24, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_MAT_NAX_M24_KERNEL(qwen4_tiled64_q8_mat_nax_bias_gelu_m24, QWEN4_TILED64_EP_BIAS_GELU_APPROX)

QWEN4_T64_MAT_NAX_ROW_GROUP(2, 32)
QWEN4_T64_MAT_NAX_ROW_GROUP(3, 48)
QWEN4_T64_MAT_NAX_ROW_GROUP(4, 64)
#undef QWEN4_T64_MAT_NAX_ROW_GROUP
#undef QWEN4_T64_MAT_NAX_M24_KERNEL
#undef QWEN4_T64_MAT_NAX_KERNEL_MIX
#undef QWEN4_T64_MAT_NAX_KERNEL_NOMIX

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
QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16_bias, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_PREFILL_INT8_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bf16_bias_gelu, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
#undef QWEN4_T64_PREFILL_INT8_KERNEL

// Regime 3B: Splash INT8-Act Prefill GEMM BM=64 (M >= 64, 4 SGs = 128 th, 0 TG mem, 0 barriers, walk-32 L2).
#define QWEN4_T64_PREFILL_INT8_BM64_KERNEL(Name, Ep)                               \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name(                    \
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
    q4_t64_prefill_int8_nax_bm64_impl<Ep>(                                         \
        xq, x_sa, plane0, meta, y, aux, p, group, lane, sg);                       \
  }

QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16, QWEN4_TILED64_EP_NONE)
QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_silu_div4, QWEN4_TILED64_EP_SILU_DIV4)
QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_swiglu, QWEN4_TILED64_EP_SWIGLU)
QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_hcmix, QWEN4_TILED64_EP_HCMIX)
QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias, QWEN4_TILED64_EP_BIAS)
QWEN4_T64_PREFILL_INT8_BM64_KERNEL(qwen4_tiled64_q8_prefill_int8_nax_bm64_bf16_bias_gelu, QWEN4_TILED64_EP_BIAS_GELU_APPROX)
#undef QWEN4_T64_PREFILL_INT8_BM64_KERNEL

// Regime 3C: Splash INT8-Act Prefill BM=64 + Fused LoRA Up (0 TG mem, 0 barriers, optional bias/GELU).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uchar* plane0 [[buffer(2)]],
    const device half* meta [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(6)]],
    const device bfloat* lora_h [[buffer(7)]],
    const device bfloat* lora_up [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  q4_t64_prefill_int8_nax_bm64_impl<QWEN4_TILED64_EP_NONE, true, false>(
      xq, x_sa, plane0, meta, y, aux, p, group, lane, sg, lora_h, lora_up);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uchar* plane0 [[buffer(2)]],
    const device half* meta [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(6)]],
    const device bfloat* lora_h [[buffer(7)]],
    const device bfloat* lora_up [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  q4_t64_prefill_int8_nax_bm64_impl<QWEN4_TILED64_EP_BIAS_GELU_APPROX, true, false>(
      xq, x_sa, plane0, meta, y, aux, p, group, lane, sg, lora_h, lora_up);
}

// Regime 3D: Splash INT8-Act Prefill BM=64 + Fused GELU + INT8 `(out_xq, out_x_sa)` emission
// (512 B TG, 1 barrier, optional BF16 `y` via `QWEN4_T64_FLAG_EMIT_BF16`, optional bias & LoRA).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_prefill_int8_nax_bm64_gelu_i8out_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uchar* plane0 [[buffer(2)]],
    const device half* meta [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(6)]],
    device int8_t* out_xq [[buffer(9)]],
    device float* out_x_sa [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_amax[2][2][32];
  q4_t64_prefill_int8_nax_bm64_impl<QWEN4_TILED64_EP_BIAS_GELU_APPROX, false, true>(
      xq,
      x_sa,
      plane0,
      meta,
      y,
      aux,
      p,
      group,
      lane,
      sg,
      nullptr,
      nullptr,
      out_xq,
      out_x_sa,
      tg_amax);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_prefill_int8_nax_bm64_lora_gelu_i8out_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uchar* plane0 [[buffer(2)]],
    const device half* meta [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(6)]],
    const device bfloat* lora_h [[buffer(7)]],
    const device bfloat* lora_up [[buffer(8)]],
    device int8_t* out_xq [[buffer(9)]],
    device float* out_x_sa [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_amax[2][2][32];
  q4_t64_prefill_int8_nax_bm64_impl<QWEN4_TILED64_EP_BIAS_GELU_APPROX, true, true>(
      xq,
      x_sa,
      plane0,
      meta,
      y,
      aux,
      p,
      group,
      lane,
      sg,
      lora_h,
      lora_up,
      out_xq,
      out_x_sa,
      tg_amax);
}

// Regime 3E: Splash INT8-Act Prefill BM=64 + Fused SwiGLU (`silu(gate) * up`) +
// INT8 `(out_xq, out_x_sa)` emission (512 B TG, 1 barrier, optional BF16 `y`).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_tiled64_q8_prefill_int8_nax_bm64_swiglu_i8out_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uchar* plane0 [[buffer(2)]],
    const device half* meta [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Tiled64LinearParams& p [[buffer(6)]],
    device int8_t* out_xq [[buffer(9)]],
    device float* out_x_sa [[buffer(10)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_amax[2][2][32];
  q4_t64_prefill_int8_nax_bm64_impl<QWEN4_TILED64_EP_SWIGLU, false, true>(
      xq,
      x_sa,
      plane0,
      meta,
      y,
      aux,
      p,
      group,
      lane,
      sg,
      nullptr,
      nullptr,
      out_xq,
      out_x_sa,
      tg_amax);
}

#endif  // __METAL_VERSION__ >= 400
