// AOT Unified MoE Prefill Metal kernels for Qwen3.8-Flash-Next (`BM = 32`,
// Splash `moe_gguf.metal` + `gguf_staged_tile.h` design).
//
// Pipeline (zero CPU sync, pooled scratch slab, indirect dispatch):
//   1. `qwen4_prefill_moe_route_group`  (512 threads, O(R) counting sort + LPT tiles + slot_table)
//   2. `qwen4_prefill_moe_gather`       (256 threads, indirect gather of routed rows + shared tail)
//   3. `qwen4_prefill_moe_gu_*`         (64 threads, 2 SGs: Gate + Up, 8 KiB per-SG half stage,
//                                        ZERO A staging, simdgroup_barrier only, adaptive live rows
//                                        {<=2 col GEMV, 8, 16, 32}, fused SwiGLU, unified shared)
//   4. `qwen4_prefill_moe_dn_*`         (64 threads, 2 SGs: BN=64, full-rate bfloat x half -> float
//                                        NAX matmul2d, 8 KiB stage, ZERO threadgroup_barriers,
//                                        adaptive live rows {<=2, 8, 16, 32}, unified shared)
//   5. `qwen4_prefill_moe_combine_*`    (256 threads, exact 8-lane fold + inline shared sigmoid add)
//
// Compiles cleanly under BOTH `-std=metal4.0 -O3` (emits NAX + universal SIMD)
// and `-std=metal3.2 -O3` (emits universal `simdgroup_half8x8 -> float8x8` + infra kernels).
#pragma clang fp reassociate(off)

#include <metal_simdgroup_matrix>
#include <metal_stdlib>
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif

#include "qwen4_moe_prefill_abi.h"

using namespace metal;
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

namespace {

constant constexpr uint kQ4PfBM = 32u;
constant constexpr uint kQ4PfBM64 = 64u;
constant constexpr uint kQ4PfCols = 32u;
constant constexpr uint kQ4PfFlagBm64 = 1u << 8;  // Local flags in Q4PrefillMoeParams::flags
constant constexpr uint kQ4PfFlagGuT64 = 1u << 9; // Routed gate/up are 3D OutLayout::Tiled64
constant constexpr uint kQ4PfFlagDnT64 = 1u << 10; // Routed down is 3D OutLayout::Tiled64
constant constexpr uint kQ4PfSimdPad = 40u;        // 40 halfs = 80 B (16B-aligned, bank-conflict-free)
constant constexpr uint kQ4PfSimdSwElems = kQ4PfCols * kQ4PfSimdPad; // 1280 halfs = 2,560 B per SG
constant constexpr uint kQ4PfSimdEpStride = 36u;   // 36 floats = 144 B (16 * 36 = 576 <= 640 floats/SG)
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400
constant constexpr uint kQ4PfStep = 32u;
constant constexpr uint kQ4PfStageElems = kQ4PfCols * kQ4PfStep; // 1024 halfs = 2 KiB
constant constexpr uint kQ4PfSgStage = 2u * kQ4PfStageElems;     // 2048 halfs = 4 KiB per SG
#endif

// Extract sub-block `u` (`0..7`) uchar2 scale/min (Q4_K/Q5_K) or int8 pair (Q6_K)
// from a cached 16-byte Tiled64 superblock metadata vector `sb_s`.
inline uchar2 q4_pf_t64_extract_pair(uint4 sb_s, uint u) {
  const uint w = sb_s[u >> 1u];
  const uint pair = ((u & 1u) != 0u) ? (w >> 16u) : w;
  return uchar2(uchar(pair & 0xFFu), uchar((pair >> 8u) & 0xFFu));
}

// Self-contained helpers (avoids C++17 `if constexpr` warnings under -std=metal3.2).
inline uint q4_pf_matmul_rows(uint rows, uint tile_rows) {
  return min(tile_rows, rows <= 8u ? 8u : rows <= 16u ? 16u : tile_rows);
}

inline uint q4_pf_matmul_rows_bm(uint rows, uint tile_bm) {
  if (tile_bm <= 32u) {
    return q4_pf_matmul_rows(rows, tile_bm);
  }
  return rows <= 8u ? 8u
       : rows <= 16u ? 16u
       : rows <= 32u ? 32u
       : rows <= 48u ? 48u : 64u;
}

inline void q4_pf_load_bf16_32(
    device const bfloat* src,
    thread float4 (&x0)[4],
    thread float4 (&x1)[4]) {
  const device uint4* p = reinterpret_cast<const device uint4*>(src);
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

inline uchar4 q4_pf_unpack_q5_4(uint bits20) {
  return uchar4(
      uchar(bits20 & 31u),
      uchar((bits20 >> 5u) & 31u),
      uchar((bits20 >> 10u) & 31u),
      uchar((bits20 >> 15u) & 31u));
}

// ============================================================================
// Activations & Precision Helpers (matches qwen4_moe.metal bit-for-bit)
// ============================================================================

inline bfloat q4_pf_precise_sigmoid(bfloat x) {
  const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(x))));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
}

inline bfloat q4_pf_routed_swiglu(bfloat gate, bfloat up) {
  const bfloat silu = bfloat(q4_pf_precise_sigmoid(gate) * gate);
  return bfloat(silu * up);
}

inline bfloat q4_pf_shared_swiglu(
    bfloat gate,
    bfloat up,
    device const bfloat* sigmoid_table) {
  const bfloat sig = sigmoid_table[as_type<ushort>(gate)];
  const bfloat silu = bfloat(sig * gate);
  return bfloat(silu * up);
}

inline float q4_pf_read_16(ushort raw, bool bf16) {
  return bf16 ? float(as_type<bfloat>(raw)) : float(as_type<half>(raw));
}

template <bool Bf16>
inline float q4_pf_read_16_t(ushort raw) {
  return Bf16 ? float(as_type<bfloat>(raw)) : float(as_type<half>(raw));
}

// ============================================================================
// Bit-Unpacking & Pre-Scaled Staging Helpers (Row-Major ExpertSlots Layout)
// ============================================================================

// Unpack 4 consecutive 6-bit unsigned codes (0..63) from low 24 bits.
inline uchar4 q4_pf_unpack_q6_4(uint bits24) {
  return uchar4(
      uchar(bits24 & 63u),
      uchar((bits24 >> 6u) & 63u),
      uchar((bits24 >> 12u) & 63u),
      uchar((bits24 >> 18u) & 63u));
}

inline void q4_pf_unpack_q5_32(
    uint w0,
    uint w1,
    uint w2,
    uint w3,
    uint w4,
    thread uchar4 (&cw)[8]) {
  cw[0] = q4_pf_unpack_q5_4(w0);
  cw[1] = q4_pf_unpack_q5_4((w0 >> 20u) | (w1 << 12u));
  cw[2] = q4_pf_unpack_q5_4(w1 >> 8u);
  cw[3] = q4_pf_unpack_q5_4((w1 >> 28u) | (w2 << 4u));
  cw[4] = q4_pf_unpack_q5_4((w2 >> 16u) | (w3 << 16u));
  cw[5] = q4_pf_unpack_q5_4(w3 >> 4u);
  cw[6] = q4_pf_unpack_q5_4((w3 >> 24u) | (w4 << 8u));
  cw[7] = q4_pf_unpack_q5_4(w4 >> 12u);
}

inline void q4_pf_unpack_q6_32(
    uint2 p0,
    uint2 p1,
    uint2 p2,
    thread uchar4 (&cw)[8]) {
  const uint w0 = p0.x, w1 = p0.y, w2 = p1.x;
  const uint w3 = p1.y, w4 = p2.x, w5 = p2.y;
  cw[0] = q4_pf_unpack_q6_4(w0);
  cw[1] = q4_pf_unpack_q6_4((w0 >> 24u) | (w1 << 8u));
  cw[2] = q4_pf_unpack_q6_4((w1 >> 16u) | (w2 << 16u));
  cw[3] = q4_pf_unpack_q6_4(w2 >> 8u);
  cw[4] = q4_pf_unpack_q6_4(w3);
  cw[5] = q4_pf_unpack_q6_4((w3 >> 24u) | (w4 << 8u));
  cw[6] = q4_pf_unpack_q6_4((w4 >> 16u) | (w5 << 16u));
  cw[7] = q4_pf_unpack_q6_4(w5 >> 8u);
}

template <typename DstT>
inline void q4_pf_store_q4_32(uint4 packed, float sc, float bi, threadgroup DstT* dst) {
  using Vec4 = vec<DstT, 4>;
  threadgroup Vec4* dst4 = reinterpret_cast<threadgroup Vec4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    const uint v = packed[j];
    const uint e = v & 0x0F0F0F0Fu;
    const uint o = (v >> 4u) & 0x0F0F0F0Fu;
    const Vec4 fe = Vec4(fma(float4(as_type<uchar4>(e)), sv, bv));
    const Vec4 fo = Vec4(fma(float4(as_type<uchar4>(o)), sv, bv));
    dst4[2u * j] = Vec4(fe.x, fo.x, fe.y, fo.y);
    dst4[2u * j + 1u] = Vec4(fe.z, fo.z, fe.w, fo.w);
  }
}

template <typename DstT>
inline void q4_pf_store_u8_32(
    const thread uchar4 (&cw)[8],
    float sc,
    float bi,
    threadgroup DstT* dst) {
  using Vec4 = vec<DstT, 4>;
  threadgroup Vec4* dst4 = reinterpret_cast<threadgroup Vec4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = Vec4(fma(float4(cw[j]), sv, bv));
  }
}

template <typename DstT>
inline void q4_pf_store_q6_32(
    const thread uchar4 (&cw)[8],
    float sc0,
    float bi0,
    float sc1,
    float bi1,
    threadgroup DstT* dst) {
  using Vec4 = vec<DstT, 4>;
  threadgroup Vec4* dst4 = reinterpret_cast<threadgroup Vec4*>(dst);
  const float4 sv0 = float4(sc0), bv0 = float4(bi0);
  const float4 sv1 = float4(sc1), bv1 = float4(bi1);
#pragma unroll
  for (uint j = 0u; j < 4u; ++j) {
    dst4[j] = Vec4(fma(float4(cw[j]), sv0, bv0));
  }
#pragma unroll
  for (uint j = 4u; j < 8u; ++j) {
    dst4[j] = Vec4(fma(float4(cw[j]), sv1, bv1));
  }
}

template <typename DstT>
inline void q4_pf_store_q8_32(
    uint4 p0,
    uint4 p1,
    float sc,
    float bi,
    threadgroup DstT* dst) {
  using Vec4 = vec<DstT, 4>;
  threadgroup Vec4* dst4 = reinterpret_cast<threadgroup Vec4*>(dst);
  const float4 sv = float4(sc);
  const float4 bv = float4(bi);
  dst4[0] = Vec4(fma(float4(as_type<uchar4>(p0.x)), sv, bv));
  dst4[1] = Vec4(fma(float4(as_type<uchar4>(p0.y)), sv, bv));
  dst4[2] = Vec4(fma(float4(as_type<uchar4>(p0.z)), sv, bv));
  dst4[3] = Vec4(fma(float4(as_type<uchar4>(p0.w)), sv, bv));
  dst4[4] = Vec4(fma(float4(as_type<uchar4>(p1.x)), sv, bv));
  dst4[5] = Vec4(fma(float4(as_type<uchar4>(p1.y)), sv, bv));
  dst4[6] = Vec4(fma(float4(as_type<uchar4>(p1.z)), sv, bv));
  dst4[7] = Vec4(fma(float4(as_type<uchar4>(p1.w)), sv, bv));
}

template <typename DstT>
inline void q4_pf_store_q8sym_32(
    uint4 p0,
    uint4 p1,
    float sc,
    threadgroup DstT* dst) {
  using Vec4 = vec<DstT, 4>;
  threadgroup Vec4* dst4 = reinterpret_cast<threadgroup Vec4*>(dst);
  const float4 sv = float4(sc);
  dst4[0] = Vec4(float4(as_type<char4>(p0.x ^ 0x80808080u)) * sv);
  dst4[1] = Vec4(float4(as_type<char4>(p0.y ^ 0x80808080u)) * sv);
  dst4[2] = Vec4(float4(as_type<char4>(p0.z ^ 0x80808080u)) * sv);
  dst4[3] = Vec4(float4(as_type<char4>(p0.w ^ 0x80808080u)) * sv);
  dst4[4] = Vec4(float4(as_type<char4>(p1.x ^ 0x80808080u)) * sv);
  dst4[5] = Vec4(float4(as_type<char4>(p1.y ^ 0x80808080u)) * sv);
  dst4[6] = Vec4(float4(as_type<char4>(p1.z ^ 0x80808080u)) * sv);
  dst4[7] = Vec4(float4(as_type<char4>(p1.w ^ 0x80808080u)) * sv);
}

inline void q4_pf_unpack_q4_regs(uint4 packed, thread uchar4 (&cw)[8]) {
  const uint w0 = packed.x, w1 = packed.y, w2 = packed.z, w3 = packed.w;
  cw[0] = uchar4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u);
  cw[1] = uchar4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u);
  cw[2] = uchar4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u);
  cw[3] = uchar4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u);
  cw[4] = uchar4(w2 & 15u, (w2 >> 4u) & 15u, (w2 >> 8u) & 15u, (w2 >> 12u) & 15u);
  cw[5] = uchar4((w2 >> 16u) & 15u, (w2 >> 20u) & 15u, (w2 >> 24u) & 15u, w2 >> 28u);
  cw[6] = uchar4(w3 & 15u, (w3 >> 4u) & 15u, (w3 >> 8u) & 15u, (w3 >> 12u) & 15u);
  cw[7] = uchar4((w3 >> 16u) & 15u, (w3 >> 20u) & 15u, (w3 >> 24u) & 15u, w3 >> 28u);
}

inline float q4_pf_sum_bf16_32(
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  const float4 s0 = (x0[0] + x0[1]) + (x0[2] + x0[3]);
  const float4 s1 = (x1[0] + x1[1]) + (x1[2] + x1[3]);
  const float4 s = s0 + s1;
  return (s.x + s.y) + (s.z + s.w);
}

inline float q4_pf_sum_bf16_16(const thread float4 (&x)[4]) {
  const float4 s = (x[0] + x[1]) + (x[2] + x[3]);
  return (s.x + s.y) + (s.z + s.w);
}

inline float q4_pf_dot_u8_32(
    const thread uchar4 (&cw)[8],
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float a = dot(float4(cw[0]), x0[0]);
  a += dot(float4(cw[1]), x0[1]);
  a += dot(float4(cw[2]), x0[2]);
  a += dot(float4(cw[3]), x0[3]);
  a += dot(float4(cw[4]), x1[0]);
  a += dot(float4(cw[5]), x1[1]);
  a += dot(float4(cw[6]), x1[2]);
  a += dot(float4(cw[7]), x1[3]);
  return a;
}

inline float q4_pf_dot_q8_32(
    uint4 p0,
    uint4 p1,
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float a = dot(float4(as_type<uchar4>(p0.x)), x0[0]);
  a += dot(float4(as_type<uchar4>(p0.y)), x0[1]);
  a += dot(float4(as_type<uchar4>(p0.z)), x0[2]);
  a += dot(float4(as_type<uchar4>(p0.w)), x0[3]);
  a += dot(float4(as_type<uchar4>(p1.x)), x1[0]);
  a += dot(float4(as_type<uchar4>(p1.y)), x1[1]);
  a += dot(float4(as_type<uchar4>(p1.z)), x1[2]);
  a += dot(float4(as_type<uchar4>(p1.w)), x1[3]);
  return a;
}

inline float q4_pf_dot_q8sym_32(
    uint4 p0,
    uint4 p1,
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float a = dot(float4(as_type<char4>(p0.x ^ 0x80808080u)), x0[0]);
  a += dot(float4(as_type<char4>(p0.y ^ 0x80808080u)), x0[1]);
  a += dot(float4(as_type<char4>(p0.z ^ 0x80808080u)), x0[2]);
  a += dot(float4(as_type<char4>(p0.w ^ 0x80808080u)), x0[3]);
  a += dot(float4(as_type<char4>(p1.x ^ 0x80808080u)), x1[0]);
  a += dot(float4(as_type<char4>(p1.y ^ 0x80808080u)), x1[1]);
  a += dot(float4(as_type<char4>(p1.z ^ 0x80808080u)), x1[2]);
  a += dot(float4(as_type<char4>(p1.w ^ 0x80808080u)), x1[3]);
  return a;
}

// ============================================================================
// Software-Pipelined Unit Loaders for Hot-Path Specialized Formats
// ============================================================================

template <uint Fmt, bool Bf16Scales, bool Tiled64 = false>
struct Q4PfUnitLoader;

// Q4_K (4b, gs=32, sb=256) — RowMajor
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q4K, Bf16Scales, false> {
  const device uint4* w4;
  const device uchar2* s_row;
  const device half2* b_row;
  uint cur_sb;
  half2 dm;
  uint4 packed;
  uchar2 sm;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    w4 = reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 4ul));
    s_row = reinterpret_cast<const device uchar2*>(s_base) + row_idx * n_steps;
    b_row = reinterpret_cast<const device half2*>(b_base) + row_idx * n_super;
    cur_sb = ~0u;
    dm = half2(0.0h);
    packed = uint4(0u);
    sm = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    packed = w4[step];
    sm = s_row[step];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      dm = b_row[sb];
    }
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    q4_pf_store_q4_32<half>(packed, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q4_regs(packed, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// Q4_K (4b, gs=32, sb=256) — OutLayout::Tiled64 (100% coalesced 32-lane loads + cached 16B sb_s)
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q4K, Bf16Scales, true> {
  const device uint4* w4_tile;
  const device uint4* s4_tile;
  const device half2* b2_tile;
  uint cur_sb;
  uint4 sb_s;
  half2 dm;
  uint4 packed;
  uchar2 sm;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    const ulong tile = row_idx >> 6ul;
    const ulong rr = row_idx & 63ul;
    w4_tile = reinterpret_cast<const device uint4*>(w_base) + tile * n_steps * 64ul + rr;
    s4_tile = reinterpret_cast<const device uint4*>(s_base) + tile * n_super * 64ul + rr;
    b2_tile = reinterpret_cast<const device half2*>(b_base) + tile * n_super * 64ul + rr;
    cur_sb = ~0u;
    sb_s = uint4(0u);
    dm = half2(0.0h);
    packed = uint4(0u);
    sm = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    packed = w4_tile[ulong(step) << 6u];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      const ulong sb_off = ulong(sb) << 6u;
      sb_s = s4_tile[sb_off];
      dm = b2_tile[sb_off];
    }
    sm = q4_pf_t64_extract_pair(sb_s, step & 7u);
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    q4_pf_store_q4_32<half>(packed, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q4_regs(packed, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// Q5_K (5b, gs=32, sb=256) — RowMajor
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q5K, Bf16Scales, false> {
  const device uint* w_row;
  const device uchar2* s_row;
  const device half2* b_row;
  uint cur_sb;
  half2 dm;
  uint w0, w1, w2, w3, w4;
  uchar2 sm;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    w_row = w_base + row_idx * (n_steps * 5ul);
    s_row = reinterpret_cast<const device uchar2*>(s_base) + row_idx * n_steps;
    b_row = reinterpret_cast<const device half2*>(b_base) + row_idx * n_super;
    cur_sb = ~0u;
    dm = half2(0.0h);
    w0 = w1 = w2 = w3 = w4 = 0u;
    sm = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    const device uint* wp = w_row + ulong(step) * 5ul;
    w0 = wp[0];
    w1 = wp[1];
    w2 = wp[2];
    w3 = wp[3];
    w4 = wp[4];
    sm = s_row[step];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      dm = b_row[sb];
    }
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    q4_pf_store_u8_32<half>(cw, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// Q5_K (5b, gs=32, sb=256) — OutLayout::Tiled64
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q5K, Bf16Scales, true> {
  const device uint* w_tile;
  const device uint4* s4_tile;
  const device half2* b2_tile;
  uint cur_sb;
  uint4 sb_s;
  half2 dm;
  uint w0, w1, w2, w3, w4;
  uchar2 sm;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    const ulong tile = row_idx >> 6ul;
    const ulong rr = row_idx & 63ul;
    w_tile = w_base + (tile * n_steps * 64ul + rr) * 5ul;
    s4_tile = reinterpret_cast<const device uint4*>(s_base) + tile * n_super * 64ul + rr;
    b2_tile = reinterpret_cast<const device half2*>(b_base) + tile * n_super * 64ul + rr;
    cur_sb = ~0u;
    sb_s = uint4(0u);
    dm = half2(0.0h);
    w0 = w1 = w2 = w3 = w4 = 0u;
    sm = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    const device uint* wp = w_tile + ulong(step) * 320ul;
    w0 = wp[0];
    w1 = wp[1];
    w2 = wp[2];
    w3 = wp[3];
    w4 = wp[4];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      const ulong sb_off = ulong(sb) << 6u;
      sb_s = s4_tile[sb_off];
      dm = b2_tile[sb_off];
    }
    sm = q4_pf_t64_extract_pair(sb_s, step & 7u);
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    q4_pf_store_u8_32<half>(cw, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = float(dm.x) * float(sm.x);
    const float bi = -(float(dm.y) * float(sm.y));
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// Q6_K (6b, gs=16, sb=256, signed int8 sc0/sc1 per 32-step, f16 d per 256-sb) — RowMajor
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q6K, Bf16Scales, false> {
  const device uint2* w2;
  const device uchar2* s_row;
  const device half* b_row;
  uint cur_sb;
  float df;
  uint2 p0;
  uint2 p1;
  uint2 p2;
  uchar2 sc_u;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    w2 = reinterpret_cast<const device uint2*>(w_base + row_idx * (n_steps * 6ul));
    s_row = reinterpret_cast<const device uchar2*>(s_base) + row_idx * n_steps;
    b_row = reinterpret_cast<const device half*>(b_base) + row_idx * n_super;
    cur_sb = ~0u;
    df = 0.0f;
    p0 = uint2(0u);
    p1 = uint2(0u);
    p2 = uint2(0u);
    sc_u = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    const ulong off = ulong(step) * 3ul;
    p0 = w2[off];
    p1 = w2[off + 1ul];
    p2 = w2[off + 2ul];
    sc_u = s_row[step];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      df = float(b_row[sb]);
    }
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc0 = df * float(as_type<char>(sc_u.x));
    const float sc1 = df * float(as_type<char>(sc_u.y));
    uchar4 cw[8];
    q4_pf_unpack_q6_32(p0, p1, p2, cw);
    q4_pf_store_q6_32<half>(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc0 = df * float(as_type<char>(sc_u.x));
    const float sc1 = df * float(as_type<char>(sc_u.y));
    uchar4 cw[8];
    q4_pf_unpack_q6_32(p0, p1, p2, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    const float d0_lo =
        (dot(float4(cw[0]), xv0[0]) + dot(float4(cw[1]), xv0[1])) +
        (dot(float4(cw[2]), xv0[2]) + dot(float4(cw[3]), xv0[3]));
    const float d0_hi =
        (dot(float4(cw[4]), xv1[0]) + dot(float4(cw[5]), xv1[1])) +
        (dot(float4(cw[6]), xv1[2]) + dot(float4(cw[7]), xv1[3]));
    a0 += fma(sc0, d0_lo - 32.0f * q4_pf_sum_bf16_16(xv0),
              sc1 * (d0_hi - 32.0f * q4_pf_sum_bf16_16(xv1)));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      const float d1_lo =
          (dot(float4(cw[0]), xv0[0]) + dot(float4(cw[1]), xv0[1])) +
          (dot(float4(cw[2]), xv0[2]) + dot(float4(cw[3]), xv0[3]));
      const float d1_hi =
          (dot(float4(cw[4]), xv1[0]) + dot(float4(cw[5]), xv1[1])) +
          (dot(float4(cw[6]), xv1[2]) + dot(float4(cw[7]), xv1[3]));
      a1 += fma(sc0, d1_lo - 32.0f * q4_pf_sum_bf16_16(xv0),
                sc1 * (d1_hi - 32.0f * q4_pf_sum_bf16_16(xv1)));
    }
  }
};

// Q6_K (6b, gs=16, sb=256) — OutLayout::Tiled64
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_Q6K, Bf16Scales, true> {
  const device uint2* w2_tile;
  const device uint4* s4_tile;
  const device half* b_tile;
  uint cur_sb;
  uint4 sb_s;
  float df;
  uint2 p0;
  uint2 p1;
  uint2 p2;
  uchar2 sc_u;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    const ulong n_super = ulong(K >> 8u);
    const ulong tile = row_idx >> 6ul;
    const ulong rr = row_idx & 63ul;
    w2_tile = reinterpret_cast<const device uint2*>(w_base) + (tile * n_steps * 64ul + rr) * 3ul;
    s4_tile = reinterpret_cast<const device uint4*>(s_base) + tile * n_super * 64ul + rr;
    b_tile = reinterpret_cast<const device half*>(b_base) + tile * n_super * 64ul + rr;
    cur_sb = ~0u;
    sb_s = uint4(0u);
    df = 0.0f;
    p0 = uint2(0u);
    p1 = uint2(0u);
    p2 = uint2(0u);
    sc_u = uchar2(0u);
  }

  inline void prefetch(uint step) thread {
    const ulong off = ulong(step) * 192ul;
    p0 = w2_tile[off];
    p1 = w2_tile[off + 1ul];
    p2 = w2_tile[off + 2ul];
    const uint sb = step >> 3u;
    if (sb != cur_sb) {
      cur_sb = sb;
      const ulong sb_off = ulong(sb) << 6u;
      sb_s = s4_tile[sb_off];
      df = float(b_tile[sb_off]);
    }
    sc_u = q4_pf_t64_extract_pair(sb_s, step & 7u);
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc0 = df * float(as_type<char>(sc_u.x));
    const float sc1 = df * float(as_type<char>(sc_u.y));
    uchar4 cw[8];
    q4_pf_unpack_q6_32(p0, p1, p2, cw);
    q4_pf_store_q6_32<half>(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc0 = df * float(as_type<char>(sc_u.x));
    const float sc1 = df * float(as_type<char>(sc_u.y));
    uchar4 cw[8];
    q4_pf_unpack_q6_32(p0, p1, p2, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    const float d0_lo =
        (dot(float4(cw[0]), xv0[0]) + dot(float4(cw[1]), xv0[1])) +
        (dot(float4(cw[2]), xv0[2]) + dot(float4(cw[3]), xv0[3]));
    const float d0_hi =
        (dot(float4(cw[4]), xv1[0]) + dot(float4(cw[5]), xv1[1])) +
        (dot(float4(cw[6]), xv1[2]) + dot(float4(cw[7]), xv1[3]));
    a0 += fma(sc0, d0_lo - 32.0f * q4_pf_sum_bf16_16(xv0),
              sc1 * (d0_hi - 32.0f * q4_pf_sum_bf16_16(xv1)));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      const float d1_lo =
          (dot(float4(cw[0]), xv0[0]) + dot(float4(cw[1]), xv0[1])) +
          (dot(float4(cw[2]), xv0[2]) + dot(float4(cw[3]), xv0[3]));
      const float d1_hi =
          (dot(float4(cw[4]), xv1[0]) + dot(float4(cw[5]), xv1[1])) +
          (dot(float4(cw[6]), xv1[2]) + dot(float4(cw[7]), xv1[3]));
      a1 += fma(sc0, d1_lo - 32.0f * q4_pf_sum_bf16_16(xv0),
                sc1 * (d1_hi - 32.0f * q4_pf_sum_bf16_16(xv1)));
    }
  }
};

// Affine Q5 (Q5_1, 5b, gs=32)
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_AFFINE_Q5_G32, Bf16Scales, false> {
  const device uint* w_row;
  const device ushort* s_row;
  const device ushort* b_row;
  uint w0, w1, w2, w3, w4;
  ushort sc_raw;
  ushort bi_raw;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    w_row = w_base + row_idx * (n_steps * 5ul);
    s_row = reinterpret_cast<const device ushort*>(s_base) + row_idx * n_steps;
    b_row = b_base + row_idx * n_steps;
    w0 = w1 = w2 = w3 = w4 = 0u;
    sc_raw = 0u;
    bi_raw = 0u;
  }

  inline void prefetch(uint step) thread {
    const device uint* wp = w_row + ulong(step) * 5ul;
    w0 = wp[0];
    w1 = wp[1];
    w2 = wp[2];
    w3 = wp[3];
    w4 = wp[4];
    sc_raw = s_row[step];
    bi_raw = b_row[step];
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = q4_pf_read_16_t<Bf16Scales>(sc_raw);
    const float bi = q4_pf_read_16_t<Bf16Scales>(bi_raw);
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    q4_pf_store_u8_32<half>(cw, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = q4_pf_read_16_t<Bf16Scales>(sc_raw);
    const float bi = q4_pf_read_16_t<Bf16Scales>(bi_raw);
    uchar4 cw[8];
    q4_pf_unpack_q5_32(w0, w1, w2, w3, w4, cw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// Affine Q8 (Q8_0 with bias, 8b, gs=32)
template <bool Bf16Scales>
struct Q4PfUnitLoader<Q4_PF_FMT_AFFINE_Q8_G32, Bf16Scales, false> {
  const device uint4* w4;
  const device ushort* s_row;
  const device ushort* b_row;
  uint4 p0;
  uint4 p1;
  ushort sc_raw;
  ushort bi_raw;

  Q4PfUnitLoader(
      const device uint* w_base,
      const device uchar* s_base,
      const device ushort* b_base,
      ulong row_idx,
      uint K) {
    const ulong n_steps = ulong(K >> 5u);
    w4 = reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 8ul));
    s_row = reinterpret_cast<const device ushort*>(s_base) + row_idx * n_steps;
    b_row = b_base + row_idx * n_steps;
    p0 = uint4(0u);
    p1 = uint4(0u);
    sc_raw = 0u;
    bi_raw = 0u;
  }

  inline void prefetch(uint step) thread {
    p0 = w4[step * 2u];
    p1 = w4[step * 2u + 1u];
    sc_raw = s_row[step];
    bi_raw = b_row[step];
  }

  inline void stage_half(threadgroup half* dst) const thread {
    const float sc = q4_pf_read_16_t<Bf16Scales>(sc_raw);
    const float bi = q4_pf_read_16_t<Bf16Scales>(bi_raw);
    q4_pf_store_q8_32<half>(p0, p1, sc, bi, dst);
  }

  inline void dot_step(
      const device bfloat* x0,
      const device bfloat* x1,
      uint live_rows,
      uint k0,
      thread float& a0,
      thread float& a1) const thread {
    const float sc = q4_pf_read_16_t<Bf16Scales>(sc_raw);
    const float bi = q4_pf_read_16_t<Bf16Scales>(bi_raw);
    float4 xv0[4], xv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    a0 += fma(sc, q4_pf_dot_q8_32(p0, p1, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, xv0, xv1);
      a1 += fma(sc, q4_pf_dot_q8_32(p0, p1, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
    }
  }
};

// ============================================================================
// Runtime-Dispatched All-Format Stage & Column-Dot Helpers (All 10 Formats)
// ============================================================================

template <typename DstT>
inline void q4_pf_stage32_any(
    uint fmt_word,
    bool is_t64,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint step,
    threadgroup DstT* dst) {
  const uint fmt = fmt_word & Q4_PF_FMT_MASK;
  const bool bf16 = (fmt_word & Q4_PF_FMT_BF16_SCALES) != 0u;
  const ulong n_steps = ulong(K >> 5u);
  const ulong n_super = ulong(K >> 8u);

  switch (fmt) {
    case Q4_PF_FMT_Q4K: {
      uint4 packed;
      uchar2 sm;
      half2 dm;
      if (is_t64) {
        const ulong t_tile = row_idx >> 6ul;
        const ulong t_rr = row_idx & 63ul;
        const ulong w_elem = (t_tile * n_steps + ulong(step)) * 64ul + t_rr;
        const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
        packed = reinterpret_cast<const device uint4*>(w_base)[w_elem];
        sm = q4_pf_t64_extract_pair(
            reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
        dm = reinterpret_cast<const device half2*>(b_base)[sb_off];
      } else {
        const device uint4* w4 =
            reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 4ul));
        packed = w4[step];
        sm = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps + step];
        dm = reinterpret_cast<const device half2*>(b_base)[row_idx * n_super + (step >> 3u)];
      }
      const float sc = float(dm.x) * float(sm.x);
      const float bi = -(float(dm.y) * float(sm.y));
      q4_pf_store_q4_32<DstT>(packed, sc, bi, dst);
      break;
    }
    case Q4_PF_FMT_Q5K: {
      const device uint* wp;
      uchar2 sm;
      half2 dm;
      if (is_t64) {
        const ulong t_tile = row_idx >> 6ul;
        const ulong t_rr = row_idx & 63ul;
        const ulong w_elem = (t_tile * n_steps + ulong(step)) * 64ul + t_rr;
        const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
        wp = w_base + w_elem * 5ul;
        sm = q4_pf_t64_extract_pair(
            reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
        dm = reinterpret_cast<const device half2*>(b_base)[sb_off];
      } else {
        wp = w_base + (row_idx * n_steps + step) * 5ul;
        sm = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps + step];
        dm = reinterpret_cast<const device half2*>(b_base)[row_idx * n_super + (step >> 3u)];
      }
      const float sc = float(dm.x) * float(sm.x);
      const float bi = -(float(dm.y) * float(sm.y));
      uchar4 cw[8];
      q4_pf_unpack_q5_32(wp[0], wp[1], wp[2], wp[3], wp[4], cw);
      q4_pf_store_u8_32<DstT>(cw, sc, bi, dst);
      break;
    }
    case Q4_PF_FMT_Q6K: {
      const device uint2* w2;
      uchar2 sc_u;
      float df;
      if (is_t64) {
        const ulong t_tile = row_idx >> 6ul;
        const ulong t_rr = row_idx & 63ul;
        const ulong w_elem = (t_tile * n_steps + ulong(step)) * 64ul + t_rr;
        const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
        w2 = reinterpret_cast<const device uint2*>(w_base) + w_elem * 3ul;
        sc_u = q4_pf_t64_extract_pair(
            reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
        df = float(reinterpret_cast<const device half*>(b_base)[sb_off]);
      } else {
        w2 = reinterpret_cast<const device uint2*>(w_base + (row_idx * n_steps + step) * 6ul);
        sc_u = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps + step];
        df = float(
            reinterpret_cast<const device half*>(b_base)[row_idx * n_super + (step >> 3u)]);
      }
      const float sc0 = df * float(as_type<char>(sc_u.x));
      const float sc1 = df * float(as_type<char>(sc_u.y));
      uchar4 cw[8];
      q4_pf_unpack_q6_32(w2[0], w2[1], w2[2], cw);
      q4_pf_store_q6_32<DstT>(cw, sc0, -32.0f * sc0, sc1, -32.0f * sc1, dst);
      break;
    }
    case Q4_PF_FMT_AFFINE_Q4_G32:
    case Q4_PF_FMT_AFFINE_Q4_G64: {
      const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q4_G64);
      const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps;
      const uint g = g64 ? (step >> 1u) : step;
      const device uint4* w4 =
          reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 4ul));
      const ulong sb_idx = row_idx * n_grp + g;
      const float sc =
          q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
      const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
      q4_pf_store_q4_32<DstT>(w4[step], sc, bi, dst);
      break;
    }
    case Q4_PF_FMT_AFFINE_Q5_G32:
    case Q4_PF_FMT_AFFINE_Q5_G64: {
      const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q5_G64);
      const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps;
      const uint g = g64 ? (step >> 1u) : step;
      const device uint* wp = w_base + (row_idx * n_steps + step) * 5ul;
      const ulong sb_idx = row_idx * n_grp + g;
      const float sc =
          q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
      const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
      uchar4 cw[8];
      q4_pf_unpack_q5_32(wp[0], wp[1], wp[2], wp[3], wp[4], cw);
      q4_pf_store_u8_32<DstT>(cw, sc, bi, dst);
      break;
    }
    case Q4_PF_FMT_AFFINE_Q8_G32:
    case Q4_PF_FMT_AFFINE_Q8_G64: {
      const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q8_G64);
      const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps;
      const uint g = g64 ? (step >> 1u) : step;
      const device uint4* w4 =
          reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 8ul));
      const ulong sb_idx = row_idx * n_grp + g;
      const float sc =
          q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
      const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
      q4_pf_store_q8_32<DstT>(w4[step * 2u], w4[step * 2u + 1u], sc, bi, dst);
      break;
    }
    case Q4_PF_FMT_Q8_0_SYM_G32:
    default: {
      const device uint4* w4 =
          reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps * 8ul));
      const float sc = q4_pf_read_16(
          reinterpret_cast<const device ushort*>(s_base)[row_idx * n_steps + step], bf16);
      q4_pf_store_q8sym_32<DstT>(w4[step * 2u], w4[step * 2u + 1u], sc, dst);
      break;
    }
  }
}

__attribute__((noinline)) void q4_pf_col_dot_any(
    uint fmt_word,
    bool is_t64,
    const device bfloat* x0,
    const device bfloat* x1,
    uint live_rows,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    thread float& a0,
    thread float& a1) {
  a0 = 0.0f;
  a1 = 0.0f;
  const uint fmt = fmt_word & Q4_PF_FMT_MASK;
  const bool bf16 = (fmt_word & Q4_PF_FMT_BF16_SCALES) != 0u;
  const uint n_steps = K >> 5u;
  const ulong n_steps_u = ulong(n_steps);
  const ulong n_super = ulong(K >> 8u);
  const ulong t_tile = row_idx >> 6ul;
  const ulong t_rr = row_idx & 63ul;

  for (uint step = 0u; step < n_steps; ++step) {
    const uint k0 = step << 5u;
    float4 xv0[4], xv1[4];
    float4 yv0[4], yv1[4];
    q4_pf_load_bf16_32(x0 + k0, xv0, xv1);
    if (live_rows > 1u) {
      q4_pf_load_bf16_32(x1 + k0, yv0, yv1);
    }

    switch (fmt) {
      case Q4_PF_FMT_Q4K: {
        uint4 packed;
        uchar2 sm;
        half2 dm;
        if (is_t64) {
          const ulong w_elem = (t_tile * n_steps_u + ulong(step)) * 64ul + t_rr;
          const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
          packed = reinterpret_cast<const device uint4*>(w_base)[w_elem];
          sm = q4_pf_t64_extract_pair(
              reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
          dm = reinterpret_cast<const device half2*>(b_base)[sb_off];
        } else {
          const device uint4* w4 =
              reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps_u * 4ul));
          packed = w4[step];
          sm = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps_u + step];
          dm = reinterpret_cast<const device half2*>(b_base)[row_idx * n_super + (step >> 3u)];
        }
        const float sc = float(dm.x) * float(sm.x);
        const float bi = -(float(dm.y) * float(sm.y));
        uchar4 cw[8];
        q4_pf_unpack_q4_regs(packed, cw);
        a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
        if (live_rows > 1u) {
          a1 += fma(sc, q4_pf_dot_u8_32(cw, yv0, yv1), bi * q4_pf_sum_bf16_32(yv0, yv1));
        }
        break;
      }
      case Q4_PF_FMT_Q5K: {
        const device uint* wp;
        uchar2 sm;
        half2 dm;
        if (is_t64) {
          const ulong w_elem = (t_tile * n_steps_u + ulong(step)) * 64ul + t_rr;
          const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
          wp = w_base + w_elem * 5ul;
          sm = q4_pf_t64_extract_pair(
              reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
          dm = reinterpret_cast<const device half2*>(b_base)[sb_off];
        } else {
          wp = w_base + (row_idx * n_steps_u + step) * 5ul;
          sm = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps_u + step];
          dm = reinterpret_cast<const device half2*>(b_base)[row_idx * n_super + (step >> 3u)];
        }
        const float sc = float(dm.x) * float(sm.x);
        const float bi = -(float(dm.y) * float(sm.y));
        uchar4 cw[8];
        q4_pf_unpack_q5_32(wp[0], wp[1], wp[2], wp[3], wp[4], cw);
        a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
        if (live_rows > 1u) {
          a1 += fma(sc, q4_pf_dot_u8_32(cw, yv0, yv1), bi * q4_pf_sum_bf16_32(yv0, yv1));
        }
        break;
      }
      case Q4_PF_FMT_Q6K: {
        const device uint2* w2;
        uchar2 sc_u;
        float df;
        if (is_t64) {
          const ulong w_elem = (t_tile * n_steps_u + ulong(step)) * 64ul + t_rr;
          const ulong sb_off = (t_tile * n_super + ulong(step >> 3u)) * 64ul + t_rr;
          w2 = reinterpret_cast<const device uint2*>(w_base) + w_elem * 3ul;
          sc_u = q4_pf_t64_extract_pair(
              reinterpret_cast<const device uint4*>(s_base)[sb_off], step & 7u);
          df = float(reinterpret_cast<const device half*>(b_base)[sb_off]);
        } else {
          w2 = reinterpret_cast<const device uint2*>(w_base + (row_idx * n_steps_u + step) * 6ul);
          sc_u = reinterpret_cast<const device uchar2*>(s_base)[row_idx * n_steps_u + step];
          df = float(
              reinterpret_cast<const device half*>(b_base)[row_idx * n_super + (step >> 3u)]);
        }
        const float sc0 = df * float(as_type<char>(sc_u.x));
        const float sc1 = df * float(as_type<char>(sc_u.y));
        uchar4 cw[8];
        q4_pf_unpack_q6_32(w2[0], w2[1], w2[2], cw);
        const float d0_lo =
            (dot(float4(cw[0]), xv0[0]) + dot(float4(cw[1]), xv0[1])) +
            (dot(float4(cw[2]), xv0[2]) + dot(float4(cw[3]), xv0[3]));
        const float d0_hi =
            (dot(float4(cw[4]), xv1[0]) + dot(float4(cw[5]), xv1[1])) +
            (dot(float4(cw[6]), xv1[2]) + dot(float4(cw[7]), xv1[3]));
        a0 += fma(sc0, d0_lo - 32.0f * q4_pf_sum_bf16_16(xv0),
                  sc1 * (d0_hi - 32.0f * q4_pf_sum_bf16_16(xv1)));
        if (live_rows > 1u) {
          const float d1_lo =
              (dot(float4(cw[0]), yv0[0]) + dot(float4(cw[1]), yv0[1])) +
              (dot(float4(cw[2]), yv0[2]) + dot(float4(cw[3]), yv0[3]));
          const float d1_hi =
              (dot(float4(cw[4]), yv1[0]) + dot(float4(cw[5]), yv1[1])) +
              (dot(float4(cw[6]), yv1[2]) + dot(float4(cw[7]), yv1[3]));
          a1 += fma(sc0, d1_lo - 32.0f * q4_pf_sum_bf16_16(yv0),
                    sc1 * (d1_hi - 32.0f * q4_pf_sum_bf16_16(yv1)));
        }
        break;
      }
      case Q4_PF_FMT_AFFINE_Q4_G32:
      case Q4_PF_FMT_AFFINE_Q4_G64: {
        const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q4_G64);
        const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps_u;
        const uint g = g64 ? (step >> 1u) : step;
        const device uint4* w4 =
            reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps_u * 4ul));
        const ulong sb_idx = row_idx * n_grp + g;
        const float sc =
            q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
        const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
        uchar4 cw[8];
        q4_pf_unpack_q4_regs(w4[step], cw);
        a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
        if (live_rows > 1u) {
          a1 += fma(sc, q4_pf_dot_u8_32(cw, yv0, yv1), bi * q4_pf_sum_bf16_32(yv0, yv1));
        }
        break;
      }
      case Q4_PF_FMT_AFFINE_Q5_G32:
      case Q4_PF_FMT_AFFINE_Q5_G64: {
        const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q5_G64);
        const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps_u;
        const uint g = g64 ? (step >> 1u) : step;
        const device uint* wp = w_base + (row_idx * n_steps_u + step) * 5ul;
        const ulong sb_idx = row_idx * n_grp + g;
        const float sc =
            q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
        const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
        uchar4 cw[8];
        q4_pf_unpack_q5_32(wp[0], wp[1], wp[2], wp[3], wp[4], cw);
        a0 += fma(sc, q4_pf_dot_u8_32(cw, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
        if (live_rows > 1u) {
          a1 += fma(sc, q4_pf_dot_u8_32(cw, yv0, yv1), bi * q4_pf_sum_bf16_32(yv0, yv1));
        }
        break;
      }
      case Q4_PF_FMT_AFFINE_Q8_G32:
      case Q4_PF_FMT_AFFINE_Q8_G64: {
        const bool g64 = (fmt == Q4_PF_FMT_AFFINE_Q8_G64);
        const ulong n_grp = g64 ? ulong(K >> 6u) : n_steps_u;
        const uint g = g64 ? (step >> 1u) : step;
        const device uint4* w4 =
            reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps_u * 8ul));
        const ulong sb_idx = row_idx * n_grp + g;
        const float sc =
            q4_pf_read_16(reinterpret_cast<const device ushort*>(s_base)[sb_idx], bf16);
        const float bi = q4_pf_read_16(b_base[sb_idx], bf16);
        const uint4 p0 = w4[step * 2u];
        const uint4 p1 = w4[step * 2u + 1u];
        a0 += fma(sc, q4_pf_dot_q8_32(p0, p1, xv0, xv1), bi * q4_pf_sum_bf16_32(xv0, xv1));
        if (live_rows > 1u) {
          a1 += fma(sc, q4_pf_dot_q8_32(p0, p1, yv0, yv1), bi * q4_pf_sum_bf16_32(yv0, yv1));
        }
        break;
      }
      case Q4_PF_FMT_Q8_0_SYM_G32:
      default: {
        const device uint4* w4 =
            reinterpret_cast<const device uint4*>(w_base + row_idx * (n_steps_u * 8ul));
        const float sc = q4_pf_read_16(
            reinterpret_cast<const device ushort*>(s_base)[row_idx * n_steps_u + step], bf16);
        const uint4 p0 = w4[step * 2u];
        const uint4 p1 = w4[step * 2u + 1u];
        a0 += sc * q4_pf_dot_q8sym_32(p0, p1, xv0, xv1);
        if (live_rows > 1u) {
          a1 += sc * q4_pf_dot_q8sym_32(p0, p1, yv0, yv1);
        }
        break;
      }
    }
  }
}

template <uint Fmt, bool Bf16Scales, bool Tiled64 = false>
__attribute__((noinline)) void q4_pf_col_dot_typed(
    const device bfloat* x0,
    const device bfloat* x1,
    uint live_rows,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    thread float& a0,
    thread float& a1) {
  a0 = 0.0f;
  a1 = 0.0f;
  const uint n_steps = K >> 5u;
  Q4PfUnitLoader<Fmt, Bf16Scales, Tiled64> loader(w_base, s_base, b_base, row_idx, K);
  for (uint step = 0u; step < n_steps; ++step) {
    loader.prefetch(step);
    loader.dot_step(x0, x1, live_rows, step << 5u, a0, a1);
  }
}

// ============================================================================
// Metal 4.0 NAX Staged Tile Helpers (bfloat x half -> float, 8 KiB TG SRAM)
// ============================================================================
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

template <uint Fmt, bool Bf16Scales, bool Tiled64, ushort R>
inline void q4_pf_nax_staged_tile_typed(
    device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    threadgroup half* my_stage,
    uint lane,
    uint live_rows,
    bool park_bf16,
    device bfloat* direct_out,
    ulong out_row_stride,
    uint out_col_origin) {
  constexpr auto desc = matmul2d_descriptor(
      R, kQ4PfCols, kQ4PfStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), int(R)}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{int(kQ4PfStep), int(kQ4PfCols)},
      array<int, 2>{1, int(kQ4PfStep)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + kQ4PfStageElems, dextents<int, 2>{int(kQ4PfStep), int(kQ4PfCols)},
      array<int, 2>{1, int(kQ4PfStep)});
  auto a0 = at.template slice<kQ4PfStep, R>(0, 0);
  auto b0 = bt0.template slice<kQ4PfStep, kQ4PfCols>(0, 0);
  auto b1 = bt1.template slice<kQ4PfStep, kQ4PfCols>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  Q4PfUnitLoader<Fmt, Bf16Scales, Tiled64> loader(w_base, s_base, b_base, row_idx, K);
  if (n_steps > 0u) {
    loader.prefetch(0u);
  }
  for (uint step = 0u; step < n_steps; ++step) {
    const uint buf = step & 1u;
    loader.stage_half(my_stage + buf * kQ4PfStageElems + lane * kQ4PfStep);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (step + 1u < n_steps) {
      loader.prefetch(step + 1u);
    }
    auto av = at.template slice<kQ4PfStep, R>(int(step * kQ4PfStep), 0);
    if (buf) {
      op.run(av, b1, acc);
    } else {
      op.run(av, b0, acc);
    }
  }

  if (park_bf16) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* park = reinterpret_cast<threadgroup bfloat*>(my_stage);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      park[uint(idx[1]) * kQ4PfCols + uint(idx[0])] = bfloat(float(acc[i]));
    }
    return;
  }

  // Down projection store: fast direct cooperative store for full tiles (Splash:
  // avoids per-element branch divergence), parked coalesced store for partial tiles.
  if (live_rows == uint(R)) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      direct_out[ulong(idx[1]) * out_row_stride + out_col_origin + uint(idx[0])] =
          bfloat(float(acc[i]));
    }
    return;
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* park = reinterpret_cast<threadgroup bfloat*>(my_stage);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    park[uint(idx[1]) * kQ4PfCols + uint(idx[0])] = bfloat(float(acc[i]));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0u; r < live_rows; ++r) {
    direct_out[ulong(r) * out_row_stride + out_col_origin + lane] =
        park[r * kQ4PfCols + lane];
  }
}

template <ushort R>
__attribute__((noinline)) void q4_pf_nax_staged_tile_any(
    uint fmt_word,
    bool is_t64,
    device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    threadgroup half* my_stage,
    uint lane,
    uint live_rows,
    bool park_bf16,
    device bfloat* direct_out,
    ulong out_row_stride,
    uint out_col_origin) {
  constexpr auto desc = matmul2d_descriptor(
      R, kQ4PfCols, kQ4PfStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;

  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), int(R)}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{int(kQ4PfStep), int(kQ4PfCols)},
      array<int, 2>{1, int(kQ4PfStep)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + kQ4PfStageElems, dextents<int, 2>{int(kQ4PfStep), int(kQ4PfCols)},
      array<int, 2>{1, int(kQ4PfStep)});
  auto a0 = at.template slice<kQ4PfStep, R>(0, 0);
  auto b0 = bt0.template slice<kQ4PfStep, kQ4PfCols>(0, 0);
  auto b1 = bt1.template slice<kQ4PfStep, kQ4PfCols>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  for (uint step = 0u; step < n_steps; ++step) {
    const uint buf = step & 1u;
    q4_pf_stage32_any<half>(
        fmt_word, is_t64, w_base, s_base, b_base, row_idx, K, step,
        my_stage + buf * kQ4PfStageElems + lane * kQ4PfStep);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto av = at.template slice<kQ4PfStep, R>(int(step * kQ4PfStep), 0);
    if (buf) {
      op.run(av, b1, acc);
    } else {
      op.run(av, b0, acc);
    }
  }

  if (park_bf16) {
    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup bfloat* park = reinterpret_cast<threadgroup bfloat*>(my_stage);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      park[uint(idx[1]) * kQ4PfCols + uint(idx[0])] = bfloat(float(acc[i]));
    }
    return;
  }

  if (live_rows == uint(R)) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      direct_out[ulong(idx[1]) * out_row_stride + out_col_origin + uint(idx[0])] =
          bfloat(float(acc[i]));
    }
    return;
  }

  simdgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup bfloat* park = reinterpret_cast<threadgroup bfloat*>(my_stage);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    park[uint(idx[1]) * kQ4PfCols + uint(idx[0])] = bfloat(float(acc[i]));
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = 0u; r < live_rows; ++r) {
    direct_out[ulong(r) * out_row_stride + out_col_origin + lane] =
        park[r * kQ4PfCols + lane];
  }
}

template <uint RoutedFmt, bool Dedicated>
inline void q4_pf_gu_nax_body(
    device bfloat* x,
    device bfloat* grouped_x,
    device const bfloat* sigmoid_table,
    device const Q4PrefillMoeTile* tiles,
    device const Q4PrefillMoeTileCount* tile_count,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const ushort* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const ushort* ru_b,
    device const uint* sg_w,
    device const uchar* sg_s,
    device const ushort* sg_b,
    device const uint* su_w,
    device const uchar* su_s,
    device const ushort* su_b,
    device bfloat* mid_routed,
    device bfloat* mid_shared,
    constant Q4PrefillMoeParams& p,
    threadgroup half* stage,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= tile_count->total_tiles) return;
  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint tile_N = is_shared ? p.shared_intermediate : p.intermediate;
  const uint origin = group.x * kQ4PfCols;
  if (origin >= tile_N) return;

  const uint K = p.hidden;
  const bool is_up = (sg == 1u);
  const bool is_fused = is_shared
      ? ((p.flags & Q4_PF_FLAG_SHARED_FUSED_GU) != 0u)
      : ((p.flags & Q4_PF_FLAG_ROUTED_FUSED_GU) != 0u);

  const device uint* w_ptr;
  const device uchar* s_ptr;
  const device ushort* b_ptr;
  ulong row_idx;
  if (is_shared) {
    if (is_fused || !is_up) {
      w_ptr = sg_w;
      s_ptr = sg_s;
      b_ptr = sg_b;
    } else {
      w_ptr = su_w;
      s_ptr = su_s;
      b_ptr = su_b;
    }
    row_idx = ulong(is_fused && is_up ? tile_N : 0u) + ulong(origin + lane);
  } else {
    if (is_fused || !is_up) {
      w_ptr = rg_w;
      s_ptr = rg_s;
      b_ptr = rg_b;
    } else {
      w_ptr = ru_w;
      s_ptr = ru_s;
      b_ptr = ru_b;
    }
    const ulong exp_stride = is_fused ? (2ul * ulong(tile_N)) : ulong(tile_N);
    const ulong up_off = (is_fused && is_up) ? ulong(tile_N) : 0ul;
    row_idx = ulong(tile.expert_slot) * exp_stride + up_off + ulong(origin + lane);
  }

  device bfloat* x_tile = is_shared
      ? (((tile.flags & Q4_PF_TILE_SHARED_TAIL) != 0u)
             ? (grouped_x + ulong(p.shared_tail_base) * K)
             : (x + ulong(tile.row_start) * K))
      : (grouped_x + ulong(tile.row_start) * K);
  device bfloat* mid_dst = is_shared ? mid_shared : mid_routed;
  const uint total_buf_rows = is_shared ? p.rows : tile_count->routed_rows;
  const uint fmt_word = is_shared ? p.shared_gu_fmt : p.routed_gu_fmt;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagGuT64) != 0u);
  constexpr bool kRoutedCanT64 =
      (RoutedFmt == Q4_PF_FMT_Q4K || RoutedFmt == Q4_PF_FMT_Q5K || RoutedFmt == Q4_PF_FMT_Q6K);

  // Fast register column GEMV for cold experts (1..2 live rows).
  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_col_dot_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_col_dot_typed<RoutedFmt, false, true>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        } else {
          q4_pf_col_dot_typed<RoutedFmt, false, false>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        }
      } else {
        q4_pf_col_dot_typed<RoutedFmt, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      }
    } else {
      q4_pf_col_dot_any(
          fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    }
    threadgroup bfloat* gate_park = reinterpret_cast<threadgroup bfloat*>(stage);
    if (!is_up) {
      gate_park[lane] = bfloat(a0);
      if (tile.live_rows > 1u) {
        gate_park[32u + lane] = bfloat(a1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up) {
      const bfloat g0 = gate_park[lane];
      mid_dst[ulong(tile.row_start) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(g0, bfloat(a0), sigmoid_table)
          : q4_pf_routed_swiglu(g0, bfloat(a0));
      if (tile.live_rows > 1u) {
        const bfloat g1 = gate_park[32u + lane];
        mid_dst[ulong(tile.row_start + 1u) * tile_N + origin + lane] = is_shared
            ? q4_pf_shared_swiglu(g1, bfloat(a1), sigmoid_table)
            : q4_pf_routed_swiglu(g1, bfloat(a1));
      }
    }
    // Zero slack rows past `total_buf_rows` when this unique final tile took
    // `ALLOW_COL`, so any earlier NAX tile whose `mma_rows` overhangs
    // `total_buf_rows` never reads uninitialized tail memory in down.
    if (tile.row_start + tile.live_rows == total_buf_rows && tile.live_rows < kQ4PfBM) {
      const uint slack = kQ4PfBM - tile.live_rows;
      for (uint r = sg; r < slack; r += 2u) {
        mid_dst[ulong(total_buf_rows + r) * tile_N + origin + lane] = bfloat(0.0f);
      }
    }
    return;
  }

  threadgroup half* my_stage = stage + sg * kQ4PfSgStage;
  const uint mma_rows = q4_pf_matmul_rows(tile.live_rows, kQ4PfBM);

  auto dispatch_r = [&](auto r_tag) {
    constexpr ushort R = decltype(r_tag)::value;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_nax_staged_tile_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, true, nullptr, 0ul, 0u);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, true, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, true, nullptr, 0ul, 0u);
        } else {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, true, nullptr, 0ul, 0u);
        }
      } else {
        q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, true, nullptr, 0ul, 0u);
      }
    } else {
      q4_pf_nax_staged_tile_any<R>(
          fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
          tile.live_rows, true, nullptr, 0ul, 0u);
    }
  };

  if (mma_rows == 8u) {
    dispatch_r(integral_constant<ushort, 8>{});
  } else if (mma_rows == 16u) {
    dispatch_r(integral_constant<ushort, 16>{});
  } else {
    dispatch_r(integral_constant<ushort, 32>{});
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const bfloat* gate_park = reinterpret_cast<threadgroup const bfloat*>(stage);
  threadgroup const bfloat* up_park =
      reinterpret_cast<threadgroup const bfloat*>(stage + kQ4PfSgStage);

  for (uint r = sg; r < tile.live_rows; r += 2u) {
    const bfloat gv = gate_park[r * kQ4PfCols + lane];
    const bfloat uv = up_park[r * kQ4PfCols + lane];
    mid_dst[ulong(tile.row_start + r) * tile_N + origin + lane] = is_shared
        ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
        : q4_pf_routed_swiglu(gv, uv);
  }
  // Zero slack rows past the final live row of mid_dst so down's matmul2d
  // (including any earlier NAX tile whose `mma_rows` overhangs `total_buf_rows`)
  // never reads uninitialized tail memory.
  if (tile.row_start + tile.live_rows == total_buf_rows && tile.live_rows < kQ4PfBM) {
    const uint slack = kQ4PfBM - tile.live_rows;
    for (uint r = sg; r < slack; r += 2u) {
      mid_dst[ulong(total_buf_rows + r) * tile_N + origin + lane] = bfloat(0.0f);
    }
  }
}

template <uint RoutedFmt, bool Dedicated>
inline void q4_pf_dn_nax_body(
    device bfloat* mid_routed,
    device bfloat* mid_shared,
    device const Q4PrefillMoeTile* tiles,
    device const Q4PrefillMoeTileCount* tile_count,
    device const uint* rd_w,
    device const uchar* rd_s,
    device const ushort* rd_b,
    device const uint* sd_w,
    device const uchar* sd_s,
    device const ushort* sd_b,
    device bfloat* down_routed,
    device bfloat* down_shared,
    constant Q4PrefillMoeParams& p,
    threadgroup half* stage,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= tile_count->total_tiles) return;
  const uint H = p.hidden;
  const uint origin = group.x * 64u + sg * kQ4PfCols;
  if (origin >= H) return; // Zero threadgroup_barriers in down -> safe per-SG early return!

  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint K = is_shared ? p.shared_intermediate : p.intermediate;
  const uint fmt_word = is_shared ? p.shared_dn_fmt : p.routed_dn_fmt;

  const device uint* w_ptr = is_shared ? sd_w : rd_w;
  const device uchar* s_ptr = is_shared ? sd_s : rd_s;
  const device ushort* b_ptr = is_shared ? sd_b : rd_b;
  const ulong row_idx = is_shared
      ? ulong(origin + lane)
      : (ulong(tile.expert_slot) * ulong(H) + ulong(origin + lane));

  device bfloat* x_tile =
      (is_shared ? mid_shared : mid_routed) + ulong(tile.row_start) * K;
  device bfloat* y_tile =
      (is_shared ? down_shared : down_routed) + ulong(tile.row_start) * H;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagDnT64) != 0u);
  constexpr bool kRoutedCanT64 =
      (RoutedFmt == Q4_PF_FMT_Q4K || RoutedFmt == Q4_PF_FMT_Q5K || RoutedFmt == Q4_PF_FMT_Q6K);

  // Fast register column GEMV for cold experts (1..2 live rows).
  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_col_dot_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_col_dot_typed<RoutedFmt, false, true>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        } else {
          q4_pf_col_dot_typed<RoutedFmt, false, false>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        }
      } else {
        q4_pf_col_dot_typed<RoutedFmt, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      }
    } else {
      q4_pf_col_dot_any(
          fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    }
    y_tile[origin + lane] = bfloat(a0);
    if (tile.live_rows > 1u) {
      y_tile[ulong(H) + origin + lane] = bfloat(a1);
    }
    return;
  }

  threadgroup half* my_stage = stage + sg * kQ4PfSgStage;
  const uint mma_rows = q4_pf_matmul_rows(tile.live_rows, kQ4PfBM);

  auto dispatch_r = [&](auto r_tag) {
    constexpr ushort R = decltype(r_tag)::value;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_nax_staged_tile_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, false, y_tile, ulong(H), origin);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, true, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, false, y_tile, ulong(H), origin);
        } else {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, false, y_tile, ulong(H), origin);
        }
      } else {
        q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, false, y_tile, ulong(H), origin);
      }
    } else {
      q4_pf_nax_staged_tile_any<R>(
          fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
          tile.live_rows, false, y_tile, ulong(H), origin);
    }
  };

  if (mma_rows == 8u) {
    dispatch_r(integral_constant<ushort, 8>{});
  } else if (mma_rows == 16u) {
    dispatch_r(integral_constant<ushort, 16>{});
  } else {
    dispatch_r(integral_constant<ushort, 32>{});
  }
}

// ============================================================================
// Metal 4.0 NAX BM=64 2-SG Asynchronous Staged Tiles (64 threads, 8 KiB SRAM)
//
// Same 2-SG (64-thread), 8 KiB (`2 * 2048 half`) layout as BM=32 with ZERO
// threadgroup_barriers in the K-loop (simdgroup_barrier only):
//   - Reuses `q4_pf_nax_staged_tile_{typed,any}<R>` with adaptive
//     `R in {8, 16, 32, 48, 64}` (`matmul2d(64, 32, 32)` single NAX op!).
//   - Halves weight DRAM loads and weight dequant ALU vs BM=32 while keeping
//     each SG 100% asynchronous (Gate/Up or Col0/Col1 never lock-step on DRAM).
//   - `R = 64` parked `bfloat` output is `64 * 32 * 2 = 4,096 B == kQ4PfSgStage`
//     (exact byte fit inside each SG's existing 4 KiB half stage!).
//   - Separate kernel entrypoints isolate R=48/64 register allocation from the
//     small-M BM=32 kernels.
// ============================================================================

template <uint RoutedFmt, bool Dedicated>
inline void q4_pf_gu_nax_bm64_body(
    device bfloat* x,
    device bfloat* grouped_x,
    device const bfloat* sigmoid_table,
    device const Q4PrefillMoeTile* tiles,
    device const Q4PrefillMoeTileCount* tile_count,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const ushort* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const ushort* ru_b,
    device const uint* sg_w,
    device const uchar* sg_s,
    device const ushort* sg_b,
    device const uint* su_w,
    device const uchar* su_s,
    device const ushort* su_b,
    device bfloat* mid_routed,
    device bfloat* mid_shared,
    constant Q4PrefillMoeParams& p,
    threadgroup half* stage,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= tile_count->total_tiles) return;
  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint tile_N = is_shared ? p.shared_intermediate : p.intermediate;
  const uint origin = group.x * kQ4PfCols;
  if (origin >= tile_N) return;

  const uint K = p.hidden;
  const bool is_up = (sg == 1u);
  const bool is_fused = is_shared
      ? ((p.flags & Q4_PF_FLAG_SHARED_FUSED_GU) != 0u)
      : ((p.flags & Q4_PF_FLAG_ROUTED_FUSED_GU) != 0u);

  const device uint* w_ptr;
  const device uchar* s_ptr;
  const device ushort* b_ptr;
  ulong row_idx;
  if (is_shared) {
    if (is_fused || !is_up) {
      w_ptr = sg_w;
      s_ptr = sg_s;
      b_ptr = sg_b;
    } else {
      w_ptr = su_w;
      s_ptr = su_s;
      b_ptr = su_b;
    }
    row_idx = ulong(is_fused && is_up ? tile_N : 0u) + ulong(origin + lane);
  } else {
    if (is_fused || !is_up) {
      w_ptr = rg_w;
      s_ptr = rg_s;
      b_ptr = rg_b;
    } else {
      w_ptr = ru_w;
      s_ptr = ru_s;
      b_ptr = ru_b;
    }
    const ulong exp_stride = is_fused ? (2ul * ulong(tile_N)) : ulong(tile_N);
    const ulong up_off = (is_fused && is_up) ? ulong(tile_N) : 0ul;
    row_idx = ulong(tile.expert_slot) * exp_stride + up_off + ulong(origin + lane);
  }

  device bfloat* x_tile = is_shared
      ? (((tile.flags & Q4_PF_TILE_SHARED_TAIL) != 0u)
             ? (grouped_x + ulong(p.shared_tail_base) * K)
             : (x + ulong(tile.row_start) * K))
      : (grouped_x + ulong(tile.row_start) * K);
  device bfloat* mid_dst = is_shared ? mid_shared : mid_routed;
  const uint total_buf_rows = is_shared ? p.rows : tile_count->routed_rows;
  const uint fmt_word = is_shared ? p.shared_gu_fmt : p.routed_gu_fmt;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagGuT64) != 0u);
  constexpr bool kRoutedCanT64 =
      (RoutedFmt == Q4_PF_FMT_Q4K || RoutedFmt == Q4_PF_FMT_Q5K || RoutedFmt == Q4_PF_FMT_Q6K);

  // Fast register column GEMV for cold experts (1..2 live rows).
  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_col_dot_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_col_dot_typed<RoutedFmt, false, true>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        } else {
          q4_pf_col_dot_typed<RoutedFmt, false, false>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        }
      } else {
        q4_pf_col_dot_typed<RoutedFmt, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      }
    } else {
      q4_pf_col_dot_any(
          fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    }
    threadgroup bfloat* gate_park = reinterpret_cast<threadgroup bfloat*>(stage);
    if (!is_up) {
      gate_park[lane] = bfloat(a0);
      if (tile.live_rows > 1u) {
        gate_park[32u + lane] = bfloat(a1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up) {
      const bfloat g0 = gate_park[lane];
      mid_dst[ulong(tile.row_start) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(g0, bfloat(a0), sigmoid_table)
          : q4_pf_routed_swiglu(g0, bfloat(a0));
      if (tile.live_rows > 1u) {
        const bfloat g1 = gate_park[32u + lane];
        mid_dst[ulong(tile.row_start + 1u) * tile_N + origin + lane] = is_shared
            ? q4_pf_shared_swiglu(g1, bfloat(a1), sigmoid_table)
            : q4_pf_routed_swiglu(g1, bfloat(a1));
      }
    }
    if (tile.row_start + tile.live_rows == total_buf_rows && tile.live_rows < kQ4PfBM64) {
      const uint slack = kQ4PfBM64 - tile.live_rows;
      for (uint r = sg; r < slack; r += 2u) {
        mid_dst[ulong(total_buf_rows + r) * tile_N + origin + lane] = bfloat(0.0f);
      }
    }
    return;
  }

  threadgroup half* my_stage = stage + sg * kQ4PfSgStage;
  const uint mma_rows = q4_pf_matmul_rows_bm(tile.live_rows, kQ4PfBM64);

  auto dispatch_r = [&](auto r_tag) {
    constexpr ushort R = decltype(r_tag)::value;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_nax_staged_tile_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, true, nullptr, 0ul, 0u);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, true, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, true, nullptr, 0ul, 0u);
        } else {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, true, nullptr, 0ul, 0u);
        }
      } else {
        q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, true, nullptr, 0ul, 0u);
      }
    } else {
      q4_pf_nax_staged_tile_any<R>(
          fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
          tile.live_rows, true, nullptr, 0ul, 0u);
    }
  };

  if (mma_rows == 8u) {
    dispatch_r(integral_constant<ushort, 8>{});
  } else if (mma_rows == 16u) {
    dispatch_r(integral_constant<ushort, 16>{});
  } else if (mma_rows == 32u) {
    dispatch_r(integral_constant<ushort, 32>{});
  } else if (mma_rows == 48u) {
    dispatch_r(integral_constant<ushort, 48>{});
  } else {
    dispatch_r(integral_constant<ushort, 64>{});
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const bfloat* gate_park = reinterpret_cast<threadgroup const bfloat*>(stage);
  threadgroup const bfloat* up_park =
      reinterpret_cast<threadgroup const bfloat*>(stage + kQ4PfSgStage);

  for (uint r = sg; r < tile.live_rows; r += 2u) {
    const bfloat gv = gate_park[r * kQ4PfCols + lane];
    const bfloat uv = up_park[r * kQ4PfCols + lane];
    mid_dst[ulong(tile.row_start + r) * tile_N + origin + lane] = is_shared
        ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
        : q4_pf_routed_swiglu(gv, uv);
  }
  if (tile.row_start + tile.live_rows == total_buf_rows && tile.live_rows < kQ4PfBM64) {
    const uint slack = kQ4PfBM64 - tile.live_rows;
    for (uint r = sg; r < slack; r += 2u) {
      mid_dst[ulong(total_buf_rows + r) * tile_N + origin + lane] = bfloat(0.0f);
    }
  }
}

template <uint RoutedFmt, bool Dedicated>
inline void q4_pf_dn_nax_bm64_body(
    device bfloat* mid_routed,
    device bfloat* mid_shared,
    device const Q4PrefillMoeTile* tiles,
    device const Q4PrefillMoeTileCount* tile_count,
    device const uint* rd_w,
    device const uchar* rd_s,
    device const ushort* rd_b,
    device const uint* sd_w,
    device const uchar* sd_s,
    device const ushort* sd_b,
    device bfloat* down_routed,
    device bfloat* down_shared,
    constant Q4PrefillMoeParams& p,
    threadgroup half* stage,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= tile_count->total_tiles) return;
  const uint H = p.hidden;
  const uint origin = group.x * 64u + sg * kQ4PfCols;
  if (origin >= H) return; // Zero threadgroup_barriers in down -> safe per-SG early return!

  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint K = is_shared ? p.shared_intermediate : p.intermediate;
  const uint fmt_word = is_shared ? p.shared_dn_fmt : p.routed_dn_fmt;

  const device uint* w_ptr = is_shared ? sd_w : rd_w;
  const device uchar* s_ptr = is_shared ? sd_s : rd_s;
  const device ushort* b_ptr = is_shared ? sd_b : rd_b;
  const ulong row_idx = is_shared
      ? ulong(origin + lane)
      : (ulong(tile.expert_slot) * ulong(H) + ulong(origin + lane));

  device bfloat* x_tile =
      (is_shared ? mid_shared : mid_routed) + ulong(tile.row_start) * K;
  device bfloat* y_tile =
      (is_shared ? down_shared : down_routed) + ulong(tile.row_start) * H;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagDnT64) != 0u);
  constexpr bool kRoutedCanT64 =
      (RoutedFmt == Q4_PF_FMT_Q4K || RoutedFmt == Q4_PF_FMT_Q5K || RoutedFmt == Q4_PF_FMT_Q6K);

  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_col_dot_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_col_dot_typed<RoutedFmt, false, true>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        } else {
          q4_pf_col_dot_typed<RoutedFmt, false, false>(
              x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
        }
      } else {
        q4_pf_col_dot_typed<RoutedFmt, false, false>(
            x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
      }
    } else {
      q4_pf_col_dot_any(
          fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    }
    y_tile[origin + lane] = bfloat(a0);
    if (tile.live_rows > 1u) {
      y_tile[ulong(H) + origin + lane] = bfloat(a1);
    }
    return;
  }

  threadgroup half* my_stage = stage + sg * kQ4PfSgStage;
  const uint mma_rows = q4_pf_matmul_rows_bm(tile.live_rows, kQ4PfBM64);

  auto dispatch_r = [&](auto r_tag) {
    constexpr ushort R = decltype(r_tag)::value;
    if constexpr (Dedicated) {
      if (is_shared) {
        q4_pf_nax_staged_tile_typed<Q4_PF_FMT_AFFINE_Q8_G32, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, false, y_tile, ulong(H), origin);
      } else if constexpr (kRoutedCanT64) {
        if (is_t64) {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, true, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, false, y_tile, ulong(H), origin);
        } else {
          q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
              x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
              tile.live_rows, false, y_tile, ulong(H), origin);
        }
      } else {
        q4_pf_nax_staged_tile_typed<RoutedFmt, false, false, R>(
            x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
            tile.live_rows, false, y_tile, ulong(H), origin);
      }
    } else {
      q4_pf_nax_staged_tile_any<R>(
          fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, my_stage, lane,
          tile.live_rows, false, y_tile, ulong(H), origin);
    }
  };

  if (mma_rows == 8u) {
    dispatch_r(integral_constant<ushort, 8>{});
  } else if (mma_rows == 16u) {
    dispatch_r(integral_constant<ushort, 16>{});
  } else if (mma_rows == 32u) {
    dispatch_r(integral_constant<ushort, 32>{});
  } else if (mma_rows == 48u) {
    dispatch_r(integral_constant<ushort, 48>{});
  } else {
    dispatch_r(integral_constant<ushort, 64>{});
  }
}

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// ============================================================================
// Universal Non-NAX `simdgroup_half8x8 -> float8x8` Fallback Helpers (Metal 3.2+)
// ============================================================================

inline half4 q4_pf_bf4_to_half4_clamped(bfloat4 v) {
  return clamp(half4(v), half4(-65504.0h), half4(65504.0h));
}

inline uint q4_pf_simd_matmul_rows(uint rows) {
  return rows <= 8u ? 8u : rows <= 16u ? 16u : rows <= 24u ? 24u : 32u;
}

template <ushort R>
struct Q4PfSimdXOps;

template <>
struct Q4PfSimdXOps<8> {
  static inline void zero_dead(
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r = tid >> 3u;
    const uint c = (tid & 7u) << 2u;
    if (r >= live_rows) {
      *reinterpret_cast<threadgroup half4*>(stage_x + r * kQ4PfSimdPad + c) = half4(0.0h);
    }
  }

  static inline void load_step(
      const device bfloat* x_tile,
      uint K,
      uint k0,
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r = tid >> 3u;
    if (r < live_rows) {
      const uint c = (tid & 7u) << 2u;
      const bfloat4 v = *reinterpret_cast<const device bfloat4*>(x_tile + ulong(r) * K + k0 + c);
      *reinterpret_cast<threadgroup half4*>(stage_x + r * kQ4PfSimdPad + c) =
          q4_pf_bf4_to_half4_clamped(v);
    }
  }
};

template <>
struct Q4PfSimdXOps<16> {
  static inline void zero_dead(
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r = tid >> 2u;
    const uint c = (tid & 3u) << 3u;
    if (r >= live_rows) {
      threadgroup half4* dst =
          reinterpret_cast<threadgroup half4*>(stage_x + r * kQ4PfSimdPad + c);
      dst[0] = half4(0.0h);
      dst[1] = half4(0.0h);
    }
  }

  static inline void load_step(
      const device bfloat* x_tile,
      uint K,
      uint k0,
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r = tid >> 2u;
    if (r < live_rows) {
      const uint c = (tid & 3u) << 3u;
      const uint4 raw = *reinterpret_cast<const device uint4*>(x_tile + ulong(r) * K + k0 + c);
      threadgroup half4* dst =
          reinterpret_cast<threadgroup half4*>(stage_x + r * kQ4PfSimdPad + c);
      dst[0] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw.xy));
      dst[1] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw.zw));
    }
  }
};

template <>
struct Q4PfSimdXOps<24> {
  static inline void zero_dead(
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r0 = tid >> 2u;
    const uint c0 = (tid & 3u) << 3u;
    if (r0 >= live_rows) {
      threadgroup half4* dst0 =
          reinterpret_cast<threadgroup half4*>(stage_x + r0 * kQ4PfSimdPad + c0);
      dst0[0] = half4(0.0h);
      dst0[1] = half4(0.0h);
    }
    const uint r2 = 16u + (tid >> 3u);
    const uint c2 = (tid & 7u) << 2u;
    if (r2 >= live_rows) {
      *reinterpret_cast<threadgroup half4*>(stage_x + r2 * kQ4PfSimdPad + c2) = half4(0.0h);
    }
  }

  static inline void load_step(
      const device bfloat* x_tile,
      uint K,
      uint k0,
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r0 = tid >> 2u;
    if (r0 < live_rows) {
      const uint c0 = (tid & 3u) << 3u;
      const uint4 raw0 = *reinterpret_cast<const device uint4*>(x_tile + ulong(r0) * K + k0 + c0);
      threadgroup half4* dst0 =
          reinterpret_cast<threadgroup half4*>(stage_x + r0 * kQ4PfSimdPad + c0);
      dst0[0] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw0.xy));
      dst0[1] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw0.zw));
    }
    const uint r2 = 16u + (tid >> 3u);
    if (r2 < live_rows) {
      const uint c2 = (tid & 7u) << 2u;
      const bfloat4 v2 = *reinterpret_cast<const device bfloat4*>(x_tile + ulong(r2) * K + k0 + c2);
      *reinterpret_cast<threadgroup half4*>(stage_x + r2 * kQ4PfSimdPad + c2) =
          q4_pf_bf4_to_half4_clamped(v2);
    }
  }
};

template <>
struct Q4PfSimdXOps<32> {
  static inline void zero_dead(
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r0 = tid >> 2u;
    const uint r1 = r0 + 16u;
    const uint c = (tid & 3u) << 3u;
    if (r0 >= live_rows) {
      threadgroup half4* dst0 =
          reinterpret_cast<threadgroup half4*>(stage_x + r0 * kQ4PfSimdPad + c);
      dst0[0] = half4(0.0h);
      dst0[1] = half4(0.0h);
    }
    if (r1 >= live_rows) {
      threadgroup half4* dst1 =
          reinterpret_cast<threadgroup half4*>(stage_x + r1 * kQ4PfSimdPad + c);
      dst1[0] = half4(0.0h);
      dst1[1] = half4(0.0h);
    }
  }

  static inline void load_step(
      const device bfloat* x_tile,
      uint K,
      uint k0,
      uint live_rows,
      threadgroup half* stage_x,
      uint tid) {
    const uint r0 = tid >> 2u;
    const uint r1 = r0 + 16u;
    const uint c = (tid & 3u) << 3u;
    if (r0 < live_rows) {
      const uint4 raw0 = *reinterpret_cast<const device uint4*>(x_tile + ulong(r0) * K + k0 + c);
      threadgroup half4* dst0 =
          reinterpret_cast<threadgroup half4*>(stage_x + r0 * kQ4PfSimdPad + c);
      dst0[0] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw0.xy));
      dst0[1] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw0.zw));
    }
    if (r1 < live_rows) {
      const uint4 raw1 = *reinterpret_cast<const device uint4*>(x_tile + ulong(r1) * K + k0 + c);
      threadgroup half4* dst1 =
          reinterpret_cast<threadgroup half4*>(stage_x + r1 * kQ4PfSimdPad + c);
      dst1[0] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw1.xy));
      dst1[1] = q4_pf_bf4_to_half4_clamped(as_type<bfloat4>(raw1.zw));
    }
  }
};

template <ushort R>
inline void q4_pf_simd_mma_k32(
    threadgroup const half* stage_x,
    threadgroup const half* my_sw,
    thread simdgroup_float8x8 (&acc)[R / 8][4]) {
  constexpr ushort kRowBlks = R / 8;
#pragma unroll
  for (ushort rk = 0; rk < 4; ++rk) {
    simdgroup_half8x8 a_frag[kRowBlks];
#pragma unroll
    for (ushort rm = 0; rm < kRowBlks; ++rm) {
      simdgroup_load(
          a_frag[rm],
          stage_x + (uint(rm) * 8u) * kQ4PfSimdPad + uint(rk) * 8u,
          kQ4PfSimdPad, ulong2(0u, 0u), false);
    }
    simdgroup_half8x8 b_cur;
    simdgroup_load(b_cur, my_sw + uint(rk) * 8u, kQ4PfSimdPad, ulong2(0u, 0u), true);
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      simdgroup_half8x8 b_nxt;
      if (rn + 1 < 4) {
        simdgroup_load(
            b_nxt,
            my_sw + (uint(rn + 1) * 8u) * kQ4PfSimdPad + uint(rk) * 8u,
            kQ4PfSimdPad, ulong2(0u, 0u), true);
      }
#pragma unroll
      for (ushort rm = 0; rm < kRowBlks; ++rm) {
        simdgroup_multiply_accumulate(acc[rm][rn], a_frag[rm], b_cur, acc[rm][rn]);
      }
      if (rn + 1 < 4) {
        b_cur = b_nxt;
      }
    }
  }
}

template <ushort R, ushort RmBase, ushort Blks>
inline void q4_pf_simd_park_chunk(
    thread const simdgroup_float8x8 (&acc)[R / 8][4],
    threadgroup float* my_sw_f) {
#pragma unroll
  for (ushort bm = 0; bm < Blks; ++bm) {
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      simdgroup_store(
          acc[RmBase + bm][rn],
          my_sw_f + (uint(bm) * 8u) * kQ4PfSimdEpStride + uint(rn) * 8u,
          kQ4PfSimdEpStride, ulong2(0u, 0u), false);
    }
  }
}

template <ushort R>
struct Q4PfSimdEpilogue;

template <>
struct Q4PfSimdEpilogue<8> {
  static inline void run_gu(
      thread const simdgroup_float8x8 (&acc)[1][4],
      threadgroup half* stage_w,
      device bfloat* mid_dst,
      device const bfloat* sigmoid_table,
      bool is_shared,
      uint row_start,
      uint tile_N,
      uint origin,
      uint live_rows,
      uint lane,
      uint sg) {
    threadgroup float* gate_f = reinterpret_cast<threadgroup float*>(stage_w);
    threadgroup float* up_f = reinterpret_cast<threadgroup float*>(stage_w + kQ4PfSimdSwElems);
    threadgroup float* my_f = (sg == 0u) ? gate_f : up_f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<8, 0, 1>(acc, my_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < live_rows; r += 2u) {
      const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
      const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
      mid_dst[ulong(row_start + r) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
          : q4_pf_routed_swiglu(gv, uv);
    }
  }

  static inline void run_dn(
      thread const simdgroup_float8x8 (&acc)[1][4],
      threadgroup half* my_sw,
      device bfloat* y_tile,
      uint H,
      uint origin,
      uint live_rows,
      uint lane) {
    threadgroup float* my_f = reinterpret_cast<threadgroup float*>(my_sw);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<8, 0, 1>(acc, my_f);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < live_rows; ++r) {
      y_tile[ulong(r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
    }
  }
};

template <>
struct Q4PfSimdEpilogue<16> {
  static inline void run_gu(
      thread const simdgroup_float8x8 (&acc)[2][4],
      threadgroup half* stage_w,
      device bfloat* mid_dst,
      device const bfloat* sigmoid_table,
      bool is_shared,
      uint row_start,
      uint tile_N,
      uint origin,
      uint live_rows,
      uint lane,
      uint sg) {
    threadgroup float* gate_f = reinterpret_cast<threadgroup float*>(stage_w);
    threadgroup float* up_f = reinterpret_cast<threadgroup float*>(stage_w + kQ4PfSimdSwElems);
    threadgroup float* my_f = (sg == 0u) ? gate_f : up_f;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<16, 0, 2>(acc, my_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < live_rows; r += 2u) {
      const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
      const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
      mid_dst[ulong(row_start + r) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
          : q4_pf_routed_swiglu(gv, uv);
    }
  }

  static inline void run_dn(
      thread const simdgroup_float8x8 (&acc)[2][4],
      threadgroup half* my_sw,
      device bfloat* y_tile,
      uint H,
      uint origin,
      uint live_rows,
      uint lane) {
    threadgroup float* my_f = reinterpret_cast<threadgroup float*>(my_sw);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<16, 0, 2>(acc, my_f);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < live_rows; ++r) {
      y_tile[ulong(r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
    }
  }
};

template <>
struct Q4PfSimdEpilogue<24> {
  static inline void run_gu(
      thread const simdgroup_float8x8 (&acc)[3][4],
      threadgroup half* stage_w,
      device bfloat* mid_dst,
      device const bfloat* sigmoid_table,
      bool is_shared,
      uint row_start,
      uint tile_N,
      uint origin,
      uint live_rows,
      uint lane,
      uint sg) {
    threadgroup float* gate_f = reinterpret_cast<threadgroup float*>(stage_w);
    threadgroup float* up_f = reinterpret_cast<threadgroup float*>(stage_w + kQ4PfSimdSwElems);
    threadgroup float* my_f = (sg == 0u) ? gate_f : up_f;
    const uint first_rows = min(16u, live_rows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<24, 0, 2>(acc, my_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < first_rows; r += 2u) {
      const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
      const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
      mid_dst[ulong(row_start + r) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
          : q4_pf_routed_swiglu(gv, uv);
    }
    if (live_rows > 16u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      q4_pf_simd_park_chunk<24, 2, 1>(acc, my_f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint second_rows = live_rows - 16u;
      for (uint r = sg; r < second_rows; r += 2u) {
        const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
        const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
        mid_dst[ulong(row_start + 16u + r) * tile_N + origin + lane] = is_shared
            ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
            : q4_pf_routed_swiglu(gv, uv);
      }
    }
  }

  static inline void run_dn(
      thread const simdgroup_float8x8 (&acc)[3][4],
      threadgroup half* my_sw,
      device bfloat* y_tile,
      uint H,
      uint origin,
      uint live_rows,
      uint lane) {
    threadgroup float* my_f = reinterpret_cast<threadgroup float*>(my_sw);
    const uint first_rows = min(16u, live_rows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<24, 0, 2>(acc, my_f);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < first_rows; ++r) {
      y_tile[ulong(r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
    }
    if (live_rows > 16u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      q4_pf_simd_park_chunk<24, 2, 1>(acc, my_f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint second_rows = live_rows - 16u;
      for (uint r = 0u; r < second_rows; ++r) {
        y_tile[ulong(16u + r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
      }
    }
  }
};

template <>
struct Q4PfSimdEpilogue<32> {
  static inline void run_gu(
      thread const simdgroup_float8x8 (&acc)[4][4],
      threadgroup half* stage_w,
      device bfloat* mid_dst,
      device const bfloat* sigmoid_table,
      bool is_shared,
      uint row_start,
      uint tile_N,
      uint origin,
      uint live_rows,
      uint lane,
      uint sg) {
    threadgroup float* gate_f = reinterpret_cast<threadgroup float*>(stage_w);
    threadgroup float* up_f = reinterpret_cast<threadgroup float*>(stage_w + kQ4PfSimdSwElems);
    threadgroup float* my_f = (sg == 0u) ? gate_f : up_f;
    const uint first_rows = min(16u, live_rows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<32, 0, 2>(acc, my_f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < first_rows; r += 2u) {
      const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
      const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
      mid_dst[ulong(row_start + r) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
          : q4_pf_routed_swiglu(gv, uv);
    }
    if (live_rows > 16u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      q4_pf_simd_park_chunk<32, 2, 2>(acc, my_f);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint second_rows = live_rows - 16u;
      for (uint r = sg; r < second_rows; r += 2u) {
        const bfloat gv = bfloat(gate_f[r * kQ4PfSimdEpStride + lane]);
        const bfloat uv = bfloat(up_f[r * kQ4PfSimdEpStride + lane]);
        mid_dst[ulong(row_start + 16u + r) * tile_N + origin + lane] = is_shared
            ? q4_pf_shared_swiglu(gv, uv, sigmoid_table)
            : q4_pf_routed_swiglu(gv, uv);
      }
    }
  }

  static inline void run_dn(
      thread const simdgroup_float8x8 (&acc)[4][4],
      threadgroup half* my_sw,
      device bfloat* y_tile,
      uint H,
      uint origin,
      uint live_rows,
      uint lane) {
    threadgroup float* my_f = reinterpret_cast<threadgroup float*>(my_sw);
    const uint first_rows = min(16u, live_rows);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_park_chunk<32, 0, 2>(acc, my_f);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < first_rows; ++r) {
      y_tile[ulong(r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
    }
    if (live_rows > 16u) {
      simdgroup_barrier(mem_flags::mem_threadgroup);
      q4_pf_simd_park_chunk<32, 2, 2>(acc, my_f);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint second_rows = live_rows - 16u;
      for (uint r = 0u; r < second_rows; ++r) {
        y_tile[ulong(16u + r) * H + origin + lane] = bfloat(my_f[r * kQ4PfSimdEpStride + lane]);
      }
    }
  }
};

template <ushort R, uint Fmt, bool Bf16Scales, bool Tiled64>
__attribute__((noinline)) void q4_pf_simd_gu_typed(
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    threadgroup half* stage_x,
    threadgroup half* stage_w,
    device bfloat* mid_dst,
    device const bfloat* sigmoid_table,
    bool is_shared,
    uint row_start,
    uint tile_N,
    uint origin,
    uint tid,
    uint lane,
    uint sg) {
  constexpr ushort kRowBlks = R / 8;
  simdgroup_float8x8 acc[kRowBlks][4];
#pragma unroll
  for (ushort rm = 0; rm < kRowBlks; ++rm) {
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_sw = stage_w + sg * kQ4PfSimdSwElems;
  threadgroup half* my_w_dst = my_sw + lane * kQ4PfSimdPad;
  Q4PfSimdXOps<R>::zero_dead(live_rows, stage_x, tid);

  const uint n_steps = K >> 5u;
  Q4PfUnitLoader<Fmt, Bf16Scales, Tiled64> loader(w_base, s_base, b_base, row_idx, K);
  for (uint step = 0u; step < n_steps; ++step) {
    if (step > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    loader.prefetch(step);
    Q4PfSimdXOps<R>::load_step(x_tile, K, step << 5u, live_rows, stage_x, tid);
    loader.stage_half(my_w_dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_mma_k32<R>(stage_x, my_sw, acc);
  }

  Q4PfSimdEpilogue<R>::run_gu(
      acc, stage_w, mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, live_rows, lane,
      sg);
}

template <ushort R>
__attribute__((noinline)) void q4_pf_simd_gu_generic(
    uint fmt_word,
    bool is_t64,
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    threadgroup half* stage_x,
    threadgroup half* stage_w,
    device bfloat* mid_dst,
    device const bfloat* sigmoid_table,
    bool is_shared,
    uint row_start,
    uint tile_N,
    uint origin,
    uint tid,
    uint lane,
    uint sg) {
  constexpr ushort kRowBlks = R / 8;
  simdgroup_float8x8 acc[kRowBlks][4];
#pragma unroll
  for (ushort rm = 0; rm < kRowBlks; ++rm) {
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_sw = stage_w + sg * kQ4PfSimdSwElems;
  threadgroup half* my_w_dst = my_sw + lane * kQ4PfSimdPad;
  Q4PfSimdXOps<R>::zero_dead(live_rows, stage_x, tid);

  const uint n_steps = K >> 5u;
  for (uint step = 0u; step < n_steps; ++step) {
    if (step > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Q4PfSimdXOps<R>::load_step(x_tile, K, step << 5u, live_rows, stage_x, tid);
    q4_pf_stage32_any<half>(fmt_word, is_t64, w_base, s_base, b_base, row_idx, K, step, my_w_dst);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q4_pf_simd_mma_k32<R>(stage_x, my_sw, acc);
  }

  Q4PfSimdEpilogue<R>::run_gu(
      acc, stage_w, mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, live_rows, lane,
      sg);
}

template <ushort R, uint Fmt, bool Bf16Scales, bool Tiled64>
__attribute__((noinline)) void q4_pf_simd_dn_typed(
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    bool sg_active,
    threadgroup half* stage_x,
    threadgroup half* my_sw,
    device bfloat* y_tile,
    uint H,
    uint origin,
    uint tid,
    uint lane) {
  constexpr ushort kRowBlks = R / 8;
  simdgroup_float8x8 acc[kRowBlks][4];
#pragma unroll
  for (ushort rm = 0; rm < kRowBlks; ++rm) {
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_w_dst = my_sw + lane * kQ4PfSimdPad;
  Q4PfSimdXOps<R>::zero_dead(live_rows, stage_x, tid);

  const uint n_steps = K >> 5u;
  Q4PfUnitLoader<Fmt, Bf16Scales, Tiled64> loader(w_base, s_base, b_base, row_idx, K);
  for (uint step = 0u; step < n_steps; ++step) {
    if (step > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg_active) {
      loader.prefetch(step);
    }
    Q4PfSimdXOps<R>::load_step(x_tile, K, step << 5u, live_rows, stage_x, tid);
    if (sg_active) {
      loader.stage_half(my_w_dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      q4_pf_simd_mma_k32<R>(stage_x, my_sw, acc);
    }
  }

  if (sg_active) {
    Q4PfSimdEpilogue<R>::run_dn(acc, my_sw, y_tile, H, origin, live_rows, lane);
  }
}

template <ushort R>
__attribute__((noinline)) void q4_pf_simd_dn_generic(
    uint fmt_word,
    bool is_t64,
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    bool sg_active,
    threadgroup half* stage_x,
    threadgroup half* my_sw,
    device bfloat* y_tile,
    uint H,
    uint origin,
    uint tid,
    uint lane) {
  constexpr ushort kRowBlks = R / 8;
  simdgroup_float8x8 acc[kRowBlks][4];
#pragma unroll
  for (ushort rm = 0; rm < kRowBlks; ++rm) {
#pragma unroll
    for (ushort rn = 0; rn < 4; ++rn) {
      acc[rm][rn] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_w_dst = my_sw + lane * kQ4PfSimdPad;
  Q4PfSimdXOps<R>::zero_dead(live_rows, stage_x, tid);

  const uint n_steps = K >> 5u;
  for (uint step = 0u; step < n_steps; ++step) {
    if (step > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Q4PfSimdXOps<R>::load_step(x_tile, K, step << 5u, live_rows, stage_x, tid);
    if (sg_active) {
      q4_pf_stage32_any<half>(fmt_word, is_t64, w_base, s_base, b_base, row_idx, K, step, my_w_dst);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_active) {
      q4_pf_simd_mma_k32<R>(stage_x, my_sw, acc);
    }
  }

  if (sg_active) {
    Q4PfSimdEpilogue<R>::run_dn(acc, my_sw, y_tile, H, origin, live_rows, lane);
  }
}

template <ushort R>
inline void q4_pf_simd_gu_dispatch_fmt(
    uint fmt_word,
    bool is_t64,
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    threadgroup half* stage_x,
    threadgroup half* stage_w,
    device bfloat* mid_dst,
    device const bfloat* sigmoid_table,
    bool is_shared,
    uint row_start,
    uint tile_N,
    uint origin,
    uint tid,
    uint lane,
    uint sg) {
  const uint fmt = fmt_word & Q4_PF_FMT_MASK;
  if (is_t64 && fmt == Q4_PF_FMT_Q4K) {
    q4_pf_simd_gu_typed<R, Q4_PF_FMT_Q4K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, stage_x, stage_w,
        mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, tid, lane, sg);
  } else if (is_t64 && fmt == Q4_PF_FMT_Q5K) {
    q4_pf_simd_gu_typed<R, Q4_PF_FMT_Q5K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, stage_x, stage_w,
        mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, tid, lane, sg);
  } else if (is_t64 && fmt == Q4_PF_FMT_Q6K) {
    q4_pf_simd_gu_typed<R, Q4_PF_FMT_Q6K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, stage_x, stage_w,
        mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, tid, lane, sg);
  } else if (!is_t64 && fmt_word == Q4_PF_FMT_AFFINE_Q8_G32) {
    q4_pf_simd_gu_typed<R, Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, stage_x, stage_w,
        mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, tid, lane, sg);
  } else {
    q4_pf_simd_gu_generic<R>(
        fmt_word, is_t64, x_tile, w_base, s_base, b_base, row_idx, K, live_rows, stage_x, stage_w,
        mid_dst, sigmoid_table, is_shared, row_start, tile_N, origin, tid, lane, sg);
  }
}

template <ushort R>
inline void q4_pf_simd_dn_dispatch_fmt(
    uint fmt_word,
    bool is_t64,
    const device bfloat* x_tile,
    const device uint* w_base,
    const device uchar* s_base,
    const device ushort* b_base,
    ulong row_idx,
    uint K,
    uint live_rows,
    bool sg_active,
    threadgroup half* stage_x,
    threadgroup half* my_sw,
    device bfloat* y_tile,
    uint H,
    uint origin,
    uint tid,
    uint lane) {
  const uint fmt = fmt_word & Q4_PF_FMT_MASK;
  if (is_t64 && fmt == Q4_PF_FMT_Q4K) {
    q4_pf_simd_dn_typed<R, Q4_PF_FMT_Q4K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active, stage_x, my_sw,
        y_tile, H, origin, tid, lane);
  } else if (is_t64 && fmt == Q4_PF_FMT_Q5K) {
    q4_pf_simd_dn_typed<R, Q4_PF_FMT_Q5K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active, stage_x, my_sw,
        y_tile, H, origin, tid, lane);
  } else if (is_t64 && fmt == Q4_PF_FMT_Q6K) {
    q4_pf_simd_dn_typed<R, Q4_PF_FMT_Q6K, false, true>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active, stage_x, my_sw,
        y_tile, H, origin, tid, lane);
  } else if (!is_t64 && fmt_word == Q4_PF_FMT_AFFINE_Q5_G32) {
    q4_pf_simd_dn_typed<R, Q4_PF_FMT_AFFINE_Q5_G32, false, false>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active, stage_x, my_sw,
        y_tile, H, origin, tid, lane);
  } else if (!is_t64 && fmt_word == Q4_PF_FMT_AFFINE_Q8_G32) {
    q4_pf_simd_dn_typed<R, Q4_PF_FMT_AFFINE_Q8_G32, false, false>(
        x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active, stage_x, my_sw,
        y_tile, H, origin, tid, lane);
  } else {
    q4_pf_simd_dn_generic<R>(
        fmt_word, is_t64, x_tile, w_base, s_base, b_base, row_idx, K, live_rows, sg_active,
        stage_x, my_sw, y_tile, H, origin, tid, lane);
  }
}

template <typename P>
inline void q4_pf_combine_body(
    device const bfloat* down_routed,
    device const bfloat* down_shared,
    device const uint* token_to_sorted,
    device const P* route_weights,
    device const uchar* shared_gate_raw,
    device const bfloat* sigmoid_table,
    device bfloat* out,
    constant Q4PrefillMoeParams& p,
    threadgroup uint* tg_pos,
    threadgroup P* tg_w,
    uint2 group,
    uint tid) {
  const uint row = group.x;
  if (row >= p.rows) return;

  // Stage uniform per-row routing indices & weights once per 256-thread TG.
  if (tid < p.top_k) {
    const uint r_idx = row * p.top_k + tid;
    tg_pos[tid] = token_to_sorted[r_idx];
    tg_w[tid] = route_weights[r_idx];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint col = (group.y * 256u + tid) * 4u;
  if (col >= p.hidden) return;

  using VecP4 = vec<P, 4>;
  VecP4 totals[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    totals[i] = VecP4(P(0.0f));
  }
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint slot = 0u; slot < p.top_k; ++slot) {
      const uint pos = tg_pos[slot];
      const bfloat4 val4 = (pos != ~0u)
          ? *reinterpret_cast<device const bfloat4*>(
                down_routed + ulong(pos) * p.hidden + col)
          : bfloat4(bfloat(0.0f));
      const float w = float(tg_w[slot]);
      const float4 prod4 = float4(VecP4(val4)) * w;
      totals[slot & 7u] = VecP4(VecP4(prod4) + totals[slot & 7u]);
    }
  }
  VecP4 total = totals[0];
#pragma unroll
  for (uint i = 1u; i < 8u; ++i) {
    total = VecP4(totals[i] + total);
  }

  bfloat4 result = bfloat4(total);
  if ((p.flags & Q4_PF_FLAG_HAS_SHARED) != 0u) {
    const bfloat4 shared_val = *reinterpret_cast<device const bfloat4*>(
        down_shared + ulong(row) * p.hidden + col);
    bfloat4 shared_term = shared_val;
    if ((p.flags & Q4_PF_FLAG_HAS_SHARED_GATE) != 0u) {
      const bfloat g_bf = ((p.flags & Q4_PF_FLAG_SHARED_GATE_F32) != 0u)
          ? bfloat(reinterpret_cast<device const float*>(shared_gate_raw)[row])
          : reinterpret_cast<device const bfloat*>(shared_gate_raw)[row];
      const bfloat sg_val = sigmoid_table[as_type<ushort>(g_bf)];
      shared_term = bfloat4(sg_val * shared_val);
    }
    result = bfloat4(result + shared_term);
  }
  *reinterpret_cast<device bfloat4*>(out + ulong(row) * p.hidden + col) = result;
}

} // namespace

// ============================================================================
// Dispatch 1A: GPU Route Grouping + LPT Tile Builder + Indirect Args (512t)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_prefill_moe_route_group(
    device const uint* route_indices [[buffer(0)]],
    device const int32_t* slot_table [[buffer(1)]],
    device Q4PrefillMoeTile* tiles [[buffer(2)]],
    device Q4PrefillMoeTileCount* tile_count [[buffer(3)]],
    device uint* sorted_token_idx [[buffer(4)]],
    device uint* token_to_sorted [[buffer(5)]],
    constant Q4PrefillMoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup atomic_uint cursors[512];
  threadgroup uint first_rows[512];
  threadgroup uint4 totals_b[16];
  threadgroup uint totals_r[16];
  threadgroup uint totals_t[16];

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  atomic_store_explicit(cursors + tid, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool has_slot_table = (p.flags & Q4_PF_FLAG_HAS_SLOT_TABLE) != 0u;
  const uint phys_e = p.physical_experts;
  const uint log_e = p.logical_experts;

  auto map_slot = [&](uint raw_id) -> uint {
    if (has_slot_table) {
      if (raw_id < log_e) {
        const int32_t mapped = slot_table[raw_id];
        if (mapped >= 0 && uint(mapped) < phys_e) {
          return uint(mapped);
        }
      }
      return phys_e;
    }
    return (raw_id < phys_e) ? raw_id : phys_e;
  };

  for (uint r = tid; r < total_routes; r += 512u) {
    const uint slot = map_slot(route_indices[r]);
    if (slot < phys_e) {
      atomic_fetch_add_explicit(counts + slot, 1u, memory_order_relaxed);
    } else {
      token_to_sorted[r] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool bm64 = (p.flags & kQ4PfFlagBm64) != 0u;
  const uint tile_bm = bm64 ? kQ4PfBM64 : kQ4PfBM;
  const uint b0_thresh = bm64 ? 32u : 16u;
  const uint b1_thresh = bm64 ? 16u : 8u;

  const uint count = (tid < phys_e)
      ? atomic_load_explicit(counts + tid, memory_order_relaxed)
      : 0u;
  const uint nt = (count + tile_bm - 1u) / tile_bm;
  const bool allow_col = (p.flags & Q4_PF_FLAG_ALLOW_COL_TILES) != 0u;
  const bool lpt = (p.flags & Q4_PF_FLAG_LPT_ORDER) != 0u;

  uint4 b_own = uint4(0u);
  if (nt > 0u) {
    const uint rem = count - (nt - 1u) * tile_bm;
    if (rem > b0_thresh) {
      b_own.x = nt;
    } else if (rem > b1_thresh) {
      b_own.x = nt - 1u;
      b_own.y = 1u;
    } else if (rem > 2u || nt > 1u || !allow_col) {
      b_own.x = nt - 1u;
      b_own.z = 1u;
    } else {
      b_own.w = 1u;
    }
  }

  uint4 prefix_b = simd_prefix_exclusive_sum(b_own);
  uint row_start = simd_prefix_exclusive_sum(count);
  uint tile_start = simd_prefix_exclusive_sum(nt);
  if (lane == 31u) {
    totals_b[sg] = prefix_b + b_own;
    totals_r[sg] = row_start + count;
    totals_t[sg] = tile_start + nt;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  uint4 total_b = uint4(0u);
  uint routed_rows = 0u;
  uint routed_tiles = 0u;
  for (uint i = 0u; i < 16u; ++i) {
    if (i < sg) {
      prefix_b += totals_b[i];
      row_start += totals_r[i];
      tile_start += totals_t[i];
    }
    total_b += totals_b[i];
    routed_rows += totals_r[i];
    routed_tiles += totals_t[i];
  }
  first_rows[tid] = row_start;

  const bool has_shared = (p.flags & Q4_PF_FLAG_HAS_SHARED) != 0u;
  const uint shared_tiles = has_shared ? ((p.rows + tile_bm - 1u) / tile_bm) : 0u;
  const uint s_rem = has_shared ? (p.rows - (shared_tiles - 1u) * tile_bm) : 0u;
  const uint s_last_start = has_shared ? ((shared_tiles - 1u) * tile_bm) : 0u;
  const uint s_last_mma = has_shared ? q4_pf_matmul_rows_bm(s_rem, tile_bm) : 0u;
  const bool need_shared_tail = has_shared && (s_last_start + s_last_mma > p.rows);

  uint s_b0 = 0u, s_b1 = 0u, s_b2 = 0u, s_b3 = 0u;
  if (has_shared) {
    if (s_rem > b0_thresh) {
      s_b0 = shared_tiles;
    } else if (s_rem > b1_thresh) {
      s_b0 = shared_tiles - 1u;
      s_b1 = 1u;
    } else if (s_rem > 2u || shared_tiles > 1u || !allow_col) {
      s_b0 = shared_tiles - 1u;
      s_b2 = 1u;
    } else {
      s_b3 = 1u;
    }
  }
  const uint off1 = s_b0 + total_b.x;
  const uint off2 = off1 + s_b1 + total_b.y;
  const uint off3 = off2 + s_b2 + total_b.z;

  // Emit routed tile descriptors.
  if (tid < phys_e && nt > 0u) {
    for (uint t = 0u; t < nt; ++t) {
      const uint live = min(tile_bm, count - t * tile_bm);
      const uint rbase = row_start + t * tile_bm;
      const uint tflags = (allow_col && nt == 1u && count <= 2u) ? Q4_PF_TILE_ALLOW_COL : 0u;
      uint dst_idx;
      if (lpt) {
        if (live > b0_thresh) {
          dst_idx = s_b0 + prefix_b.x + t;
        } else if (live > b1_thresh) {
          dst_idx = off1 + s_b1 + prefix_b.y;
        } else if (live > 2u || nt > 1u || !allow_col) {
          dst_idx = off2 + s_b2 + prefix_b.z;
        } else {
          dst_idx = off3 + s_b3 + prefix_b.w;
        }
      } else {
        dst_idx = tile_start + t;
      }
      tiles[dst_idx] = Q4PrefillMoeTile{tid, rbase, live, tflags};
    }
  }

  // Emit unified shared-expert tile descriptors.
  if (has_shared) {
    for (uint t = tid; t < shared_tiles; t += 512u) {
      const uint rbase = t * tile_bm;
      const uint live = min(tile_bm, p.rows - rbase);
      uint tflags = Q4_PF_TILE_SHARED;
      if (allow_col && shared_tiles == 1u && p.rows <= 2u) {
        tflags |= Q4_PF_TILE_ALLOW_COL;
      }
      if (need_shared_tail && t == shared_tiles - 1u) {
        tflags |= Q4_PF_TILE_SHARED_TAIL;
      }
      uint dst_idx;
      if (lpt) {
        if (t < s_b0) {
          dst_idx = t;
        } else if (s_b1 > 0u) {
          dst_idx = off1;
        } else if (s_b2 > 0u) {
          dst_idx = off2;
        } else {
          dst_idx = off3;
        }
      } else {
        dst_idx = routed_tiles + t;
      }
      tiles[dst_idx] = Q4PrefillMoeTile{phys_e, rbase, live, tflags};
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Parallel O(R) route scatter into contiguous per-expert rows.
  for (uint r = tid; r < total_routes; r += 512u) {
    const uint slot = map_slot(route_indices[r]);
    if (slot < phys_e) {
      const uint pos =
          first_rows[slot] + atomic_fetch_add_explicit(cursors + slot, 1u, memory_order_relaxed);
      sorted_token_idx[pos] = r / p.top_k;
      token_to_sorted[r] = pos;
    }
  }

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    const uint routed_groups = routed_rows > 0u ? ((routed_rows + tile_bm + 7u) >> 3u) : 0u;
    const uint gather_groups = routed_groups + (need_shared_tail ? (tile_bm >> 3u) : 0u);
    const uint gather_col_tgs = gather_groups > 0u ? ((p.hidden + 255u) >> 8u) : 0u;

    tile_count->total_tiles = live_tiles;
    tile_count->routed_tiles = routed_tiles;
    tile_count->routed_rows = routed_rows;
    tile_count->shared_tail_start = need_shared_tail ? s_last_start : 0u;
    tile_count->shared_tail_rows = need_shared_tail ? s_rem : 0u;
    tile_count->_pad0 = 0u;
    tile_count->_pad1 = 0u;
    tile_count->_pad2 = 0u;

    tile_count->gather_grid[0] = gather_groups;
    tile_count->gather_grid[1] = gather_col_tgs;
    tile_count->gather_grid[2] = 1u;
    tile_count->_pad3 = 0u;

    tile_count->gu_grid[0] = live_tiles > 0u ? p.gu_col_tiles : 0u;
    tile_count->gu_grid[1] = live_tiles;
    tile_count->gu_grid[2] = 1u;
    tile_count->_pad4 = 0u;

    tile_count->dn_grid[0] = live_tiles > 0u ? p.dn_col_tiles : 0u;
    tile_count->dn_grid[1] = live_tiles;
    tile_count->dn_grid[2] = 1u;
    tile_count->_pad5 = 0u;
  }
}

// ============================================================================
// Dispatch 1B: Indirect Coalesced Gather of Routed Rows + Shared Tail (256t)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_prefill_moe_gather(
    device const bfloat* x [[buffer(0)]],
    device const uint* sorted_token_idx [[buffer(1)]],
    device const Q4PrefillMoeTileCount* count [[buffer(2)]],
    device bfloat* grouped_x [[buffer(3)]],
    constant Q4PrefillMoeParams& p [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint col = group.y * 256u + (tid & 31u) * 8u;
  if (col >= p.hidden) return;

  const uint tile_bm = ((p.flags & kQ4PfFlagBm64) != 0u) ? kQ4PfBM64 : kQ4PfBM;
  const uint routed_rows = count->routed_rows;
  const uint routed_groups = routed_rows > 0u ? ((routed_rows + tile_bm + 7u) >> 3u) : 0u;
  const uint row_in_8 = tid >> 5u;

  if (group.x < routed_groups) {
    const uint dst_row = group.x * 8u + row_in_8;
    if (dst_row >= routed_rows + tile_bm) return;
    uint4 val = uint4(0u);
    if (dst_row < routed_rows) {
      const uint tok = sorted_token_idx[dst_row];
      val = *reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden + col);
    }
    *reinterpret_cast<device uint4*>(grouped_x + ulong(dst_row) * p.hidden + col) = val;
    return;
  }

  const uint tail_row = (group.x - routed_groups) * 8u + row_in_8;
  if (tail_row >= tile_bm) return;
  uint4 val = uint4(0u);
  if (tail_row < count->shared_tail_rows) {
    const uint tok = count->shared_tail_start + tail_row;
    val = *reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden + col);
  }
  *reinterpret_cast<device uint4*>(
      grouped_x + ulong(p.shared_tail_base + tail_row) * p.hidden + col) = val;
}

// ============================================================================
// Dispatch 2 & 3 (Metal 4.0 NAX): Unified Gate/Up + SwiGLU and Down
// ============================================================================
#if defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

#define DEFINE_Q4_PF_GU_NAX_KERNEL(NAME, ROUTED_FMT, DEDICATED)                   \
  [[kernel, max_total_threads_per_threadgroup(64)]] void NAME(                    \
      device bfloat* x [[buffer(0)]],                                             \
      device bfloat* grouped_x [[buffer(1)]],                                     \
      device const bfloat* sigmoid_table [[buffer(2)]],                           \
      device const Q4PrefillMoeTile* tiles [[buffer(3)]],                         \
      device const Q4PrefillMoeTileCount* tile_count [[buffer(4)]],               \
      device const uint* rg_w [[buffer(5)]],                                      \
      device const uchar* rg_s [[buffer(6)]],                                     \
      device const ushort* rg_b [[buffer(7)]],                                    \
      device const uint* ru_w [[buffer(8)]],                                      \
      device const uchar* ru_s [[buffer(9)]],                                     \
      device const ushort* ru_b [[buffer(10)]],                                   \
      device const uint* sg_w [[buffer(11)]],                                     \
      device const uchar* sg_s [[buffer(12)]],                                    \
      device const ushort* sg_b [[buffer(13)]],                                   \
      device const uint* su_w [[buffer(14)]],                                     \
      device const uchar* su_s [[buffer(15)]],                                    \
      device const ushort* su_b [[buffer(16)]],                                   \
      device bfloat* mid_routed [[buffer(17)]],                                   \
      device bfloat* mid_shared [[buffer(18)]],                                   \
      constant Q4PrefillMoeParams& p [[buffer(19)]],                              \
      uint2 group [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]],                                    \
      uint sg [[simdgroup_index_in_threadgroup]]) {                               \
    alignas(16) threadgroup half stage[2u * kQ4PfSgStage];                        \
    q4_pf_gu_nax_body<ROUTED_FMT, DEDICATED>(                                     \
        x, grouped_x, sigmoid_table, tiles, tile_count, rg_w, rg_s, rg_b,         \
        ru_w, ru_s, ru_b, sg_w, sg_s, sg_b, su_w, su_s, su_b, mid_routed,         \
        mid_shared, p, stage, group, lane, sg);                                   \
  }

DEFINE_Q4_PF_GU_NAX_KERNEL(qwen4_prefill_moe_gu_nax_q4k, Q4_PF_FMT_Q4K, true)
DEFINE_Q4_PF_GU_NAX_KERNEL(qwen4_prefill_moe_gu_nax_q5k, Q4_PF_FMT_Q5K, true)
DEFINE_Q4_PF_GU_NAX_KERNEL(qwen4_prefill_moe_gu_nax_q6k, Q4_PF_FMT_Q6K, true)
DEFINE_Q4_PF_GU_NAX_KERNEL(qwen4_prefill_moe_gu_nax_any, Q4_PF_FMT_Q4K, false)
#undef DEFINE_Q4_PF_GU_NAX_KERNEL

#define DEFINE_Q4_PF_DN_NAX_KERNEL(NAME, ROUTED_FMT, DEDICATED)                   \
  [[kernel, max_total_threads_per_threadgroup(64)]] void NAME(                    \
      device bfloat* mid_routed [[buffer(0)]],                                    \
      device bfloat* mid_shared [[buffer(1)]],                                    \
      device const Q4PrefillMoeTile* tiles [[buffer(2)]],                         \
      device const Q4PrefillMoeTileCount* tile_count [[buffer(3)]],               \
      device const uint* rd_w [[buffer(4)]],                                      \
      device const uchar* rd_s [[buffer(5)]],                                     \
      device const ushort* rd_b [[buffer(6)]],                                    \
      device const uint* sd_w [[buffer(7)]],                                      \
      device const uchar* sd_s [[buffer(8)]],                                     \
      device const ushort* sd_b [[buffer(9)]],                                    \
      device bfloat* down_routed [[buffer(10)]],                                  \
      device bfloat* down_shared [[buffer(11)]],                                  \
      constant Q4PrefillMoeParams& p [[buffer(12)]],                              \
      uint2 group [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]],                                    \
      uint sg [[simdgroup_index_in_threadgroup]]) {                               \
    alignas(16) threadgroup half stage[2u * kQ4PfSgStage];                        \
    q4_pf_dn_nax_body<ROUTED_FMT, DEDICATED>(                                     \
        mid_routed, mid_shared, tiles, tile_count, rd_w, rd_s, rd_b, sd_w,        \
        sd_s, sd_b, down_routed, down_shared, p, stage, group, lane, sg);         \
  }

DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_a5, Q4_PF_FMT_AFFINE_Q5_G32, true)
DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_a8, Q4_PF_FMT_AFFINE_Q8_G32, true)
DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_q4k, Q4_PF_FMT_Q4K, true)
DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_q5k, Q4_PF_FMT_Q5K, true)
DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_q6k, Q4_PF_FMT_Q6K, true)
DEFINE_Q4_PF_DN_NAX_KERNEL(qwen4_prefill_moe_dn_nax_any, Q4_PF_FMT_AFFINE_Q5_G32, false)
#undef DEFINE_Q4_PF_DN_NAX_KERNEL

// BM=64 2-SG Asynchronous (64 threads, 8 KiB double-buffered half stage) NAX kernels
#define DEFINE_Q4_PF_GU_NAX_BM64_KERNEL(NAME, ROUTED_FMT, DEDICATED)              \
  [[kernel, max_total_threads_per_threadgroup(64)]] void NAME(                    \
      device bfloat* x [[buffer(0)]],                                             \
      device bfloat* grouped_x [[buffer(1)]],                                     \
      device const bfloat* sigmoid_table [[buffer(2)]],                           \
      device const Q4PrefillMoeTile* tiles [[buffer(3)]],                         \
      device const Q4PrefillMoeTileCount* tile_count [[buffer(4)]],               \
      device const uint* rg_w [[buffer(5)]],                                      \
      device const uchar* rg_s [[buffer(6)]],                                     \
      device const ushort* rg_b [[buffer(7)]],                                    \
      device const uint* ru_w [[buffer(8)]],                                      \
      device const uchar* ru_s [[buffer(9)]],                                     \
      device const ushort* ru_b [[buffer(10)]],                                   \
      device const uint* sg_w [[buffer(11)]],                                     \
      device const uchar* sg_s [[buffer(12)]],                                    \
      device const ushort* sg_b [[buffer(13)]],                                   \
      device const uint* su_w [[buffer(14)]],                                     \
      device const uchar* su_s [[buffer(15)]],                                    \
      device const ushort* su_b [[buffer(16)]],                                   \
      device bfloat* mid_routed [[buffer(17)]],                                   \
      device bfloat* mid_shared [[buffer(18)]],                                   \
      constant Q4PrefillMoeParams& p [[buffer(19)]],                              \
      uint2 group [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]],                                    \
      uint sg [[simdgroup_index_in_threadgroup]]) {                               \
    alignas(16) threadgroup half stage[2u * kQ4PfSgStage];                        \
    q4_pf_gu_nax_bm64_body<ROUTED_FMT, DEDICATED>(                                \
        x, grouped_x, sigmoid_table, tiles, tile_count, rg_w, rg_s, rg_b,         \
        ru_w, ru_s, ru_b, sg_w, sg_s, sg_b, su_w, su_s, su_b, mid_routed,         \
        mid_shared, p, stage, group, lane, sg);                                   \
  }

DEFINE_Q4_PF_GU_NAX_BM64_KERNEL(qwen4_prefill_moe_gu_nax_bm64_q4k, Q4_PF_FMT_Q4K, true)
DEFINE_Q4_PF_GU_NAX_BM64_KERNEL(qwen4_prefill_moe_gu_nax_bm64_q5k, Q4_PF_FMT_Q5K, true)
DEFINE_Q4_PF_GU_NAX_BM64_KERNEL(qwen4_prefill_moe_gu_nax_bm64_q6k, Q4_PF_FMT_Q6K, true)
DEFINE_Q4_PF_GU_NAX_BM64_KERNEL(qwen4_prefill_moe_gu_nax_bm64_any, Q4_PF_FMT_Q4K, false)
#undef DEFINE_Q4_PF_GU_NAX_BM64_KERNEL

#define DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(NAME, ROUTED_FMT, DEDICATED)              \
  [[kernel, max_total_threads_per_threadgroup(64)]] void NAME(                    \
      device bfloat* mid_routed [[buffer(0)]],                                    \
      device bfloat* mid_shared [[buffer(1)]],                                    \
      device const Q4PrefillMoeTile* tiles [[buffer(2)]],                         \
      device const Q4PrefillMoeTileCount* tile_count [[buffer(3)]],               \
      device const uint* rd_w [[buffer(4)]],                                      \
      device const uchar* rd_s [[buffer(5)]],                                     \
      device const ushort* rd_b [[buffer(6)]],                                    \
      device const uint* sd_w [[buffer(7)]],                                      \
      device const uchar* sd_s [[buffer(8)]],                                     \
      device const ushort* sd_b [[buffer(9)]],                                    \
      device bfloat* down_routed [[buffer(10)]],                                  \
      device bfloat* down_shared [[buffer(11)]],                                  \
      constant Q4PrefillMoeParams& p [[buffer(12)]],                              \
      uint2 group [[threadgroup_position_in_grid]],                               \
      uint lane [[thread_index_in_simdgroup]],                                    \
      uint sg [[simdgroup_index_in_threadgroup]]) {                               \
    alignas(16) threadgroup half stage[2u * kQ4PfSgStage];                        \
    q4_pf_dn_nax_bm64_body<ROUTED_FMT, DEDICATED>(                                \
        mid_routed, mid_shared, tiles, tile_count, rd_w, rd_s, rd_b, sd_w,        \
        sd_s, sd_b, down_routed, down_shared, p, stage, group, lane, sg);         \
  }

DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_a5, Q4_PF_FMT_AFFINE_Q5_G32, true)
DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_a8, Q4_PF_FMT_AFFINE_Q8_G32, true)
DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_q4k, Q4_PF_FMT_Q4K, true)
DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_q5k, Q4_PF_FMT_Q5K, true)
DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_q6k, Q4_PF_FMT_Q6K, true)
DEFINE_Q4_PF_DN_NAX_BM64_KERNEL(qwen4_prefill_moe_dn_nax_bm64_any, Q4_PF_FMT_AFFINE_Q5_G32, false)
#undef DEFINE_Q4_PF_DN_NAX_BM64_KERNEL

#endif // defined(__METAL_VERSION__) && __METAL_VERSION__ >= 400

// ============================================================================
// Dispatch 2 & 3 (Universal Metal 3.2+ Non-NAX `simdgroup_half8x8 -> float8x8`)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_prefill_moe_gu_simd_any(
    device const bfloat* x [[buffer(0)]],
    device const bfloat* grouped_x [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4PrefillMoeTile* tiles [[buffer(3)]],
    device const Q4PrefillMoeTileCount* tile_count [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const ushort* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const ushort* ru_b [[buffer(10)]],
    device const uint* sg_w [[buffer(11)]],
    device const uchar* sg_s [[buffer(12)]],
    device const ushort* sg_b [[buffer(13)]],
    device const uint* su_w [[buffer(14)]],
    device const uchar* su_s [[buffer(15)]],
    device const ushort* su_b [[buffer(16)]],
    device bfloat* mid_routed [[buffer(17)]],
    device bfloat* mid_shared [[buffer(18)]],
    constant Q4PrefillMoeParams& p [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= tile_count->total_tiles) return;
  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint tile_N = is_shared ? p.shared_intermediate : p.intermediate;
  const uint origin = group.x * kQ4PfCols;
  if (origin >= tile_N) return;

  // 2,560 B (stage_x) + 5,120 B (stage_w) = 7,680 B (7.5 KiB <= 8 KiB).
  alignas(16) threadgroup half stage_x[kQ4PfBM * kQ4PfSimdPad];
  alignas(16) threadgroup half stage_w[2u * kQ4PfSimdSwElems];

  const uint K = p.hidden;
  const bool is_up = (sg == 1u);
  const bool is_fused = is_shared
      ? ((p.flags & Q4_PF_FLAG_SHARED_FUSED_GU) != 0u)
      : ((p.flags & Q4_PF_FLAG_ROUTED_FUSED_GU) != 0u);

  const device uint* w_ptr;
  const device uchar* s_ptr;
  const device ushort* b_ptr;
  ulong row_idx;
  if (is_shared) {
    if (is_fused || !is_up) {
      w_ptr = sg_w;
      s_ptr = sg_s;
      b_ptr = sg_b;
    } else {
      w_ptr = su_w;
      s_ptr = su_s;
      b_ptr = su_b;
    }
    row_idx = ulong(is_fused && is_up ? tile_N : 0u) + ulong(origin + lane);
  } else {
    if (is_fused || !is_up) {
      w_ptr = rg_w;
      s_ptr = rg_s;
      b_ptr = rg_b;
    } else {
      w_ptr = ru_w;
      s_ptr = ru_s;
      b_ptr = ru_b;
    }
    const ulong exp_stride = is_fused ? (2ul * ulong(tile_N)) : ulong(tile_N);
    const ulong up_off = (is_fused && is_up) ? ulong(tile_N) : 0ul;
    row_idx = ulong(tile.expert_slot) * exp_stride + up_off + ulong(origin + lane);
  }

  const device bfloat* x_tile = is_shared
      ? (((tile.flags & Q4_PF_TILE_SHARED_TAIL) != 0u)
             ? (grouped_x + ulong(p.shared_tail_base) * K)
             : (x + ulong(tile.row_start) * K))
      : (grouped_x + ulong(tile.row_start) * K);
  device bfloat* mid_dst = is_shared ? mid_shared : mid_routed;
  const uint fmt_word = is_shared ? p.shared_gu_fmt : p.routed_gu_fmt;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagGuT64) != 0u);

  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    q4_pf_col_dot_any(
        fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    threadgroup float* col_park = reinterpret_cast<threadgroup float*>(stage_w);
    if (!is_up) {
      col_park[lane] = a0;
      if (tile.live_rows > 1u) {
        col_park[32u + lane] = a1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up) {
      const bfloat g0 = bfloat(col_park[lane]);
      mid_dst[ulong(tile.row_start) * tile_N + origin + lane] = is_shared
          ? q4_pf_shared_swiglu(g0, bfloat(a0), sigmoid_table)
          : q4_pf_routed_swiglu(g0, bfloat(a0));
      if (tile.live_rows > 1u) {
        const bfloat g1 = bfloat(col_park[32u + lane]);
        mid_dst[ulong(tile.row_start + 1u) * tile_N + origin + lane] = is_shared
            ? q4_pf_shared_swiglu(g1, bfloat(a1), sigmoid_table)
            : q4_pf_routed_swiglu(g1, bfloat(a1));
      }
    }
    return;
  }

  const uint mma_rows = q4_pf_simd_matmul_rows(tile.live_rows);
  if (mma_rows == 8u) {
    q4_pf_simd_gu_dispatch_fmt<8>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows,
        stage_x, stage_w, mid_dst, sigmoid_table, is_shared, tile.row_start, tile_N, origin,
        tid, lane, sg);
  } else if (mma_rows == 16u) {
    q4_pf_simd_gu_dispatch_fmt<16>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows,
        stage_x, stage_w, mid_dst, sigmoid_table, is_shared, tile.row_start, tile_N, origin,
        tid, lane, sg);
  } else if (mma_rows == 24u) {
    q4_pf_simd_gu_dispatch_fmt<24>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows,
        stage_x, stage_w, mid_dst, sigmoid_table, is_shared, tile.row_start, tile_N, origin,
        tid, lane, sg);
  } else {
    q4_pf_simd_gu_dispatch_fmt<32>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows,
        stage_x, stage_w, mid_dst, sigmoid_table, is_shared, tile.row_start, tile_N, origin,
        tid, lane, sg);
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_prefill_moe_dn_simd_any(
    device const bfloat* mid_routed [[buffer(0)]],
    device const bfloat* mid_shared [[buffer(1)]],
    device const Q4PrefillMoeTile* tiles [[buffer(2)]],
    device const Q4PrefillMoeTileCount* tile_count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const uchar* rd_s [[buffer(5)]],
    device const ushort* rd_b [[buffer(6)]],
    device const uint* sd_w [[buffer(7)]],
    device const uchar* sd_s [[buffer(8)]],
    device const ushort* sd_b [[buffer(9)]],
    device bfloat* down_routed [[buffer(10)]],
    device bfloat* down_shared [[buffer(11)]],
    constant Q4PrefillMoeParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (group.y >= tile_count->total_tiles) return;
  const uint H = p.hidden;
  const uint origin_tg = group.x * 64u;
  if (origin_tg >= H) return;

  // 2,560 B (stage_x) + 5,120 B (stage_w) = 7,680 B (7.5 KiB <= 8 KiB).
  alignas(16) threadgroup half stage_x[kQ4PfBM * kQ4PfSimdPad];
  alignas(16) threadgroup half stage_w[2u * kQ4PfSimdSwElems];

  const Q4PrefillMoeTile tile = tiles[group.y];
  const bool is_shared = (tile.flags & Q4_PF_TILE_SHARED) != 0u;
  const uint K = is_shared ? p.shared_intermediate : p.intermediate;
  const uint fmt_word = is_shared ? p.shared_dn_fmt : p.routed_dn_fmt;
  const uint origin = origin_tg + sg * kQ4PfCols;
  const bool sg_active = (origin < H);
  const uint col_safe = min(origin + lane, H - 1u);

  const device uint* w_ptr = is_shared ? sd_w : rd_w;
  const device uchar* s_ptr = is_shared ? sd_s : rd_s;
  const device ushort* b_ptr = is_shared ? sd_b : rd_b;
  const ulong row_idx = is_shared
      ? ulong(col_safe)
      : (ulong(tile.expert_slot) * ulong(H) + ulong(col_safe));

  const device bfloat* x_tile =
      (is_shared ? mid_shared : mid_routed) + ulong(tile.row_start) * K;
  device bfloat* y_tile =
      (is_shared ? down_shared : down_routed) + ulong(tile.row_start) * H;
  const bool is_t64 = !is_shared && ((p.flags & kQ4PfFlagDnT64) != 0u);

  if ((tile.flags & Q4_PF_TILE_ALLOW_COL) != 0u && tile.live_rows <= 2u) {
    if (!sg_active) return;
    const device bfloat* x0 = x_tile;
    const device bfloat* x1 = (tile.live_rows > 1u) ? (x_tile + K) : x_tile;
    float a0 = 0.0f, a1 = 0.0f;
    q4_pf_col_dot_any(
        fmt_word, is_t64, x0, x1, tile.live_rows, w_ptr, s_ptr, b_ptr, row_idx, K, a0, a1);
    y_tile[origin + lane] = bfloat(a0);
    if (tile.live_rows > 1u) {
      y_tile[ulong(H) + origin + lane] = bfloat(a1);
    }
    return;
  }

  threadgroup half* my_sw = stage_w + sg * kQ4PfSimdSwElems;
  const uint mma_rows = q4_pf_simd_matmul_rows(tile.live_rows);
  if (mma_rows == 8u) {
    q4_pf_simd_dn_dispatch_fmt<8>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows, sg_active,
        stage_x, my_sw, y_tile, H, origin, tid, lane);
  } else if (mma_rows == 16u) {
    q4_pf_simd_dn_dispatch_fmt<16>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows, sg_active,
        stage_x, my_sw, y_tile, H, origin, tid, lane);
  } else if (mma_rows == 24u) {
    q4_pf_simd_dn_dispatch_fmt<24>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows, sg_active,
        stage_x, my_sw, y_tile, H, origin, tid, lane);
  } else {
    q4_pf_simd_dn_dispatch_fmt<32>(
        fmt_word, is_t64, x_tile, w_ptr, s_ptr, b_ptr, row_idx, K, tile.live_rows, sg_active,
        stage_x, my_sw, y_tile, H, origin, tid, lane);
  }
}

// ============================================================================
// Dispatch 4: Exact 8-Lane Fold + Inline Shared Sigmoid Combine (256t)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_prefill_moe_combine_f32(
    device const bfloat* down_routed [[buffer(0)]],
    device const bfloat* down_shared [[buffer(1)]],
    device const uint* token_to_sorted [[buffer(2)]],
    device const float* route_weights [[buffer(3)]],
    device const uchar* shared_gate_raw [[buffer(4)]],
    device const bfloat* sigmoid_table [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Q4PrefillMoeParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_pos[16];
  threadgroup float tg_w[16];
  q4_pf_combine_body<float>(
      down_routed, down_shared, token_to_sorted, route_weights, shared_gate_raw,
      sigmoid_table, out, p, tg_pos, tg_w, group, tid);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_prefill_moe_combine_bf16(
    device const bfloat* down_routed [[buffer(0)]],
    device const bfloat* down_shared [[buffer(1)]],
    device const uint* token_to_sorted [[buffer(2)]],
    device const bfloat* route_weights [[buffer(3)]],
    device const uchar* shared_gate_raw [[buffer(4)]],
    device const bfloat* sigmoid_table [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    constant Q4PrefillMoeParams& p [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint tg_pos[16];
  threadgroup bfloat tg_w[16];
  q4_pf_combine_body<bfloat>(
      down_routed, down_shared, token_to_sorted, route_weights, shared_gate_raw,
      sigmoid_table, out, p, tg_pos, tg_w, group, tid);
}
