// AOT Metal 4 INT8-Activation NAX Q8_0 Prefill GEMM for Qwen3.8-Flash-Next (Apple10+ / M5+).
// Compiled into `paged_attn.metallib` with `-std=metal4.0 -O3` (0 JIT).
//
// Zero-repack row-major `q8_symmetric_128` weights:
//   - `w:      uint32 [N, K/4]`  (unsigned u8 codes where `q_i8 = u8 ^ 0x80`)
//   - `scales: half   [N, K/32]` (per-32 scale `d`, with `bias == -128 * scale`)
// XORing each `uint32` word with `0x80808080u` recovers exact signed `int8_t` with
// zero bias correction, zero repacking, and zero extra VRAM.
//
// Kernels:
//   1. `qwen4_prefill_int8_quantize`:
//      Per-64 symmetric INT8 activation quantizer supporting ALL `K % 64 == 0`
//      (320, 640, 2560, 6144, 10240). Exact Splash `int8_activations.h` rule:
//      NaN/Inf detected via raw BF16 exponent bits -> NaN scale `0x7fc00000u`,
//      subnormals <= 2^-100 -> scale 0 & code 0, `precise::divide` for exact rounding.
//   2. `qwen4_q8_prefill_int8_nax_bf16`:
//      Plain BF16 output (`BM=32, BN=64, BK=64`, 2 SGs, walk-16 L2 tile schedule,
//      `matmul2d(16, 32, 16)` int8 x int8 -> int32, double-buffered 1 KiB `tg_s`).
//   3. `qwen4_q8_prefill_int8_nax_bf16_silu_div4`:
//      Fused `hc_down` `silu(bfloat(y) / 4.0f)` epilogue.
//   4. `qwen4_q8_prefill_int8_nax_bf16_swiglu`:
//      Fused `swiglu(aux, bfloat(y))` epilogue (`aux = shared_gate`).

#pragma clang fp reassociate(off)

#include "qwen4_dense_int8_abi.h"
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

namespace {

constant constexpr uint kQ4I8FragM = 16u;
constant constexpr uint kQ4I8FragN = 32u;
constant constexpr uint kQ4I8FragK = 16u;
constant constexpr uint kQ4I8RowFrags = 2u;
constant constexpr uint kQ4I8Elements = 16u;
constant constexpr uint kQ4I8BM = kQ4I8RowFrags * kQ4I8FragM; // 32
constant constexpr uint kQ4I8BN = 64u;
constant constexpr uint kQ4I8Walk = 16u;

constant constexpr int kQ4I8EpNone = 0;
constant constexpr int kQ4I8EpSiluDiv4 = 1;
constant constexpr int kQ4I8EpSwiglu = 2;

// Lane's (col, row) in Apple10 `matmul2d` int8 16x16 fragment layout.
inline short2 q4_i8_coord(ushort lane) {
  const short qid = lane >> 2;
  return short2(
      ((qid & 2) | (lane & 1)) * 4,
      (qid & 4) | ((lane >> 1) & 3));
}

// Walk-16 L2 tile schedule: 16 consecutive threadgroups along grid.x process
// up to 16 row tiles of the same 64-column weight tile.
inline uint2 q4_i8_walk(uint at, uint2 grid) {
  const uint block = at / (kQ4I8Walk * grid.x);
  const uint height = min(kQ4I8Walk, grid.y - block * kQ4I8Walk);
  const uint i = at - block * kQ4I8Walk * grid.x;
  return uint2(i / height, block * kQ4I8Walk + i % height);
}

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline bfloat q4_i8_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

inline bfloat q4_i8_silu_div4_bf16(float v) {
  const bfloat rounded = bfloat(v);
  const bfloat scaled = bfloat(float(rounded) * 0.25f);
  return scaled * q4_i8_sigmoid_bf16(scaled);
}

inline bfloat q4_i8_swiglu_bf16(bfloat gate, float up) {
  return (q4_i8_sigmoid_bf16(gate) * gate) * bfloat(up);
}
#pragma clang fp contract(fast)

template <int Epilogue>
inline void q4_i8_store_quad(
    device bfloat* y,
    const device bfloat* aux,
    ulong o0,
    float v0,
    float v1,
    float v2,
    float v3) {
  if constexpr (Epilogue == kQ4I8EpNone) {
    *reinterpret_cast<device bfloat4*>(y + o0) =
        bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
  } else if constexpr (Epilogue == kQ4I8EpSiluDiv4) {
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_i8_silu_div4_bf16(v0),
        q4_i8_silu_div4_bf16(v1),
        q4_i8_silu_div4_bf16(v2),
        q4_i8_silu_div4_bf16(v3));
  } else {
    static_assert(Epilogue == kQ4I8EpSwiglu, "unknown epilogue");
    const bfloat4 g4 = *reinterpret_cast<const device bfloat4*>(aux + o0);
    *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
        q4_i8_swiglu_bf16(g4.x, v0),
        q4_i8_swiglu_bf16(g4.y, v1),
        q4_i8_swiglu_bf16(g4.z, v2),
        q4_i8_swiglu_bf16(g4.w, v3));
  }
}

template <int Epilogue>
inline void qwen4_q8_i8_nax_impl(
    const device int8_t* xq,
    const device float* x_sa,
    const device uint32_t* w,
    const device half* scales,
    device bfloat* y,
    const device bfloat* aux,
    constant Qwen4Int8GemmParams& p,
    threadgroup float (*tg_s)[2][64],
    uint2 group,
    ushort lane,
    ushort sg) {
  const uint M = p.M;
  const uint M_pad = p.M_pad;
  const uint N = p.N;
  const uint K = p.K;

  const uint col_tiles = N / kQ4I8BN;
  const uint row_tiles = (M + kQ4I8BM - 1u) / kQ4I8BM;
  const uint at = group.y * kQ4I8Walk + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint lid = uint(sg) * 32u + uint(lane);
  const uint2 tile = q4_i8_walk(at, uint2(col_tiles, row_tiles));
  const uint row_base = tile.y * kQ4I8BM;
  const uint col_local = uint(sg) * kQ4I8FragN;
  const short2 coord = q4_i8_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_lane = tile.x * kQ4I8BN + col_local + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kQ4I8BN + n_run_local;

  constexpr auto desc = matmul2d_descriptor(
      kQ4I8FragM, kQ4I8FragN, kQ4I8FragK, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(
      kQ4I8FragM, kQ4I8FragN, kQ4I8FragK, false, true, false,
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

  float cf[kQ4I8RowFrags][kQ4I8Elements];
  #pragma unroll
  for (uint i = 0u; i < kQ4I8RowFrags; ++i) {
    #pragma unroll
    for (uint e = 0u; e < kQ4I8Elements; ++e) {
      cf[i][e] = 0.0f;
    }
  }

  const uint groups64 = K / 64u;
  const uint units32 = K / 32u;
  const uint k_words = K / 4u;
  const device half* s_row = scales + ulong(tile.x * kQ4I8BN + lid) * ulong(units32);
  const device uint32_t* w_base = w + ulong(n_lane) * ulong(k_words) + ulong(cx);
  const device int8_t* x_base = xq + ulong(m_base) * ulong(K) + ulong(cx * 4u);
  const ulong x_s8 = ulong(8u) * ulong(K);
  const ulong x_s16 = ulong(16u) * ulong(K);
  const ulong w_s8 = ulong(8u) * ulong(k_words);

  for (uint g64 = 0u; g64 < groups64; ++g64) {
    const uint buf = g64 & 1u;
    const half2 sc2 =
        *reinterpret_cast<const device half2*>(s_row + ulong(g64) * 2ul);
    tg_s[buf][0][lid] = float(sc2.x);
    tg_s[buf][1][lid] = float(sc2.y);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const device float* xsg = x_sa + ulong(g64) * ulong(M_pad) + ulong(m_base);
    const float sa00 = xsg[0];
    const float sa01 = xsg[8];
    const float sa10 = xsg[16];
    const float sa11 = xsg[24];

    #pragma unroll
    for (uint h = 0u; h < 2u; ++h) {
      const uint g32 = g64 * 2u + h;
      const device uint32_t* w_g = w_base + ulong(g32) * 8ul;
      uint w0[4];
      uint w1[4];
      #pragma unroll
      for (uint q = 0u; q < 4u; ++q) {
        const device uint32_t* wq = w_g + ulong(q) * w_s8;
        w0[q] = wq[0] ^ 0x80808080u;
        w1[q] = wq[4] ^ 0x80808080u;
      }

      #pragma unroll
      for (uint t = 0u; t < 2u; ++t) {
        #pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const char4 quad = as_type<char4>(t ? w1[q] : w0[q]);
          const uint base = q * 4u;
          ct_b[base + 0u] = quad.x;
          ct_b[base + 1u] = quad.y;
          ct_b[base + 2u] = quad.z;
          ct_b[base + 3u] = quad.w;
        }
        const ulong xo = ulong(g32) * 32ul + ulong(t * 16u);
        #pragma unroll
        for (uint hf = 0u; hf < kQ4I8RowFrags; ++hf) {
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

      const float4 s0 =
          *reinterpret_cast<const threadgroup float4*>(&tg_s[buf][h][n_run_local]);
      const float4 s1 =
          *reinterpret_cast<const threadgroup float4*>(&tg_s[buf][h][n_run_local + 16u]);
      #pragma unroll
      for (uint e = 0u; e < kQ4I8Elements; ++e) {
        const uint r = (e & 7u) >> 2u;
        const float s = (e >> 3u) ? s1[e & 3u] : s0[e & 3u];
        cf[0][e] = fma((r ? sa01 : sa00) * s, float(acc0[e]), cf[0][e]);
        cf[1][e] = fma((r ? sa11 : sa10) * s, float(acc1[e]), cf[1][e]);
      }
    }
  }

  #pragma unroll
  for (uint i = 0u; i < kQ4I8RowFrags; ++i) {
    #pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint m = m_base + i * kQ4I8FragM + r * 8u;
      if (m >= M) {
        continue;
      }
      #pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint eb = h * 8u + r * 4u;
        const ulong o0 = ulong(m) * ulong(N) + ulong(n_run + h * 16u);
        q4_i8_store_quad<Epilogue>(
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

} // namespace

// Per-64 symmetric INT8 activation quantizer supporting ALL `K % 64 == 0`.
// Grid: (K / 64, M_pad / 4, 1), TG: (32, 4, 1) = 4 simdgroups (128 threads).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_prefill_int8_quantize(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* x_sa [[buffer(2)]],
    constant Qwen4Int8QuantParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint g64 = group.x;
  const uint m = group.y * 4u + sg;
  if (g64 >= p.K / 64u || m >= p.M_pad) {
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
  // Detect NaN/Inf via raw BF16 exponent bits (immune to fast-math isfinite folding).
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

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen4_q8_prefill_int8_nax_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uint32_t* w [[buffer(2)]],
    const device half* scales [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Int8GemmParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup float tg_s[2][2][64];
  qwen4_q8_i8_nax_impl<kQ4I8EpNone>(
      xq, x_sa, w, scales, y, aux, p, tg_s, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen4_q8_prefill_int8_nax_bf16_silu_div4(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uint32_t* w [[buffer(2)]],
    const device half* scales [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Int8GemmParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup float tg_s[2][2][64];
  qwen4_q8_i8_nax_impl<kQ4I8EpSiluDiv4>(
      xq, x_sa, w, scales, y, aux, p, tg_s, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen4_q8_prefill_int8_nax_bf16_swiglu(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device uint32_t* w [[buffer(2)]],
    const device half* scales [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    const device bfloat* aux [[buffer(5)]],
    constant Qwen4Int8GemmParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup float tg_s[2][2][64];
  qwen4_q8_i8_nax_impl<kQ4I8EpSwiglu>(
      xq, x_sa, w, scales, y, aux, p, tg_s, group, lane, sg);
}
