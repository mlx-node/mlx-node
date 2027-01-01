// Zero-staging, zero-K-loop-barrier Metal 4 NAX MatmulLaneQuads decode kernels
// for Q4_K Tiled64 (`q4k@t64`), uniform-subblock compacted Q4_K (`q4ku`),
// MLX affine 4-bit group-64 Tiled64 (`a4g64@t64`), Q5_K (`q5k@t64`), Q6_K
// (`q6k@t64`), and IQ3_S (`iq3s@t64`).
//
// Architecture ported from Splash 1.9.1 (`gguf_matrix_tile.h`, `matmul_lanes.h`,
// `linear_gguf_matrix.metal`, Apache-2.0) directly onto mlx-node's Tiled64
// tensor layouts:
//   - `q4k@t64`:  `w [N/64, K/32, 64, 4]` u32, `scales [N/64, K/256, 64, 16]` u8,
//                 `biases [N/64, K/256, 64, 2]` f16
//   - `q4ku`:     `w [N/64, K/32, 64, 4]` u32, `biases [N/64, K/256, 64, 2]` f32
//                 holding pre-baked `(d*sc, -dmin*m)` with zero `scales` loads
//   - `a4g64@t64`:`w [N/64, K/32, 64, 4]` u32, `scales [N/64, K/256, 64, 4]` bf16,
//                 `biases [N/64, K/256, 64, 4]` bf16 (group size 64 -> `g >> 1`)
//   - `q5k@t64`:  `w [N/64, K/32, 64, 5]` u32 (160-bit LSB-first 5-bit stream),
//                 `scales [N/64, K/256, 64, 16]` u8, `biases [N/64, K/256, 64, 2]` f16
//   - `q6k@t64`:  `w [N/64, K/32, 64, 6]` u32 (192-bit LSB-first 6-bit stream),
//                 `scales [N/64, K/256, 64, 16]` i8, `biases [N/64, K/256, 64, 1]` f16
//   - `iq3s@t64`: `w [N/64, K/32, 64, 3]` u32 (qs0, qs1, signs),
//                 `scales [N/64, K/256, 64, 16]` u8 ((qh, nib) pairs),
//                 `biases [N/64, K/256, 64, 1]` f16 + 2 KB TG `kq_iq3s_grid[512]`
//   - 8 simdgroups (256 threads/TG), BN = 32 output columns, BK = 16 (2x16 per
//     32-element group `g`), `for (uint g = begin + sg; g < end; g += 8)`.
//   - ZERO threadgroup staging of A or B, ZERO `threadgroup_barrier` inside the
//     K-loop.
//   - Register-only shuffle unpack + FP16 subnormal FMA (`s * 0x1p24f`) directly
//     into `matmul2d(Height, 32, 16)` right-input cooperative tensors.
//   - Supports Height = 8, 16, 32 (single accumulator; Height = 8 executes
//     matmul2d(16, 32, 16) to avoid the 2.1x Apple10 matmul2d(8, 32, 16) cliff
//     while preserving the `m8` kernel family and storing only `live <= 8`
//     rows), register-loaded `ct_a` with clamped row pointers (zero `dextents`,
//     zero OOB reads on `x` for any M >= 1, zero padding copy), `grid.z` row
//     groups, `bfloat` and `float` outputs, optional fused `UpWithGate` SwiGLU
//     store epilogue (`bf16(silu(gate) * up)` matching MLX 0-ULP), and
//     deterministic `splits >= 1` reduction.
//   - Also provides column-tile kernels for M = 1 and M = 2 across `q4ku`,
//     `q4k`, `q5k`, `q6k`, `iq3s`, and `a4g64`, fused 2-stage zero-DRAM argmax
//     for both uniform `q4ku` and general `q4k`, plus generic `float`/`half`
//     fallback kernels for `q4ku`.
//
// Apple10+ only (MatmulLaneQuads cooperative tensor operand layout).
// Standalone pure-Metal header (zero MLX header dependencies).
#pragma once
#pragma clang fp reassociate(off)

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

#include "kquant_grid_tables.h"
#include "kquant_split_reduce.h"

namespace kq_matrix {

using namespace metal;
using namespace mpp::tensor_ops;

constant constexpr ushort kMatCols = 32;
constant constexpr ushort kMatStep = 16;
constant constexpr ushort kMatSplits = 8;
constant constexpr ushort kMatThreads = 256;
constant constexpr ushort kMatRuns = kMatCols / 16;

// Apple10+ cooperative tensor quad lane layout (Splash `matmul_lanes.h`).
// Lane `(x, y) = at(lane)` holds right-input elements `4*j + i` at column
// `y + 8*j` and input `x + i` (`j < 4`, `i < 4`) of a 16-input step.
struct MatmulLaneQuads {
  static constexpr constant ushort Run = 4;
  static constexpr constant ushort Stride = 16;

  static METAL_FUNC ushort2 at(ushort lane) {
    return ushort2(
        ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
        ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }

  // 32-bit inverse index avoids a macOS 27 shader-validation issue seen in
  // 16-bit arithmetic on rows 8..15 of a fragment.
  static METAL_FUNC constexpr uint2 offset(uint e, uint runs) {
    return uint2(
        (e / 8u) % runs * Stride + (e % 4u),
        ((e / (8u * runs)) * 2u + ((e / 4u) % 2u)) * 8u);
  }
};

enum MatrixFormat : ushort {
  kFmtQ4K = 0,
  kFmtQ4KU = 1,
  kFmtA4G64 = 2,
  kFmtQ5K = 3,
  kFmtQ6K = 4,
  kFmtIQ3S = 5,
};

enum MatrixEpilogue : ushort {
  kEpNone = 0,
  kEpSwiglu = 1,
};

// Pure-Metal bfloat16 Sigmoid & SwiGLU matching MLX's `unary_ops.h` +
// `bf16_math.h` bit-for-bit (0 ULP across all 65,536 BF16 bit patterns) even
// under `-std=metal4.0 -O3`.
METAL_FUNC bfloat matrix_bf16_sigmoid(bfloat x) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const bfloat ex = bfloat(metal::precise::exp(metal::abs(float(x))));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return (float(x) < 0.0f) ? y : bfloat(1.0f - float(y));
}

METAL_FUNC bfloat matrix_bf16_swiglu(bfloat gate, bfloat up) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  const bfloat s = matrix_bf16_sigmoid(gate);
  return bfloat(float(bfloat(float(s) * float(gate))) * float(up));
}

template <MatrixEpilogue Ep, typename Out>
METAL_FUNC Out apply_epilogue(
    float total,
    const device bfloat* aux,
    ulong out_idx) {
  if constexpr (Ep == kEpSwiglu) {
    static_assert(is_same_v<Out, bfloat>, "SwiGLU epilogue outputs bfloat");
    return matrix_bf16_swiglu(aux[out_idx], bfloat(total));
  } else {
    (void)aux;
    (void)out_idx;
    return Out(total);
  }
}

template <ushort Height>
struct MatrixShared {
  static constexpr constant ushort kFragRows = (Height < 16) ? Height : 16;
  union {
    float parts[kMatSplits][kFragRows][kMatCols];
    uint arrival;
  };
};

// Zero-staging MatmulLaneQuads decode/small-batch GEMM for Q4_K, uniform Q4_KU,
// MLX affine A4G64, Q5_K, Q6_K, and IQ3_S Tiled64.
// Grid: (N / 32, splits, ceil(M / Height)), Threadgroup: (32, 8, 1) = 256.
// When called from a fused dual-quant kernel, `local_tile` indexes this weight
// matrix (`0 .. N_side/32 - 1`), while `group.x` and `N` index the combined
// output row `[M, N_a + N_b]`, partials, and split-K arrival counters.
template <
    MatrixFormat Fmt,
    ushort Height,
    typename Out,
    MatrixEpilogue Ep = kEpNone>
METAL_FUNC void q4k_matrix_nax_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device Out* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N,
    uint splits,
    uint M,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup MatrixShared<Height>& shared,
    const device bfloat* aux = nullptr,
    uint local_tile = ~0u) {
  static_assert(
      Height == 8 || Height == 16 || Height == 32,
      "Height must be 8, 16, or 32");

  const uint global_tile = group.x;
  const uint tile = (local_tile == ~0u) ? global_tile : local_tile;
  const uint split = group.y;
  const uint row_group = group.z;
  const uint row0 = row_group * uint(Height);
  if (row0 >= M) {
    return;
  }
  const uint live = min(M - row0, uint(Height));
  const uint w_col0 = tile * uint(kMatCols);
  const uint out_col0 = global_tile * uint(kMatCols);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = (split * groups) / splits;
  const uint end = ((split + 1u) * groups) / splits;
  const uint tid = uint(sg) * 32u + uint(lane);

  constexpr ushort kOpHeight = (Height < 16) ? 16 : Height;
  constexpr ushort kFragRows = (Height < 16) ? Height : 16;
  constexpr ushort kBatch = (Height + 15) / 16;
  constexpr uint kOutputs =
      (uint(kFragRows) * uint(kMatCols)) / uint(kMatThreads);
  constexpr ushort kARowsPerLane = kOpHeight / 8;

  constexpr auto desc = matmul2d_descriptor(
      kOpHeight,
      kMatCols,
      kMatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const device bfloat* x_rows = x + ulong(row0) * ulong(K);
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(first),
      float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x >> 2u;

  constexpr uint kWords = (Fmt == kFmtQ5K) ? 5u
      : (Fmt == kFmtQ6K)                   ? 6u
      : (Fmt == kFmtIQ3S)                  ? 3u
                                           : 4u;
  constexpr bool kIs4Bit =
      (Fmt == kFmtQ4K || Fmt == kFmtQ4KU || Fmt == kFmtA4G64);

  // Hoisted lane-constant offsets and shifts for zero-shuffle Q4/Q5/Q6/IQ3_S.
  const uint q5_sh = 4u * uint(chunk);
  const uint q6_hoff = (uint(chunk) * 3u) >> 1u;
  const uint q6_sh = (uint(chunk) & 1u) << 3u;
  const uint iq3_sh4 = 4u * uint(chunk);
  const uint iq3_sh4_hi = 16u + 4u * uint(chunk);
  const uint iq3_sc_lo = uint(chunk);
  const uint iq3_sc_hi = 4u + uint(chunk);

  const uint plane_tile = w_col0 >> 6u;
  const uint plane_row = (w_col0 & 63u) + uint(coord.y);
  const device uint32_t* c0 = w +
      (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) *
          ulong(kWords);
  const device ushort* c0_h = reinterpret_cast<const device ushort*>(c0) +
      ((Fmt == kFmtQ6K) ? ulong(q6_hoff) : ulong(chunk));
  const device uint8_t* c0_b =
      reinterpret_cast<const device uint8_t*>(c0) + ulong(chunk);

  // `g` steps by 8 every iteration so both `sub = g & 7` (32-elem sub-block)
  // and `sub_g64 = (g >> 1) & 3` (A4G64 64-elem group) are loop-invariant.
  const uint sub = (begin + uint(sg)) & 7u;
  const uint sub_g64 = ((begin + uint(sg)) >> 1u) & 3u;
  const ulong sb_row_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);
  const device ushort* cs_u16 = nullptr;
  const device char2* cs_q6k = nullptr;
  const device half2* cb_h2 = nullptr;
  const device half* cb_h1 = nullptr;
  const device float2* cb_u = nullptr;
  const device bfloat* cs_a4 = nullptr;
  const device bfloat* cb_a4 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    (void)sub;
    (void)sub_g64;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_row_base;
  } else if constexpr (Fmt == kFmtA4G64) {
    (void)sub;
    cs_a4 = reinterpret_cast<const device bfloat*>(scales) +
        sb_row_base * 4ul + ulong(sub_g64);
    cb_a4 = reinterpret_cast<const device bfloat*>(biases) +
        sb_row_base * 4ul + ulong(sub_g64);
  } else if constexpr (Fmt == kFmtQ6K) {
    (void)sub_g64;
    cs_q6k = reinterpret_cast<const device char2*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_row_base;
  } else if constexpr (Fmt == kFmtIQ3S) {
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_row_base;
  } else {
    // kFmtQ4K and kFmtQ5K share the same (sc, m) ushort scales and half2 (d, dmin) biases.
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_row_base;
  }

  // Clamp inactive row pointers to `live - 1` (`live >= 1`) so every lane
  // loads `ct_a` directly from valid device memory with zero `dextents`
  // runtime bounds checks inside the K-loop and zero OOB reads for any M >= 1.
  // Padded rows [live, kOpHeight) are never stored in the epilogue.
  const uint last = live - 1u;
  const device bfloat* xr0 = x_rows +
      ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr1 = (Height > 8)
      ? (x_rows + ulong(min(uint(coord.y) + 8u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr2 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr3 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;

  for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
    const device uint32_t* g0 = c0 + ulong(g) * 64ul * ulong(kWords);
    const device ushort* g0_h = c0_h + ulong(g) * 64ul * ulong(kWords) * 2ul;
    const device uint8_t* g0_b = c0_b + ulong(g) * 64ul * ulong(kWords) * 4ul;
    const uint sb = g >> 3u;
    const device ushort* gs_u16 =
        (Fmt == kFmtQ4K || Fmt == kFmtQ5K || Fmt == kFmtIQ3S)
        ? (cs_u16 + ulong(sb) * 64ul * 8ul)
        : nullptr;
    const device char2* gs_q6k =
        (Fmt == kFmtQ6K) ? (cs_q6k + ulong(sb) * 64ul * 8ul) : nullptr;
    const device half2* gb_h2 = (Fmt == kFmtQ4K || Fmt == kFmtQ5K)
        ? (cb_h2 + ulong(sb) * 64ul)
        : nullptr;
    const device half* gb_h1 = (Fmt == kFmtQ6K || Fmt == kFmtIQ3S)
        ? (cb_h1 + ulong(sb) * 64ul)
        : nullptr;
    const device float2* gb_u =
        (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;
    const device bfloat* gs_a4 =
        (Fmt == kFmtA4G64) ? (cs_a4 + ulong(sb) * 256ul) : nullptr;
    const device bfloat* gb_a4 =
        (Fmt == kFmtA4G64) ? (cb_a4 + ulong(sb) * 256ul) : nullptr;

#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      if constexpr (kIs4Bit) {
        // Zero-shuffle 4-bit unpack: each row holds 8 contiguous 16-bit
        // halfwords (4 nibbles each); lane `chunk` reads halfwords `chunk`
        // (elems 4*chunk..+3) and `chunk + 4` (elems 16+4*chunk..+3).
        const device ushort* rh4 = g0_h + ulong(j) * 64ul;
        const uint u = uint(rh4[0]) | (uint(rh4[4]) << 16u);

        float s;
        float m;
        if constexpr (Fmt == kFmtQ4KU) {
          const float2 sm = gb_u[8u * uint(j)];
          s = sm.x * 0x1p24f;
          m = sm.y;
        } else if constexpr (Fmt == kFmtA4G64) {
          s = float(gs_a4[ulong(j) * 32ul]) * 0x1p24f;
          m = float(gb_a4[ulong(j) * 32ul]);
        } else {
          const ushort sm = gs_u16[ulong(j) * 64ul];
          const half2 d = gb_h2[8u * uint(j)];
          s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
          m = -(float(d.y) * float(sm >> 8u));
        }

        const half2 h0 = half2(
            fma(float2(as_type<half2>(u & 0x000F000Fu)), float2(s), float2(m)));
        const half2 h1 = half2(fma(
            float2(as_type<half2>((u >> 4u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h2 = half2(fma(
            float2(as_type<half2>((u >> 8u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h3 = half2(fma(
            float2(as_type<half2>((u >> 12u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      } else if constexpr (Fmt == kFmtQ5K) {
        // Contiguous 160-bit LSB-first 5-bit stream across 10 uint16 words/row:
        // zero shuffles, zero branches — lane `chunk` reads 2-byte-aligned
        // packed_ushort2 at `chunk` (lo) and `chunk + 5` (hi) and shifts right
        // by `4 * chunk`.
        const device ushort* rh = g0_h + ulong(j) * 80ul;
        const uint lo20 =
            as_type<uint>(*reinterpret_cast<const device packed_ushort2*>(rh)) >>
            q5_sh;
        const uint hi20 = as_type<uint>(
                              *reinterpret_cast<const device packed_ushort2*>(
                                  rh + 5ul)) >>
            q5_sh;

        const ushort sm = gs_u16[ulong(j) * 64ul];
        const half2 d = gb_h2[8u * uint(j)];
        const float s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
        const float m = -(float(d.y) * float(sm >> 8u));

        const half2 h0 = half2(fma(
            float2(as_type<half2>(
                (lo20 & 0x1Fu) | ((hi20 << 16u) & 0x001F0000u))),
            float2(s),
            float2(m)));
        const half2 h1 = half2(fma(
            float2(as_type<half2>(
                ((lo20 >> 5u) & 0x1Fu) | ((hi20 << 11u) & 0x001F0000u))),
            float2(s),
            float2(m)));
        const half2 h2 = half2(fma(
            float2(as_type<half2>(
                ((lo20 >> 10u) & 0x1Fu) | ((hi20 << 6u) & 0x001F0000u))),
            float2(s),
            float2(m)));
        const half2 h3 = half2(fma(
            float2(as_type<half2>(
                ((lo20 >> 15u) & 0x1Fu) | ((hi20 << 1u) & 0x001F0000u))),
            float2(s),
            float2(m)));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      } else if constexpr (Fmt == kFmtQ6K) {
        // Contiguous 192-bit LSB-first 6-bit stream across 12 uint16 words/row:
        // zero shuffles, zero branches — lane `chunk` reads 2-byte-aligned
        // packed_ushort2 at `(3*chunk)>>1` (lo) and `+6` (hi), shifting right
        // by `(chunk & 1) * 8`.
        const device ushort* rh = g0_h + ulong(j) * 96ul;
        const uint lo24 =
            as_type<uint>(*reinterpret_cast<const device packed_ushort2*>(rh)) >>
            q6_sh;
        const uint hi24 = as_type<uint>(
                              *reinterpret_cast<const device packed_ushort2*>(
                                  rh + 6ul)) >>
            q6_sh;

        const char2 sc2 = gs_q6k[ulong(j) * 64ul];
        const float d = float(gb_h1[8u * uint(j)]);
        const float2 s_raw = float2(d * float(sc2.x), d * float(sc2.y));
        const float2 s24 = s_raw * 0x1p24f;
        const float2 m2 = float2(-32.0f) * s_raw;

        const half2 h0 = half2(fma(
            float2(as_type<half2>(
                (lo24 & 0x3Fu) | ((hi24 << 16u) & 0x003F0000u))),
            s24,
            m2));
        const half2 h1 = half2(fma(
            float2(as_type<half2>(
                ((lo24 >> 6u) & 0x3Fu) | ((hi24 << 10u) & 0x003F0000u))),
            s24,
            m2));
        const half2 h2 = half2(fma(
            float2(as_type<half2>(
                ((lo24 >> 12u) & 0x3Fu) | ((hi24 << 4u) & 0x003F0000u))),
            s24,
            m2));
        const half2 h3 = half2(fma(
            float2(as_type<half2>(
                ((lo24 >> 18u) & 0x3Fu) | ((hi24 >> 2u) & 0x003F0000u))),
            s24,
            m2));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      } else {
        // kFmtIQ3S: 3 uint32 words/unit (qs0, qs1, signs), 2-byte companion
        // (qh byte, scale nibble), 1 half `d` per super-block. Zero shuffles,
        // zero branches: each lane reads its own byte from qs0/qs1 and uniform
        // `signs`, `sc`, `d` directly from L1.
        const device uint8_t* rb = g0_b + ulong(j) * 96ul;
        const uint w2 = g0[ulong(j) * 24ul + 2ul];
        const uint sc = uint(gs_u16[ulong(j) * 64ul]);
        const float d = float(gb_h1[8u * uint(j)]);
        const float s24 =
            (d * float(1u + 2u * ((sc >> 8u) & 0xFu))) * 0x1p24f;

        const uint idx_lo = uint(rb[0]) | (((sc >> iq3_sc_lo) & 1u) << 8u);
        const uint idx_hi = uint(rb[4]) | (((sc >> iq3_sc_hi) & 1u) << 8u);
        const uint g_lo = kq_iq3s_grid[idx_lo];
        const uint g_hi = kq_iq3s_grid[idx_hi];
        const uint sgn_pair = ((w2 >> iq3_sh4) & 0xFu) |
            (((w2 >> iq3_sh4_hi) & 0xFu) << 16u);

        const uint q0 = (g_lo & 0xFFu) | ((g_hi << 16u) & 0x00FF0000u) |
            ((sgn_pair << 15u) & 0x80008000u);
        const uint q1 = ((g_lo >> 8u) & 0xFFu) | ((g_hi << 8u) & 0x00FF0000u) |
            ((sgn_pair << 14u) & 0x80008000u);
        const uint q2 = ((g_lo >> 16u) & 0xFFu) | (g_hi & 0x00FF0000u) |
            ((sgn_pair << 13u) & 0x80008000u);
        const uint q3 = (g_lo >> 24u) | ((g_hi >> 8u) & 0x00FF0000u) |
            ((sgn_pair << 12u) & 0x80008000u);

        const half2 h0 = half2(float2(as_type<half2>(q0)) * float2(s24));
        const half2 h1 = half2(float2(as_type<half2>(q1)) * float2(s24));
        const half2 h2 = half2(float2(as_type<half2>(q2)) * float2(s24));
        const half2 h3 = half2(float2(as_type<half2>(q3)) * float2(s24));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }
    }

    const ulong off0 = ulong(g * 32u);
    {
      const bfloat4 a0 = *reinterpret_cast<const device bfloat4*>(xr0 + off0);
      ct_a[0] = a0.x;
      ct_a[1] = a0.y;
      ct_a[2] = a0.z;
      ct_a[3] = a0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 a1 = *reinterpret_cast<const device bfloat4*>(xr1 + off0);
        ct_a[4] = a1.x;
        ct_a[5] = a1.y;
        ct_a[6] = a1.z;
        ct_a[7] = a1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 a2 = *reinterpret_cast<const device bfloat4*>(xr2 + off0);
        const bfloat4 a3 = *reinterpret_cast<const device bfloat4*>(xr3 + off0);
        ct_a[8] = a2.x;
        ct_a[9] = a2.y;
        ct_a[10] = a2.z;
        ct_a[11] = a2.w;
        ct_a[12] = a3.x;
        ct_a[13] = a3.y;
        ct_a[14] = a3.z;
        ct_a[15] = a3.w;
      }
      op.run(ct_a, first, sums);
    }
    {
      const ulong off1 = off0 + ulong(kMatStep);
      const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(xr0 + off1);
      ct_a[0] = b0.x;
      ct_a[1] = b0.y;
      ct_a[2] = b0.z;
      ct_a[3] = b0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(xr1 + off1);
        ct_a[4] = b1.x;
        ct_a[5] = b1.y;
        ct_a[6] = b1.z;
        ct_a[7] = b1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 b2 = *reinterpret_cast<const device bfloat4*>(xr2 + off1);
        const bfloat4 b3 = *reinterpret_cast<const device bfloat4*>(xr3 + off1);
        ct_a[8] = b2.x;
        ct_a[9] = b2.y;
        ct_a[10] = b2.z;
        ct_a[11] = b2.w;
        ct_a[12] = b3.x;
        ct_a[13] = b3.y;
        ct_a[14] = b3.z;
        ct_a[15] = b3.w;
      }
      op.run(ct_a, second, sums);
    }
  }

  float own[kBatch][kOutputs];

#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
    if constexpr (kBatch > 1) {
      if (f > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
      if (offset.y >= Height) {
        continue;
      }
      const uint r = uint(coord.y) + offset.y;
      if (r < f_rows) {
        shared.parts[sg][r][uint(coord.x) + offset.x] = float(sums[f * 16 + e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * uint(kMatThreads);
      const uint r = index >> 5u;
      const uint c = index & 31u;
      if (r >= f_rows) {
        continue;
      }
      float total = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        total += shared.parts[s][r][c];
      }
      own[f][o] = total;
      const uint gr = row0 + first_row + r;
      if (splits > 1u) {
        partials
            [(ulong(split) * ulong(M) + ulong(gr)) * ulong(N) +
             ulong(out_col0 + c)] = total;
      } else {
        const ulong out_idx = ulong(gr) * ulong(N) + ulong(out_col0 + c);
        y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* counter = counters + row_group * (N >> 5u) + global_tile;
  if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
    return;
  }
#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint index = tid + o * uint(kMatThreads);
      const uint r = index >> 5u;
      const uint c = index & 31u;
      if (r >= f_rows) {
        continue;
      }
      const uint gr = row0 + first_row + r;
      float total = 0.0f;
      for (uint s = 0; s < splits; ++s) {
        total += (s == split)
            ? own[f][o]
            : partials
                  [(ulong(s) * ulong(M) + ulong(gr)) * ulong(N) +
                   ulong(out_col0 + c)];
      }
      const ulong out_idx = ulong(gr) * ulong(N) + ulong(out_col0 + c);
      y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
    }
  }
  kq_split::split_release(counter, tid);
}

// Fused dual-quant 8-SG MatmulLaneQuads decode/small-batch GEMM computing
// `y = concat(x @ W_a^T, x @ W_b^T, axis=-1)` (`[M, N_a + N_b]` BF16) in one
// dispatch with zero warp divergence and zero `grid32` load on `FmtA` TGs.
// Grid: ((N_a + N_b) / 32, splits, ceil(M / Height)), TG: (32, 8, 1) = 256.
template <MatrixFormat FmtA, MatrixFormat FmtB, ushort Height>
METAL_FUNC void q4k_dual_matrix_nax_impl(
    const device uint32_t* w_a,
    const device uint8_t* scales_a,
    const device void* biases_a,
    const device uint32_t* w_b,
    const device uint8_t* scales_b,
    const device void* biases_b,
    const device bfloat* x,
    device bfloat* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N_a,
    uint N_b,
    uint splits,
    uint M,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup MatrixShared<Height>& shared) {
  const uint na_tiles = N_a >> 5u;
  const uint n_total = N_a + N_b;
  if (group.x < na_tiles) {
    q4k_matrix_nax_impl<FmtA, Height, bfloat, kEpNone>(
        w_a,
        scales_a,
        biases_a,
        x,
        y,
        partials,
        counters,
        K,
        n_total,
        splits,
        M,
        group,
        sg,
        lane,
        shared,
        nullptr,
        group.x);
  } else {
    q4k_matrix_nax_impl<FmtB, Height, bfloat, kEpNone>(
        w_b,
        scales_b,
        biases_b,
        x,
        y,
        partials,
        counters,
        K,
        n_total,
        splits,
        M,
        group,
        sg,
        lane,
        shared,
        nullptr,
        group.x - na_tiles);
  }
}

// Fast-math-safe, strictly total-order IEEE-754 float32 -> uint32 argmax key.
// Because `kquant_matrix_nax.metal` builds with `-std=metal4.0 -O3`, integer
// bit-pattern ordering avoids fast-math folding of `isnan()` / `-INFINITY`:
//   - `-INFINITY` -> `0x00800000u` (strictly above empty-lane sentinel `0u`)
//   - `-0.0f` and `+0.0f` both -> `0x80000000u` (equal, lowest index wins)
//   - `+INFINITY` -> `0xFF800000u`
//   - any `NaN` -> `0xFFFFFFFFu` (beats all non-NaN, lowest index wins, matching
//     MLX/NumPy/PyTorch `argmax`)
METAL_FUNC uint argmax_float_key(float v) {
  const uint u = as_type<uint>(v);
  const uint mag = u & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) {
    return 0xFFFFFFFFu;
  }
  return (u & 0x80000000u) ? (0x80000000u - mag) : (0x80000000u + mag);
}

// Exact inverse of `argmax_float_key` (modulo `-0.0f -> +0.0f` and canonical
// quiet NaN), letting Stage 1 shuffle only 2 registers `(best_k, best_i)`.
METAL_FUNC float argmax_key_to_float(uint k) {
  if (k == 0xFFFFFFFFu) {
    return as_type<float>(0x7FC00000u);
  }
  return (k >= 0x80000000u)
      ? as_type<float>(k - 0x80000000u)
      : as_type<float>(0x80000000u | (0x80000000u - k));
}

// Exact softcap matching `inkling2_softcap` (`inkling2_ops.metal`, compiled
// with `-fno-fast-math` and `#pragma clang fp contract(off)`) under
// `-std=metal4.0 -O3`:
//   - `cap <= 0.0f` returns `x` unchanged
//   - preserves `NaN` bit-safely (fast-math can fold `isnan()` or `clamp(NaN)`)
//   - maps `+/-INFINITY` and `|x| >= cap * 9.02f` (where IEEE-754 float32
//     `tanh(x / cap) == copysign(1.0f, x)` bit-identically) directly to
//     `+/-cap` without calling `precise::divide` or `precise::tanh`
//   - uses `metal::precise::divide` + `metal::precise::tanh` inside the active
//     range so saturated & near-tie logits match bit-for-bit.
METAL_FUNC float argmax_apply_softcap(float x, float cap) {
#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
  if (cap <= 0.0f) {
    return x;
  }
  const uint ux = as_type<uint>(x);
  const uint mag = ux & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) {
    return x;
  }
  if (mag == 0x7F800000u || as_type<float>(mag) >= cap * 9.02f) {
    return (ux & 0x80000000u) ? -cap : cap;
  }
  const float ratio = metal::precise::divide(x, cap);
  return cap * metal::precise::tanh(ratio);
}

struct MatrixArgmaxShared {
  float parts[kMatSplits][16][kMatCols];
};

// Stage 1 fused `q4k@t64` / uniform `q4ku@t64` MatmulLaneQuads GEMM + per-tile
// 32-col warp argmax (`splits = 1`, zero `[M, N]` logit writes to DRAM).
// Uses the exact `cs_q4k`/`cb_h` scale+bias decode from `q4k_matrix_nax_impl`
// for 0-ULP parity with `try_q4k_head_f32`.
// Grid: (ceil(N / 32), 1, ceil(M / Height)), Threadgroup: (32, 8, 1) = 256.
// Writes tile-major `partial_vals[tile * M + gr]` (f32) and
// `partial_ids[tile * M + gr]` (i32) so each TG hits 1 contiguous 64B/128B
// cache line per buffer instead of 2*M scattered RMW lines.
template <MatrixFormat Fmt, ushort Height>
METAL_FUNC void q4k_matrix_nax_argmax_p1_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device float* partial_vals,
    device int32_t* partial_ids,
    uint K,
    uint N,
    uint M,
    float softcap,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup MatrixArgmaxShared& shared) {
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU,
      "Argmax Stage 1 supports kFmtQ4K and kFmtQ4KU only");
  static_assert(
      Height == 16 || Height == 32,
      "Argmax Stage 1 Height must be 16 or 32");

  const uint tile = group.x;
  const uint num_tiles = (N + uint(kMatCols) - 1u) / uint(kMatCols);
  const uint row0 = group.z * uint(Height);
  if (tile >= num_tiles || row0 >= M) {
    return;
  }
  const uint live = min(M - row0, uint(Height));
  const uint col0 = tile * uint(kMatCols);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;

  constexpr ushort kFragRows = 16;
  constexpr ushort kBatch = Height / 16;
  constexpr uint kOutputs =
      (uint(kFragRows) * uint(kMatCols)) / uint(kMatThreads);
  constexpr ushort kARowsPerLane = Height / 8;

  constexpr auto desc = matmul2d_descriptor(
      Height,
      kMatCols,
      kMatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const device bfloat* x_rows = x + ulong(row0) * ulong(K);
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(first),
      float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x >> 2u;

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const device ushort* c0_h = reinterpret_cast<const device ushort*>(
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul) +
      ulong(chunk);

  // `g = uint(sg) + 8*k`, so `sub = g & 7 == uint(sg)` is loop-invariant.
  const ulong sb_row_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);
  const device ushort* cs_q4k = nullptr;
  const device half2* cb_h = nullptr;
  const device float2* cb_u = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_row_base;
  } else {
    cs_q4k = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sg);
    cb_h = reinterpret_cast<const device half2*>(biases) + sb_row_base;
  }

  const uint last = live - 1u;
  const device bfloat* xr0 = x_rows +
      ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr1 = x_rows +
      ulong(min(uint(coord.y) + 8u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr2 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr3 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;

  for (uint g = uint(sg); g < groups; g += uint(kMatSplits)) {
    const device ushort* g0_h = c0_h + ulong(g) * 64ul * 8ul;
    const uint sb = g >> 3u;
    const device ushort* gs =
        (Fmt == kFmtQ4K) ? (cs_q4k + ulong(sb) * 64ul * 8ul) : nullptr;
    const device half2* gb_h =
        (Fmt == kFmtQ4K) ? (cb_h + ulong(sb) * 64ul) : nullptr;
    const device float2* gb_u =
        (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;

#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const device ushort* rh4 = g0_h + ulong(j) * 64ul;
      const uint u = uint(rh4[0]) | (uint(rh4[4]) << 16u);

      float s;
      float m;
      if constexpr (Fmt == kFmtQ4KU) {
        const float2 sm = gb_u[8u * uint(j)];
        s = sm.x * 0x1p24f;
        m = sm.y;
      } else {
        const ushort sm = gs[ulong(j) * 64ul];
        const half2 d = gb_h[8u * uint(j)];
        s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
        m = -(float(d.y) * float(sm >> 8u));
      }

      const half2 h0 = half2(
          fma(float2(as_type<half2>(u & 0x000F000Fu)), float2(s), float2(m)));
      const half2 h1 = half2(fma(
          float2(as_type<half2>((u >> 4u) & 0x000F000Fu)),
          float2(s),
          float2(m)));
      const half2 h2 = half2(fma(
          float2(as_type<half2>((u >> 8u) & 0x000F000Fu)),
          float2(s),
          float2(m)));
      const half2 h3 = half2(fma(
          float2(as_type<half2>((u >> 12u) & 0x000F000Fu)),
          float2(s),
          float2(m)));
      first[4u * j + 0u] = h0.x;
      first[4u * j + 1u] = h1.x;
      first[4u * j + 2u] = h2.x;
      first[4u * j + 3u] = h3.x;
      second[4u * j + 0u] = h0.y;
      second[4u * j + 1u] = h1.y;
      second[4u * j + 2u] = h2.y;
      second[4u * j + 3u] = h3.y;
    }

    const ulong off0 = ulong(g * 32u);
    {
      const bfloat4 a0 = *reinterpret_cast<const device bfloat4*>(xr0 + off0);
      const bfloat4 a1 = *reinterpret_cast<const device bfloat4*>(xr1 + off0);
      ct_a[0] = a0.x;
      ct_a[1] = a0.y;
      ct_a[2] = a0.z;
      ct_a[3] = a0.w;
      ct_a[4] = a1.x;
      ct_a[5] = a1.y;
      ct_a[6] = a1.z;
      ct_a[7] = a1.w;
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 a2 = *reinterpret_cast<const device bfloat4*>(xr2 + off0);
        const bfloat4 a3 = *reinterpret_cast<const device bfloat4*>(xr3 + off0);
        ct_a[8] = a2.x;
        ct_a[9] = a2.y;
        ct_a[10] = a2.z;
        ct_a[11] = a2.w;
        ct_a[12] = a3.x;
        ct_a[13] = a3.y;
        ct_a[14] = a3.z;
        ct_a[15] = a3.w;
      }
      op.run(ct_a, first, sums);
    }
    {
      const ulong off1 = off0 + ulong(kMatStep);
      const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(xr0 + off1);
      const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(xr1 + off1);
      ct_a[0] = b0.x;
      ct_a[1] = b0.y;
      ct_a[2] = b0.z;
      ct_a[3] = b0.w;
      ct_a[4] = b1.x;
      ct_a[5] = b1.y;
      ct_a[6] = b1.z;
      ct_a[7] = b1.w;
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 b2 = *reinterpret_cast<const device bfloat4*>(xr2 + off1);
        const bfloat4 b3 = *reinterpret_cast<const device bfloat4*>(xr3 + off1);
        ct_a[8] = b2.x;
        ct_a[9] = b2.y;
        ct_a[10] = b2.z;
        ct_a[11] = b2.w;
        ct_a[12] = b3.x;
        ct_a[13] = b3.y;
        ct_a[14] = b3.z;
        ct_a[15] = b3.w;
      }
      op.run(ct_a, second, sums);
    }
  }

  const uint col = col0 + uint(lane);
  const bool valid_col = (col < N);
#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
    if constexpr (kBatch > 1) {
      if (f > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
      const uint r = uint(coord.y) + offset.y;
      if (r < f_rows) {
        shared.parts[sg][r][uint(coord.x) + offset.x] = float(sums[f * 16 + e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint o = 0; o < kOutputs; ++o) {
      const uint r = uint(sg) + o * uint(kMatSplits);
      if (r >= f_rows) {
        continue;
      }
      uint best_k = 0u;
      int32_t best_i = -1;
      if (valid_col) {
        float total = 0.0f;
#pragma unroll
        for (uint s = 0; s < uint(kMatSplits); ++s) {
          total += shared.parts[s][r][lane];
        }
        best_k = argmax_float_key(argmax_apply_softcap(total, softcap));
        best_i = int32_t(col);
      }
#pragma unroll
      for (ushort mask = 16; mask > 0; mask >>= 1) {
        const uint ok = simd_shuffle_xor(best_k, mask);
        const int32_t oi = simd_shuffle_xor(best_i, mask);
        if (oi >= 0 &&
            (best_i < 0 || ok > best_k || (ok == best_k && oi < best_i))) {
          best_k = ok;
          best_i = oi;
        }
      }
      if (lane == 0u) {
        const uint gr = row0 + first_row + r;
        const ulong out_slot = ulong(tile) * ulong(M) + ulong(gr);
        partial_vals[out_slot] = argmax_key_to_float(best_k);
        partial_ids[out_slot] = best_i;
      }
    }
  }
}

struct ArgmaxP2Shared {
  uint keys[kMatSplits];
  int32_t ids[kMatSplits];
};

// Stage 2 argmax reduction over Stage 1's tile-major `[num_tiles, M]` partial
// winners. Grid: (M, 1, 1), Threadgroup: (256, 1, 1) (8 SGs).
METAL_FUNC void q4k_matrix_nax_u_argmax_p2_impl(
    const device float* partial_vals,
    const device int32_t* partial_ids,
    device int32_t* out_ids,
    uint num_tiles,
    uint M,
    uint row,
    ushort sg,
    ushort lane,
    threadgroup ArgmaxP2Shared& shared) {
  if (row >= M) {
    return;
  }
  const uint tid = uint(sg) * 32u + uint(lane);

  uint best_k = 0u;
  int32_t best_i = -1;
  for (uint t = tid; t < num_tiles; t += uint(kMatThreads)) {
    const ulong idx = ulong(t) * ulong(M) + ulong(row);
    const int32_t ci = partial_ids[idx];
    if (ci >= 0) {
      const uint ck = argmax_float_key(partial_vals[idx]);
      if (best_i < 0 || ck > best_k || (ck == best_k && ci < best_i)) {
        best_k = ck;
        best_i = ci;
      }
    }
  }

#pragma unroll
  for (ushort mask = 16; mask > 0; mask >>= 1) {
    const uint ok = simd_shuffle_xor(best_k, mask);
    const int32_t oi = simd_shuffle_xor(best_i, mask);
    if (oi >= 0 &&
        (best_i < 0 || ok > best_k || (ok == best_k && oi < best_i))) {
      best_k = ok;
      best_i = oi;
    }
  }

  if (lane == 0u) {
    shared.keys[sg] = best_k;
    shared.ids[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    uint k = (lane < kMatSplits) ? shared.keys[lane] : 0u;
    int32_t id = (lane < kMatSplits) ? shared.ids[lane] : -1;
#pragma unroll
    for (ushort mask = 4; mask > 0; mask >>= 1) {
      const uint ok = simd_shuffle_xor(k, mask);
      const int32_t oi = simd_shuffle_xor(id, mask);
      if (oi >= 0 && (id < 0 || ok > k || (ok == k && oi < id))) {
        k = ok;
        id = oi;
      }
    }
    if (lane == 0u) {
      out_ids[row] = id;
    }
  }
}

template <ushort Rows>
struct ColShared {
  union {
    float parts[kMatSplits][Rows][kMatCols];
    uint arrival;
  };
};

// Column-tile decode kernel for Q4_KU, Q4_K, Q5_K, Q6_K, and IQ3_S Tiled64 at
// M = 1 or M = 2 (bfloat16 input -> bfloat16 or float32 output, with optional
// fused SwiGLU store epilogue).
// Grid: (N / 32, splits, 1), Threadgroup: (32, 8, 1) = 256 threads.
// Lane `lane` owns output column `out_col0 + lane`; simdgroup `sg` processes a
// contiguous super-block-aligned slice `[sg_begin, sg_end)` of `[begin, end)`
// so super-block scales/biases load once per super-block and weights unpack
// once across `Rows`.
template <
    MatrixFormat Fmt,
    ushort Rows,
    typename Out,
    MatrixEpilogue Ep = kEpNone>
METAL_FUNC void q4k_col_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device Out* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N,
    uint splits,
    uint2 group,
    ushort sg,
    ushort lane,
    threadgroup ColShared<Rows>& shared,
    const device bfloat* aux = nullptr,
    uint local_tile = ~0u) {
  static_assert(Rows == 1 || Rows == 2, "Rows must be 1 or 2");
  static_assert(
      Fmt == kFmtQ4KU || Fmt == kFmtQ4K || Fmt == kFmtQ5K || Fmt == kFmtQ6K ||
          Fmt == kFmtIQ3S,
      "q4k_col_impl supports Q4KU, Q4K, Q5K, Q6K, and IQ3S");

  const uint global_tile = group.x;
  const uint tile = (local_tile == ~0u) ? global_tile : local_tile;
  const uint split = group.y;
  const uint w_col0 = tile * uint(kMatCols);
  const uint out_col0 = global_tile * uint(kMatCols);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = (split * groups) / splits;
  const uint end = ((split + 1u) * groups) / splits;
  const uint tid = uint(sg) * 32u + uint(lane);

  constexpr uint kWords = (Fmt == kFmtQ5K) ? 5u
      : (Fmt == kFmtQ6K)                   ? 6u
      : (Fmt == kFmtIQ3S)                  ? 3u
                                           : 4u;

  const uint plane_tile = w_col0 >> 6u;
  const uint plane_row = (w_col0 & 63u) + uint(lane);
  const device uint32_t* c0 = w +
      (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) *
          ulong(kWords);
  const ulong sb_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

  const device uint4* cs_sb = nullptr;
  const device float2* cb_u = nullptr;
  const device half2* cb_h2 = nullptr;
  const device half* cb_h1 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_base;
  } else if constexpr (Fmt == kFmtQ4K || Fmt == kFmtQ5K) {
    cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_base;
  } else {
    // kFmtQ6K and kFmtIQ3S: 16 bytes/row/SB in `scales` and 1 half `d` in `biases`.
    cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_base;
  }

  float acc[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    acc[r] = 0.0f;
  }

  const uint span = end - begin;
  const uint sg_begin = begin + (uint(sg) * span) / uint(kMatSplits);
  const uint sg_end = begin + ((uint(sg) + 1u) * span) / uint(kMatSplits);
  uint g = sg_begin;

  while (g < sg_end) {
    const uint sb = g >> 3u;
    const uint sb_end = min((sb + 1u) << 3u, sg_end);

    if constexpr (Fmt == kFmtQ4KU) {
      const float2 sm = cb_u[ulong(sb) * 64ul];
      const float s24 = sm.x * 0x1p24f;
      const float m = sm.y;
      float2 d0[Rows];
      float2 d1[Rows];
      float xs[Rows];
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        d0[r] = float2(0.0f);
        d1[r] = float2(0.0f);
        xs[r] = 0.0f;
      }
      for (; g < sb_end; ++g) {
        const uint4 w4 =
            *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint v = w4[k];
          const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
          const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
          const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
          const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const float4 s4 = f_lo + f_hi;
            xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
      }
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        const float2 d = d0[r] + d1[r];
        acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
      }
    } else if constexpr (Fmt == kFmtQ4K) {
      const half2 d_sb = cb_h2[ulong(sb) * 64ul];
      const float d_x24 = float(d_sb.x) * 0x1p24f;
      const float d_y_neg = -float(d_sb.y);
      const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
      for (; g < sb_end; ++g) {
        const uint sub = g & 7u;
        const uint sm = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
        const float s24 = d_x24 * float(sm & 0xFFu);
        const float m = d_y_neg * float(sm >> 8u);
        const uint4 w4 =
            *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
        float2 d0[Rows];
        float2 d1[Rows];
        float xs[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
          xs[r] = 0.0f;
        }
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint v = w4[k];
          const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
          const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
          const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
          const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const float4 s4 = f_lo + f_hi;
            xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
        }
      }
    } else if constexpr (Fmt == kFmtQ5K) {
      const half2 d_sb = cb_h2[ulong(sb) * 64ul];
      const float d_x24 = float(d_sb.x) * 0x1p24f;
      const float d_y_neg = -float(d_sb.y);
      const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
      for (; g < sb_end; ++g) {
        const uint sub = g & 7u;
        const uint sm = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
        const float s24 = d_x24 * float(sm & 0xFFu);
        const float m = d_y_neg * float(sm >> 8u);
        const device uint32_t* w5 = c0 + ulong(g) * 64ul * 5ul;
        const uint u0 = w5[0];
        const uint u1 = w5[1];
        const uint u2 = w5[2];
        const uint u3 = w5[3];
        const uint u4 = w5[4];
        const uint lo_arr[4] = {
            u0, u1 >> 8u, (u2 >> 16u) | (u3 << 16u), (u3 >> 24u) | (u4 << 8u)};
        const uint hi_arr[4] = {
            (u0 >> 20u) | (u1 << 12u),
            (u1 >> 28u) | (u2 << 4u),
            u3 >> 4u,
            u4 >> 12u};
        float2 d0[Rows];
        float2 d1[Rows];
        float xs[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
          xs[r] = 0.0f;
        }
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint lo20 = lo_arr[k];
          const uint hi20 = hi_arr[k];
          const float2 q0 = float2(
              as_type<half2>((lo20 & 0x1Fu) | ((hi20 << 16u) & 0x001F0000u)));
          const float2 q1 = float2(as_type<half2>(
              ((lo20 >> 5u) & 0x1Fu) | ((hi20 << 11u) & 0x001F0000u)));
          const float2 q2 = float2(as_type<half2>(
              ((lo20 >> 10u) & 0x1Fu) | ((hi20 << 6u) & 0x001F0000u)));
          const float2 q3 = float2(as_type<half2>(
              ((lo20 >> 15u) & 0x1Fu) | ((hi20 << 1u) & 0x001F0000u)));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const float4 s4 = f_lo + f_hi;
            xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
        }
      }
    } else if constexpr (Fmt == kFmtQ6K) {
      const float d_sb = float(cb_h1[ulong(sb) * 64ul]);
      const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
      for (; g < sb_end; ++g) {
        const uint sub = g & 7u;
        const uint pair = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
        const float s_arr[2] = {
            d_sb * float(as_type<char>(uchar(pair & 0xFFu))),
            d_sb * float(as_type<char>(uchar(pair >> 8u)))};
        const device uint2* w2 =
            reinterpret_cast<const device uint2*>(c0 + ulong(g) * 64ul * 6ul);
        const uint2 p0 = w2[0];
        const uint2 p1 = w2[1];
        const uint2 p2 = w2[2];
        const uint lo_arr[4] = {
            p0.x,
            (p0.y >> 16u) | (p1.x << 16u),
            p1.y,
            (p2.x >> 16u) | (p2.y << 16u)};
        const uint hi_arr[4] = {
            (p0.x >> 24u) | (p0.y << 8u),
            p1.x >> 8u,
            (p1.y >> 24u) | (p2.x << 8u),
            p2.y >> 8u};
#pragma unroll
        for (ushort h = 0; h < 2; ++h) {
          float2 d0[Rows];
          float2 d1[Rows];
          float xs[Rows];
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            d0[r] = float2(0.0f);
            d1[r] = float2(0.0f);
            xs[r] = 0.0f;
          }
#pragma unroll
          for (ushort kk = 0; kk < 2; ++kk) {
            const ushort k = h * 2u + kk;
            const uint lo24 = lo_arr[k];
            const uint hi24 = hi_arr[k];
            const float2 q0 = float2(
                as_type<half2>((lo24 & 0x3Fu) | ((hi24 << 16u) & 0x003F0000u)));
            const float2 q1 = float2(as_type<half2>(
                ((lo24 >> 6u) & 0x3Fu) | ((hi24 << 10u) & 0x003F0000u)));
            const float2 q2 = float2(as_type<half2>(
                ((lo24 >> 12u) & 0x3Fu) | ((hi24 << 4u) & 0x003F0000u)));
            const float2 q3 = float2(as_type<half2>(
                ((lo24 >> 18u) & 0x3Fu) | ((hi24 >> 2u) & 0x003F0000u)));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const float4 s4 = f_lo + f_hi;
              xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
          const float s = s_arr[h];
          const float s24 = s * 0x1p24f;
          const float m = -32.0f * s;
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const float2 d = d0[r] + d1[r];
            acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
          }
        }
      }
    } else {
      // kFmtIQ3S
      const float d_sb24 = float(cb_h1[ulong(sb) * 64ul]) * 0x1p24f;
      const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
      for (; g < sb_end; ++g) {
        const uint sub = g & 7u;
        const uint sc = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
        const float s24 = d_sb24 * float(1u + 2u * ((sc >> 8u) & 0xFu));
        const device uint32_t* w3 = c0 + ulong(g) * 64ul * 3ul;
        const uint u0 = w3[0];
        const uint u1 = w3[1];
        const uint u2 = w3[2];
        float2 d0[Rows];
        float2 d1[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
        }
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint qs_w = (k < 2u) ? u0 : u1;
          const uint hw = (qs_w >> (16u * (k & 1u))) & 0xFFFFu;
          const uint idx0 =
              (hw & 0xFFu) | (((sc >> (2u * uint(k))) & 1u) << 8u);
          const uint idx1 =
              (hw >> 8u) | (((sc >> (2u * uint(k) + 1u)) & 1u) << 8u);
          const uint g_lo = kq_iq3s_grid[idx0];
          const uint g_hi = kq_iq3s_grid[idx1];
          const uint sgn = (u2 >> (8u * uint(k))) & 0xFFu;
          const uint sgn_pair = (sgn & 0xFu) | ((sgn >> 4u) << 16u);
          const float2 q0 = float2(as_type<half2>(
              (g_lo & 0xFFu) | ((g_hi << 16u) & 0x00FF0000u) |
              ((sgn_pair << 15u) & 0x80008000u)));
          const float2 q1 = float2(as_type<half2>(
              ((g_lo >> 8u) & 0xFFu) | ((g_hi << 8u) & 0x00FF0000u) |
              ((sgn_pair << 14u) & 0x80008000u)));
          const float2 q2 = float2(as_type<half2>(
              ((g_lo >> 16u) & 0xFFu) | (g_hi & 0x00FF0000u) |
              ((sgn_pair << 13u) & 0x80008000u)));
          const float2 q3 = float2(as_type<half2>(
              (g_lo >> 24u) | ((g_hi >> 8u) & 0x00FF0000u) |
              ((sgn_pair << 12u) & 0x80008000u)));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, acc[r]);
        }
      }
    }
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    shared.parts[sg][r][lane] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float own[Rows];
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        total += shared.parts[s][r][lane];
      }
      own[r] = total;
      if (splits > 1u) {
        partials
            [(ulong(split) * ulong(Rows) + ulong(r)) * ulong(N) +
             ulong(out_col0 + lane)] = total;
      } else {
        const ulong out_idx = ulong(r) * ulong(N) + ulong(out_col0 + lane);
        y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* counter = counters + global_tile;
  if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
    return;
  }
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
      for (uint s = 0; s < splits; ++s) {
        total += (s == split)
            ? own[r]
            : partials
                  [(ulong(s) * ulong(Rows) + ulong(r)) * ulong(N) +
                   ulong(out_col0 + lane)];
      }
      const ulong out_idx = ulong(r) * ulong(N) + ulong(out_col0 + lane);
      y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
    }
  }
  kq_split::split_release(counter, tid);
}

// Fused dual-quant 8-SG column decode kernel for M = 1 or M = 2 computing
// `y = concat(x @ W_a^T, x @ W_b^T, axis=-1)` (`[Rows, N_a + N_b]` BF16) in
// one dispatch with zero warp divergence and zero `grid32` load on `FmtA` TGs.
// Grid: ((N_a + N_b) / 32, splits, 1), TG: (32, 8, 1) = 256.
template <MatrixFormat FmtA, MatrixFormat FmtB, ushort Rows>
METAL_FUNC void q4k_dual_col_impl(
    const device uint32_t* w_a,
    const device uint8_t* scales_a,
    const device void* biases_a,
    const device uint32_t* w_b,
    const device uint8_t* scales_b,
    const device void* biases_b,
    const device bfloat* x,
    device bfloat* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N_a,
    uint N_b,
    uint splits,
    uint2 group,
    ushort sg,
    ushort lane,
    threadgroup ColShared<Rows>& shared) {
  const uint na_tiles = N_a >> 5u;
  const uint n_total = N_a + N_b;
  if (group.x < na_tiles) {
    q4k_col_impl<FmtA, Rows, bfloat, kEpNone>(
        w_a,
        scales_a,
        biases_a,
        x,
        y,
        partials,
        counters,
        K,
        n_total,
        splits,
        group,
        sg,
        lane,
        shared,
        nullptr,
        group.x);
  } else {
    q4k_col_impl<FmtB, Rows, bfloat, kEpNone>(
        w_b,
        scales_b,
        biases_b,
        x,
        y,
        partials,
        counters,
        K,
        n_total,
        splits,
        group,
        sg,
        lane,
        shared,
        nullptr,
        group.x - na_tiles);
  }
}

// Column-tile decode kernel for MLX affine 4-bit group-64 Tiled64 (`a4g64@t64`)
// at M = 1 or M = 2 (bfloat16 input -> bfloat16 output).
// Grid: (N / 32, splits, 1), Threadgroup: (32, 8, 1) = 256 threads.
template <ushort Rows, typename Out>
METAL_FUNC void a4g64_col_impl(
    const device uint32_t* w,
    const device bfloat* scales,
    const device bfloat* biases,
    const device bfloat* x,
    device Out* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N,
    uint splits,
    uint2 group,
    ushort sg,
    ushort lane,
    threadgroup ColShared<Rows>& shared) {
  static_assert(Rows == 1 || Rows == 2, "Rows must be 1 or 2");

  const uint tile = group.x;
  const uint split = group.y;
  const uint col0 = tile * uint(kMatCols);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = (split * groups) / splits;
  const uint end = ((split + 1u) * groups) / splits;
  const uint tid = uint(sg) * 32u + uint(lane);

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(lane);
  const device uint32_t* c0 =
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul;
  const device bfloat* cs_a4 = scales +
      (ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row)) * 4ul;
  const device bfloat* cb_a4 = biases +
      (ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row)) * 4ul;

  float acc[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    acc[r] = 0.0f;
  }

  if constexpr (Rows == 1) {
    // Partition `[begin, end)` contiguously across the 8 SGs: load all 4 BF16
    // scales and biases of each 256-elem super-block once as `bfloat4` (8 B),
    // and factor `s * dot(q, x) + m * sum(x)` across each 64-elem group.
    const uint span = end - begin;
    const uint sg_begin = begin + (uint(sg) * span) / uint(kMatSplits);
    const uint sg_end = begin + ((uint(sg) + 1u) * span) / uint(kMatSplits);
    float row_acc = 0.0f;
    uint g = sg_begin;
    while (g < sg_end) {
      const uint sb = g >> 3u;
      const uint sb_end = min((sb + 1u) << 3u, sg_end);
      const bfloat4 s_sb =
          *reinterpret_cast<const device bfloat4*>(cs_a4 + ulong(sb) * 256ul);
      const bfloat4 b_sb =
          *reinterpret_cast<const device bfloat4*>(cb_a4 + ulong(sb) * 256ul);
      while (g < sb_end) {
        const uint sub = (g >> 1u) & 3u;
        const uint g64_end = min(((g >> 1u) + 1u) << 1u, sb_end);
        const float s24 = float(s_sb[sub]) * 0x1p24f;
        const float m = float(b_sb[sub]);
        float2 d0 = float2(0.0f);
        float2 d1 = float2(0.0f);
        float xs = 0.0f;
        for (; g < g64_end; ++g) {
          const uint4 w4 =
              *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
          const device uint4* xr =
              reinterpret_cast<const device uint4*>(x + ulong(g) * 32ul);
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint4 x8 = xr[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const uint v = w4[k];
            const float4 s4 = f_lo + f_hi;
            xs += (s4.x + s4.y) + (s4.z + s4.w);
            d0 = fma(
                float2(as_type<half2>(v & 0x000F000Fu)),
                float2(f_lo.x, f_hi.x),
                d0);
            d1 = fma(
                float2(as_type<half2>((v >> 4u) & 0x000F000Fu)),
                float2(f_lo.y, f_hi.y),
                d1);
            d0 = fma(
                float2(as_type<half2>((v >> 8u) & 0x000F000Fu)),
                float2(f_lo.z, f_hi.z),
                d0);
            d1 = fma(
                float2(as_type<half2>((v >> 12u) & 0x000F000Fu)),
                float2(f_lo.w, f_hi.w),
                d1);
          }
        }
        const float2 d = d0 + d1;
        row_acc = fma(s24, d.x + d.y, fma(m, xs, row_acc));
      }
    }
    acc[0] = row_acc;
  } else {
    const uint sub_g64 = ((begin + uint(sg)) >> 1u) & 3u;
    const device bfloat* cs_sub = cs_a4 + ulong(sub_g64);
    const device bfloat* cb_sub = cb_a4 + ulong(sub_g64);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
      const uint4 w4 =
          *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
      const uint sb = g >> 3u;
      const float2 s24 = float2(float(cs_sub[ulong(sb) * 256ul]) * 0x1p24f);
      const float2 m2 = float2(float(cb_sub[ulong(sb) * 256ul]));
      const device uint4* xr0 =
          reinterpret_cast<const device uint4*>(x + ulong(g) * 32ul);
      const device uint4* xr1 = reinterpret_cast<const device uint4*>(
          x + ulong(K) + ulong(g) * 32ul);
#pragma unroll
      for (ushort k = 0; k < 4; ++k) {
        const uint v = w4[k];
        const float2 w04 =
            fma(float2(as_type<half2>(v & 0x000F000Fu)), s24, m2);
        const float2 w15 =
            fma(float2(as_type<half2>((v >> 4u) & 0x000F000Fu)), s24, m2);
        const float2 w26 =
            fma(float2(as_type<half2>((v >> 8u) & 0x000F000Fu)), s24, m2);
        const float2 w37 =
            fma(float2(as_type<half2>((v >> 12u) & 0x000F000Fu)), s24, m2);
        const uint4 x0 = xr0[k];
        const float4 f0_lo = float4(as_type<bfloat4>(x0.xy));
        const float4 f0_hi = float4(as_type<bfloat4>(x0.zw));
        acc0 = fma(
            w04.x,
            f0_lo.x,
            fma(w15.x,
                f0_lo.y,
                fma(w26.x, f0_lo.z, fma(w37.x, f0_lo.w, acc0))));
        acc0 = fma(
            w04.y,
            f0_hi.x,
            fma(w15.y,
                f0_hi.y,
                fma(w26.y, f0_hi.z, fma(w37.y, f0_hi.w, acc0))));
        const uint4 x1 = xr1[k];
        const float4 f1_lo = float4(as_type<bfloat4>(x1.xy));
        const float4 f1_hi = float4(as_type<bfloat4>(x1.zw));
        acc1 = fma(
            w04.x,
            f1_lo.x,
            fma(w15.x,
                f1_lo.y,
                fma(w26.x, f1_lo.z, fma(w37.x, f1_lo.w, acc1))));
        acc1 = fma(
            w04.y,
            f1_hi.x,
            fma(w15.y,
                f1_hi.y,
                fma(w26.y, f1_hi.z, fma(w37.y, f1_hi.w, acc1))));
      }
    }
    acc[0] = acc0;
    acc[1] = acc1;
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    shared.parts[sg][r][lane] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float own[Rows];
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        total += shared.parts[s][r][lane];
      }
      own[r] = total;
      if (splits > 1u) {
        partials
            [(ulong(split) * ulong(Rows) + ulong(r)) * ulong(N) +
             ulong(col0 + lane)] = total;
      } else {
        y[ulong(r) * ulong(N) + ulong(col0 + lane)] = Out(total);
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* counter = counters + tile;
  if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
    return;
  }
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
      for (uint s = 0; s < splits; ++s) {
        total += (s == split)
            ? own[r]
            : partials
                  [(ulong(s) * ulong(Rows) + ulong(r)) * ulong(N) +
                   ulong(col0 + lane)];
      }
      y[ulong(r) * ulong(N) + ulong(col0 + lane)] = Out(total);
    }
  }
  kq_split::split_release(counter, tid);
}

struct GenericShared {
  float parts[kMatSplits][kMatCols];
};

// Generic `float` / `half` fallback kernel for uniform-subblock compacted Q4_K
// (`q4ku`) at any M >= 1. Grid: (N / 32, 1, M), Threadgroup: (32, 8, 1) = 256.
template <typename T>
METAL_FUNC void q4k_generic_u_impl(
    const device uint32_t* w,
    const device float2* uniform_biases,
    const device T* x,
    device T* y,
    uint K,
    uint N,
    uint M,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup GenericShared& shared) {
  const uint row = group.z;
  if (row >= M) {
    return;
  }
  const uint col0 = group.x * uint(kMatCols);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(lane);
  const device uint32_t* c0 =
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul;
  const device float2* cb_u =
      uniform_biases + ulong(plane_tile) * ulong(num_sb) * 64ul +
      ulong(plane_row);
  const device T* x_row = x + ulong(row) * ulong(K);

  float acc = 0.0f;
  for (uint g = uint(sg); g < groups; g += uint(kMatSplits)) {
    const uint4 w4 =
        *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
    const float2 sm = cb_u[ulong(g >> 3u) * 64ul];
    const float2 s24 = float2(sm.x * 0x1p24f);
    const float2 m2 = float2(sm.y);
    const device T* xg = x_row + ulong(g) * 32ul;
#pragma unroll
    for (ushort k = 0; k < 4; ++k) {
      const uint v = w4[k];
      const float2 w04 =
          fma(float2(as_type<half2>(v & 0x000F000Fu)), s24, m2);
      const float2 w15 =
          fma(float2(as_type<half2>((v >> 4u) & 0x000F000Fu)), s24, m2);
      const float2 w26 =
          fma(float2(as_type<half2>((v >> 8u) & 0x000F000Fu)), s24, m2);
      const float2 w37 =
          fma(float2(as_type<half2>((v >> 12u) & 0x000F000Fu)), s24, m2);
      const uint base = uint(k) * 8u;
      acc = fma(
          w04.x,
          float(xg[base + 0u]),
          fma(w15.x,
              float(xg[base + 1u]),
              fma(w26.x,
                  float(xg[base + 2u]),
                  fma(w37.x, float(xg[base + 3u]), acc))));
      acc = fma(
          w04.y,
          float(xg[base + 4u]),
          fma(w15.y,
              float(xg[base + 5u]),
              fma(w26.y,
                  float(xg[base + 6u]),
                  fma(w37.y, float(xg[base + 7u]), acc))));
    }
  }

  shared.parts[sg][lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float total = 0.0f;
#pragma unroll
    for (uint s = 0; s < uint(kMatSplits); ++s) {
      total += shared.parts[s][lane];
    }
    y[ulong(row) * ulong(N) + ulong(col0 + lane)] = T(total);
  }
}

// Fused stacked `gate|up` SwiGLU 8-SG MatmulLaneQuads kernel (Option C:
// 256 threads, 16 gate cols `j=0,1` + 16 up cols `j=2,3` in one 32-col NAX
// tile, zero `own[]` register array). Optimal for `Q4_K`/`Q4_KU`/`A4G64` at
// `Height = 16`.
// Grid: (N_half / 16, splits, ceil(M / Height)), TG: (32, 8, 1) = 256.
template <MatrixFormat Fmt, ushort Height>
METAL_FUNC void q4k_matrix_nax_swiglu_stacked_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device bfloat* y,
    device coherent(device) float2* partials,
    device atomic_uint* counters,
    const constant uint& K,
    const constant uint& N_half,
    const constant uint& splits,
    const constant uint& M,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup MatrixShared<Height>& shared) {
  static_assert(
      Height == 8 || Height == 16 || Height == 32,
      "Height must be 8, 16, or 32");
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU || Fmt == kFmtIQ3S || Fmt == kFmtA4G64,
      "Stacked SwiGLU matrix kernel supports Q4K, Q4KU, IQ3S, and A4G64");

  const uint tile = group.x;
  const uint split = group.y;
  const uint row_group = group.z;
  const uint row0 = row_group * uint(Height);
  if (row0 >= M) {
    return;
  }
  const uint live = min(M - row0, uint(Height));
  const uint col0 = tile * 16u;
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = (split * groups) / splits;
  const uint end = ((split + 1u) * groups) / splits;
  const uint tid = uint(sg) * 32u + uint(lane);

  constexpr ushort kOpHeight = (Height < 16) ? 16 : Height;
  constexpr ushort kFragRows = (Height < 16) ? Height : 16;
  constexpr ushort kBatch = (Height + 15) / 16;
  constexpr ushort kARowsPerLane = kOpHeight / 8;

  constexpr auto desc = matmul2d_descriptor(
      kOpHeight,
      kMatCols,
      kMatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const device bfloat* x_rows = x + ulong(row0) * ulong(K);
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(first),
      float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x >> 2u;

  constexpr uint kWords = (Fmt == kFmtIQ3S) ? 3u : 4u;
  const uint plane_tile_g = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);

  const device uint32_t* c0 = w +
      (ulong(plane_tile_g) * ulong(groups) * 64ul + ulong(plane_row)) *
          ulong(kWords);
  const device ushort* c0_h =
      reinterpret_cast<const device ushort*>(c0) + ulong(chunk);

  const uint sub = (begin + uint(sg)) & 7u;
  const uint sub_g64 = ((begin + uint(sg)) >> 1u) & 3u;
  const ulong sb_row_base =
      ulong(plane_tile_g) * ulong(num_sb) * 64ul + ulong(plane_row);

  const device ushort* cs_u16 = nullptr;
  const device half2* cb_h2 = nullptr;
  const device half* cb_h1 = nullptr;
  const device float2* cb_u = nullptr;
  const device bfloat* cs_a4 = nullptr;
  const device bfloat* cb_a4 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    (void)sub;
    (void)sub_g64;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_row_base;
  } else if constexpr (Fmt == kFmtA4G64) {
    (void)sub;
    cs_a4 = reinterpret_cast<const device bfloat*>(scales) +
        sb_row_base * 4ul + ulong(sub_g64);
    cb_a4 = reinterpret_cast<const device bfloat*>(biases) +
        sb_row_base * 4ul + ulong(sub_g64);
  } else if constexpr (Fmt == kFmtIQ3S) {
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_row_base;
  } else {
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_row_base;
  }

  const uint last = live - 1u;
  const device bfloat* xr0 = x_rows +
      ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr1 = (Height > 8)
      ? (x_rows + ulong(min(uint(coord.y) + 8u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr2 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr3 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;

  for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
    const uint sb = g >> 3u;
    const ulong half_tiles = ulong(N_half >> 6u);
    const ulong sb_half = half_tiles * ulong(K >> 8u) * 64ul;

    if constexpr (Fmt == kFmtIQ3S) {
      const ulong w_half_u32 = half_tiles * ulong(K >> 5u) * 64ul * 3ul;
      const device uint32_t* g0 = c0 + ulong(g) * 64ul * 3ul;
      const device ushort* gs_u16 = cs_u16 + ulong(sb) * 64ul * 8ul;
      const device half* gb_h1 = cb_h1 + ulong(sb) * 64ul;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const ulong jl = ulong(j & 1u);
        const device uint32_t* gj =
            g0 + ((j >= 2u) ? w_half_u32 : 0ul) + jl * 24ul;
        const device uint8_t* rb =
            reinterpret_cast<const device uint8_t*>(gj) + ulong(chunk);
        const uint w2 = gj[2];
        const uint sc =
            uint(gs_u16[((j >= 2u) ? (sb_half * 8ul) : 0ul) + jl * 64ul]);
        const float d = float(gb_h1[((j >= 2u) ? sb_half : 0ul) + 8ul * jl]);
        const float s24 = (d * float(1u + 2u * ((sc >> 8u) & 0xFu))) * 0x1p24f;
        const uint idx_lo = uint(rb[0]) | (((sc >> uint(chunk)) & 1u) << 8u);
        const uint idx_hi =
            uint(rb[4]) | (((sc >> (4u + uint(chunk))) & 1u) << 8u);
        const uint g_lo = kq_iq3s_grid[idx_lo];
        const uint g_hi = kq_iq3s_grid[idx_hi];
        const uint sgn_pair = ((w2 >> (4u * uint(chunk))) & 0xFu) |
            (((w2 >> (16u + 4u * uint(chunk))) & 0xFu) << 16u);
        const uint q0 = (g_lo & 0xFFu) | ((g_hi << 16u) & 0x00FF0000u) |
            ((sgn_pair << 15u) & 0x80008000u);
        const uint q1 = ((g_lo >> 8u) & 0xFFu) | ((g_hi << 8u) & 0x00FF0000u) |
            ((sgn_pair << 14u) & 0x80008000u);
        const uint q2 = ((g_lo >> 16u) & 0xFFu) | (g_hi & 0x00FF0000u) |
            ((sgn_pair << 13u) & 0x80008000u);
        const uint q3 = (g_lo >> 24u) | ((g_hi >> 8u) & 0x00FF0000u) |
            ((sgn_pair << 12u) & 0x80008000u);
        const half2 h0 = half2(float2(as_type<half2>(q0)) * float2(s24));
        const half2 h1 = half2(float2(as_type<half2>(q1)) * float2(s24));
        const half2 h2 = half2(float2(as_type<half2>(q2)) * float2(s24));
        const half2 h3 = half2(float2(as_type<half2>(q3)) * float2(s24));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }
    } else {
      const ulong w_half_u16 = half_tiles * ulong(K >> 5u) * 64ul * 8ul;
      const device ushort* g0_h = c0_h + ulong(g) * 64ul * 8ul;
      const device ushort* gs_u16 =
          (Fmt == kFmtQ4K) ? (cs_u16 + ulong(sb) * 64ul * 8ul) : nullptr;
      const device half2* gb_h2 =
          (Fmt == kFmtQ4K) ? (cb_h2 + ulong(sb) * 64ul) : nullptr;
      const device float2* gb_u =
          (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;
      const device bfloat* gs_a4 =
          (Fmt == kFmtA4G64) ? (cs_a4 + ulong(sb) * 256ul) : nullptr;
      const device bfloat* gb_a4 =
          (Fmt == kFmtA4G64) ? (cb_a4 + ulong(sb) * 256ul) : nullptr;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const ulong jl = ulong(j & 1u);
        const device ushort* rh4 =
            g0_h + ((j >= 2u) ? w_half_u16 : 0ul) + jl * 64ul;
        const uint u = uint(rh4[0]) | (uint(rh4[4]) << 16u);
        float s;
        float m;
        if constexpr (Fmt == kFmtQ4KU) {
          const float2 sm = gb_u[((j >= 2u) ? sb_half : 0ul) + 8ul * jl];
          s = sm.x * 0x1p24f;
          m = sm.y;
        } else if constexpr (Fmt == kFmtA4G64) {
          const ulong a4_off = ((j >= 2u) ? (sb_half * 4ul) : 0ul) + jl * 32ul;
          s = float(gs_a4[a4_off]) * 0x1p24f;
          m = float(gb_a4[a4_off]);
        } else {
          const ushort sm =
              gs_u16[((j >= 2u) ? (sb_half * 8ul) : 0ul) + jl * 64ul];
          const half2 d = gb_h2[((j >= 2u) ? sb_half : 0ul) + 8ul * jl];
          s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
          m = -(float(d.y) * float(sm >> 8u));
        }
        const half2 h0 = half2(fma(
            float2(as_type<half2>(u & 0x000F000Fu)), float2(s), float2(m)));
        const half2 h1 = half2(fma(
            float2(as_type<half2>((u >> 4u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h2 = half2(fma(
            float2(as_type<half2>((u >> 8u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h3 = half2(fma(
            float2(as_type<half2>((u >> 12u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }
    }

    const ulong off0 = ulong(g * 32u);
    {
      const bfloat4 a0 = *reinterpret_cast<const device bfloat4*>(xr0 + off0);
      ct_a[0] = a0.x;
      ct_a[1] = a0.y;
      ct_a[2] = a0.z;
      ct_a[3] = a0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 a1 = *reinterpret_cast<const device bfloat4*>(xr1 + off0);
        ct_a[4] = a1.x;
        ct_a[5] = a1.y;
        ct_a[6] = a1.z;
        ct_a[7] = a1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 a2 = *reinterpret_cast<const device bfloat4*>(xr2 + off0);
        const bfloat4 a3 = *reinterpret_cast<const device bfloat4*>(xr3 + off0);
        ct_a[8] = a2.x;
        ct_a[9] = a2.y;
        ct_a[10] = a2.z;
        ct_a[11] = a2.w;
        ct_a[12] = a3.x;
        ct_a[13] = a3.y;
        ct_a[14] = a3.z;
        ct_a[15] = a3.w;
      }
      op.run(ct_a, first, sums);
    }
    {
      const ulong off1 = off0 + ulong(kMatStep);
      const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(xr0 + off1);
      ct_a[0] = b0.x;
      ct_a[1] = b0.y;
      ct_a[2] = b0.z;
      ct_a[3] = b0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(xr1 + off1);
        ct_a[4] = b1.x;
        ct_a[5] = b1.y;
        ct_a[6] = b1.z;
        ct_a[7] = b1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 b2 = *reinterpret_cast<const device bfloat4*>(xr2 + off1);
        const bfloat4 b3 = *reinterpret_cast<const device bfloat4*>(xr3 + off1);
        ct_a[8] = b2.x;
        ct_a[9] = b2.y;
        ct_a[10] = b2.z;
        ct_a[11] = b2.w;
        ct_a[12] = b3.x;
        ct_a[13] = b3.y;
        ct_a[14] = b3.z;
        ct_a[15] = b3.w;
      }
      op.run(ct_a, second, sums);
    }
  }

  const uint r = tid >> 4u;
  const uint c = tid & 15u;

#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
    if constexpr (kBatch > 1) {
      if (f > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
#pragma unroll
    for (ushort e = 0; e < 16; ++e) {
      const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
      if (offset.y >= Height) {
        continue;
      }
      const uint rr = uint(coord.y) + offset.y;
      if (rr < f_rows) {
        shared.parts[sg][rr][uint(coord.x) + offset.x] =
            float(sums[f * 16 + e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < f_rows) {
      float tg = 0.0f;
      float tu = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        tg += shared.parts[s][r][c];
        tu += shared.parts[s][r][c + 16u];
      }
      const uint gr = row0 + first_row + r;
      if (splits > 1u) {
        partials
            [(ulong(split) * ulong(M) + ulong(gr)) * ulong(N_half) +
             ulong(col0 + c)] = float2(tg, tu);
      } else {
        y[ulong(gr) * ulong(N_half) + ulong(col0 + c)] =
            matrix_bf16_swiglu(bfloat(tg), bfloat(tu));
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* counter = counters + row_group * (N_half >> 4u) + tile;
  if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
    return;
  }
#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
    if (r < f_rows) {
      const uint gr = row0 + first_row + r;
      float2 total = float2(0.0f);
      for (uint s = 0; s < splits; ++s) {
        total += partials
            [(ulong(s) * ulong(M) + ulong(gr)) * ulong(N_half) +
             ulong(col0 + c)];
      }
      y[ulong(gr) * ulong(N_half) + ulong(col0 + c)] =
          matrix_bf16_swiglu(bfloat(total.x), bfloat(total.y));
    }
  }
  kq_split::split_release(counter, tid);
}

// Fused stacked `gate|up` SwiGLU 16-SG MatmulLaneQuads kernel (Option D:
// 512 threads = 8 SGs on 32 contiguous gate cols + 8 SGs on 32 contiguous up
// cols sharing L1 `x` loads with zero cache-line splitting, reusing the same
// 8KB/16KB `MatrixShared` in two phases). `HasSplitK = false` compiles out the
// split-K path for `Height = 32` (`splits == 1`) so 32 FP32 accumulators stay
// register-spill-free on Apple10.
// Grid: (N_half / 32, splits, ceil(M / Height)), TG: (32, 16, 1) = 512.
template <MatrixFormat Fmt, ushort Height, bool HasSplitK>
METAL_FUNC void q4k_matrix_nax_swiglu_stacked_512_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device bfloat* y,
    device coherent(device) float2* partials,
    device atomic_uint* counters,
    const constant uint& K,
    const constant uint& N_half,
    const constant uint& splits,
    const constant uint& M,
    uint3 group,
    ushort sg_all,
    ushort lane,
    threadgroup MatrixShared<Height>& shared) {
  static_assert(
      Height == 8 || Height == 16 || Height == 32,
      "Height must be 8, 16, or 32");
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU || Fmt == kFmtIQ3S || Fmt == kFmtA4G64,
      "Stacked SwiGLU 512T matrix kernel supports Q4K, Q4KU, IQ3S, and A4G64");

  const uint tile = group.x;
  const uint split = HasSplitK ? group.y : 0u;
  const uint row_group = group.z;
  const uint row0 = row_group * uint(Height);
  if (row0 >= M) {
    return;
  }
  const uint live = min(M - row0, uint(Height));
  const uint col0 = tile * 32u;
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = HasSplitK ? ((split * groups) / splits) : 0u;
  const uint end = HasSplitK ? (((split + 1u) * groups) / splits) : groups;

  const uint is_up = uint(sg_all) >> 3u;
  const ushort sg = sg_all & 7u;
  const uint tid = uint(sg_all) * 32u + uint(lane);

  constexpr ushort kOpHeight = (Height < 16) ? 16 : Height;
  constexpr ushort kFragRows = (Height < 16) ? Height : 16;
  constexpr ushort kBatch = (Height + 15) / 16;
  constexpr ushort kARowsPerLane = kOpHeight / 8;

  constexpr auto desc = matmul2d_descriptor(
      kOpHeight,
      kMatCols,
      kMatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const device bfloat* x_rows = x + ulong(row0) * ulong(K);
  auto ct_a =
      op.template get_left_input_cooperative_tensor<bfloat, half, float>();
  auto first =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second =
      op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(first),
      float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x >> 2u;

  constexpr uint kWords = (Fmt == kFmtIQ3S) ? 3u : 4u;
  const uint plane_tile = (col0 >> 6u) + is_up * (N_half >> 6u);
  const uint plane_row = (col0 & 63u) + uint(coord.y);

  const device uint32_t* c0 = w +
      (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) *
          ulong(kWords);
  const device ushort* c0_h =
      reinterpret_cast<const device ushort*>(c0) + ulong(chunk);

  const uint sub = HasSplitK ? ((begin + uint(sg)) & 7u) : uint(sg);
  const uint sub_g64 =
      HasSplitK ? (((begin + uint(sg)) >> 1u) & 3u) : (uint(sg) >> 1u);
  const ulong sb_row_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

  const device ushort* cs_u16 = nullptr;
  const device half2* cb_h2 = nullptr;
  const device half* cb_h1 = nullptr;
  const device float2* cb_u = nullptr;
  const device bfloat* cs_a4 = nullptr;
  const device bfloat* cb_a4 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    (void)sub;
    (void)sub_g64;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_row_base;
  } else if constexpr (Fmt == kFmtA4G64) {
    (void)sub;
    cs_a4 = reinterpret_cast<const device bfloat*>(scales) +
        sb_row_base * 4ul + ulong(sub_g64);
    cb_a4 = reinterpret_cast<const device bfloat*>(biases) +
        sb_row_base * 4ul + ulong(sub_g64);
  } else if constexpr (Fmt == kFmtIQ3S) {
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_row_base;
  } else {
    (void)sub_g64;
    cs_u16 = reinterpret_cast<const device ushort*>(scales) +
        sb_row_base * 8ul + ulong(sub);
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_row_base;
  }

  const uint last = live - 1u;
  const device bfloat* xr0 = x_rows +
      ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr1 = (Height > 8)
      ? (x_rows + ulong(min(uint(coord.y) + 8u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr2 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr3 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;

  for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
    const uint sb = g >> 3u;

    if constexpr (Fmt == kFmtIQ3S) {
      const device uint32_t* g0 = c0 + ulong(g) * 64ul * 3ul;
      const device ushort* gs_u16 = cs_u16 + ulong(sb) * 64ul * 8ul;
      const device half* gb_h1 = cb_h1 + ulong(sb) * 64ul;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const device uint32_t* gj = g0 + ulong(j) * 24ul;
        const device uint8_t* rb =
            reinterpret_cast<const device uint8_t*>(gj) + ulong(chunk);
        const uint w2 = gj[2];
        const uint sc = uint(gs_u16[ulong(j) * 64ul]);
        const float d = float(gb_h1[8u * uint(j)]);
        const float s24 = (d * float(1u + 2u * ((sc >> 8u) & 0xFu))) * 0x1p24f;
        const uint idx_lo = uint(rb[0]) | (((sc >> uint(chunk)) & 1u) << 8u);
        const uint idx_hi =
            uint(rb[4]) | (((sc >> (4u + uint(chunk))) & 1u) << 8u);
        const uint g_lo = kq_iq3s_grid[idx_lo];
        const uint g_hi = kq_iq3s_grid[idx_hi];
        const uint sgn_pair = ((w2 >> (4u * uint(chunk))) & 0xFu) |
            (((w2 >> (16u + 4u * uint(chunk))) & 0xFu) << 16u);
        const uint q0 = (g_lo & 0xFFu) | ((g_hi << 16u) & 0x00FF0000u) |
            ((sgn_pair << 15u) & 0x80008000u);
        const uint q1 = ((g_lo >> 8u) & 0xFFu) | ((g_hi << 8u) & 0x00FF0000u) |
            ((sgn_pair << 14u) & 0x80008000u);
        const uint q2 = ((g_lo >> 16u) & 0xFFu) | (g_hi & 0x00FF0000u) |
            ((sgn_pair << 13u) & 0x80008000u);
        const uint q3 = (g_lo >> 24u) | ((g_hi >> 8u) & 0x00FF0000u) |
            ((sgn_pair << 12u) & 0x80008000u);
        const half2 h0 = half2(float2(as_type<half2>(q0)) * float2(s24));
        const half2 h1 = half2(float2(as_type<half2>(q1)) * float2(s24));
        const half2 h2 = half2(float2(as_type<half2>(q2)) * float2(s24));
        const half2 h3 = half2(float2(as_type<half2>(q3)) * float2(s24));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }
    } else {
      const device ushort* g0_h = c0_h + ulong(g) * 64ul * 8ul;
      const device ushort* gs_u16 =
          (Fmt == kFmtQ4K) ? (cs_u16 + ulong(sb) * 64ul * 8ul) : nullptr;
      const device half2* gb_h2 =
          (Fmt == kFmtQ4K) ? (cb_h2 + ulong(sb) * 64ul) : nullptr;
      const device float2* gb_u =
          (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;
      const device bfloat* gs_a4 =
          (Fmt == kFmtA4G64) ? (cs_a4 + ulong(sb) * 256ul) : nullptr;
      const device bfloat* gb_a4 =
          (Fmt == kFmtA4G64) ? (cb_a4 + ulong(sb) * 256ul) : nullptr;
#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const device ushort* rh4 = g0_h + ulong(j) * 64ul;
        const uint u = uint(rh4[0]) | (uint(rh4[4]) << 16u);
        float s;
        float m;
        if constexpr (Fmt == kFmtQ4KU) {
          const float2 sm = gb_u[8u * uint(j)];
          s = sm.x * 0x1p24f;
          m = sm.y;
        } else if constexpr (Fmt == kFmtA4G64) {
          s = float(gs_a4[ulong(j) * 32ul]) * 0x1p24f;
          m = float(gb_a4[ulong(j) * 32ul]);
        } else {
          const ushort sm = gs_u16[ulong(j) * 64ul];
          const half2 d = gb_h2[8u * uint(j)];
          s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
          m = -(float(d.y) * float(sm >> 8u));
        }
        const half2 h0 = half2(fma(
            float2(as_type<half2>(u & 0x000F000Fu)), float2(s), float2(m)));
        const half2 h1 = half2(fma(
            float2(as_type<half2>((u >> 4u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h2 = half2(fma(
            float2(as_type<half2>((u >> 8u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h3 = half2(fma(
            float2(as_type<half2>((u >> 12u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }
    }

    const ulong off0 = ulong(g * 32u);
    {
      const bfloat4 a0 = *reinterpret_cast<const device bfloat4*>(xr0 + off0);
      ct_a[0] = a0.x;
      ct_a[1] = a0.y;
      ct_a[2] = a0.z;
      ct_a[3] = a0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 a1 = *reinterpret_cast<const device bfloat4*>(xr1 + off0);
        ct_a[4] = a1.x;
        ct_a[5] = a1.y;
        ct_a[6] = a1.z;
        ct_a[7] = a1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 a2 = *reinterpret_cast<const device bfloat4*>(xr2 + off0);
        const bfloat4 a3 = *reinterpret_cast<const device bfloat4*>(xr3 + off0);
        ct_a[8] = a2.x;
        ct_a[9] = a2.y;
        ct_a[10] = a2.z;
        ct_a[11] = a2.w;
        ct_a[12] = a3.x;
        ct_a[13] = a3.y;
        ct_a[14] = a3.z;
        ct_a[15] = a3.w;
      }
      op.run(ct_a, first, sums);
    }
    {
      const ulong off1 = off0 + ulong(kMatStep);
      const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(xr0 + off1);
      ct_a[0] = b0.x;
      ct_a[1] = b0.y;
      ct_a[2] = b0.z;
      ct_a[3] = b0.w;
      if constexpr (Height == 8) {
        ct_a[4] = bfloat(0.0f);
        ct_a[5] = bfloat(0.0f);
        ct_a[6] = bfloat(0.0f);
        ct_a[7] = bfloat(0.0f);
      } else {
        const bfloat4 b1 = *reinterpret_cast<const device bfloat4*>(xr1 + off1);
        ct_a[4] = b1.x;
        ct_a[5] = b1.y;
        ct_a[6] = b1.z;
        ct_a[7] = b1.w;
      }
      if constexpr (kARowsPerLane > 2) {
        const bfloat4 b2 = *reinterpret_cast<const device bfloat4*>(xr2 + off1);
        const bfloat4 b3 = *reinterpret_cast<const device bfloat4*>(xr3 + off1);
        ct_a[8] = b2.x;
        ct_a[9] = b2.y;
        ct_a[10] = b2.z;
        ct_a[11] = b2.w;
        ct_a[12] = b3.x;
        ct_a[13] = b3.y;
        ct_a[14] = b3.z;
        ct_a[15] = b3.w;
      }
      op.run(ct_a, second, sums);
    }
  }

  const uint r = tid >> 5u;
  const uint c = tid & 31u;
  if constexpr (!HasSplitK) {
    (void)partials;
    (void)counters;
    (void)splits;
  }

#pragma unroll
  for (ushort f = 0; f < kBatch; ++f) {
    const uint first_row = uint(f) * 16u;
    const uint f_rows =
        (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
    if constexpr (kBatch > 1) {
      if (f > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    if (is_up == 0u) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
        if (offset.y >= Height) {
          continue;
        }
        const uint rr = uint(coord.y) + offset.y;
        if (rr < f_rows) {
          shared.parts[sg][rr][uint(coord.x) + offset.x] =
              float(sums[f * 16 + e]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tg = 0.0f;
    if (r < f_rows) {
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        tg += shared.parts[s][r][c];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_up == 1u) {
#pragma unroll
      for (ushort e = 0; e < 16; ++e) {
        const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
        if (offset.y >= Height) {
          continue;
        }
        const uint rr = uint(coord.y) + offset.y;
        if (rr < f_rows) {
          shared.parts[sg][rr][uint(coord.x) + offset.x] =
              float(sums[f * 16 + e]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (r < f_rows) {
      float tu = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        tu += shared.parts[s][r][c];
      }
      const uint gr = row0 + first_row + r;
      if constexpr (HasSplitK) {
        if (splits > 1u) {
          partials
              [(ulong(split) * ulong(M) + ulong(gr)) * ulong(N_half) +
               ulong(col0 + c)] = float2(tg, tu);
          continue;
        }
      }
      y[ulong(gr) * ulong(N_half) + ulong(col0 + c)] =
          matrix_bf16_swiglu(bfloat(tg), bfloat(tu));
    }
  }

  if constexpr (HasSplitK) {
    if (splits <= 1u) {
      return;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* counter = counters + row_group * (N_half >> 5u) + tile;
    if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
      return;
    }
#pragma unroll
    for (ushort f = 0; f < kBatch; ++f) {
      const uint first_row = uint(f) * 16u;
      const uint f_rows =
          (live > first_row) ? min(live - first_row, uint(kFragRows)) : 0u;
      if (r < f_rows) {
        const uint gr = row0 + first_row + r;
        float2 total = float2(0.0f);
        for (uint s = 0; s < splits; ++s) {
          total += partials
              [(ulong(s) * ulong(M) + ulong(gr)) * ulong(N_half) +
               ulong(col0 + c)];
        }
        y[ulong(gr) * ulong(N_half) + ulong(col0 + c)] =
            matrix_bf16_swiglu(bfloat(total.x), bfloat(total.y));
      }
    }
    kq_split::split_release(counter, tid);
  }
}

// Fused stacked `gate|up` SwiGLU 8-SG column decode kernel (`M = 1, 2`) for
// Q4_K, uniform Q4_KU, IQ3_S, and A4G64 Tiled64 weights (`[2 * N_half, K]`).
// Lanes `0..15` compute 16 gate columns and lanes `16..31` compute the matching
// 16 up columns sharing `x` reads; `simd_shuffle_xor(total, 16)` pairs them in
// registers before writing `matrix_bf16_swiglu(bfloat(gate), bfloat(up))`.
// Grid: (N_half / 16, splits, 1), TG: (32, 8, 1) = 256.
template <MatrixFormat Fmt, ushort Rows>
METAL_FUNC void q4k_col_swiglu_stacked_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device bfloat* y,
    device coherent(device) float* partials,
    device atomic_uint* counters,
    uint K,
    uint N_half,
    uint splits,
    uint2 group,
    ushort sg,
    ushort lane,
    threadgroup ColShared<Rows>& shared) {
  static_assert(Rows == 1 || Rows == 2, "Rows must be 1 or 2");
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU || Fmt == kFmtIQ3S || Fmt == kFmtA4G64,
      "Stacked SwiGLU col kernel supports Q4K, Q4KU, IQ3S, and A4G64");

  const uint tile = group.x;
  const uint split = group.y;
  const uint col0 = tile * 16u;
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint begin = (split * groups) / splits;
  const uint end = ((split + 1u) * groups) / splits;
  const uint tid = uint(sg) * 32u + uint(lane);

  constexpr uint kWords = (Fmt == kFmtIQ3S) ? 3u : 4u;

  const uint is_up = uint(lane) >> 4u;
  const uint lc = uint(lane) & 15u;
  const uint plane_tile = (col0 >> 6u) + is_up * (N_half >> 6u);
  const uint plane_row = (col0 & 63u) + lc;

  const device uint32_t* c0 = w +
      (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) *
          ulong(kWords);
  const ulong sb_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

  const device uint4* cs_sb = nullptr;
  const device float2* cb_u = nullptr;
  const device half2* cb_h2 = nullptr;
  const device half* cb_h1 = nullptr;
  const device bfloat* cs_a4 = nullptr;
  const device bfloat* cb_a4 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_base;
  } else if constexpr (Fmt == kFmtQ4K) {
    cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_base;
  } else if constexpr (Fmt == kFmtIQ3S) {
    cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
    cb_h1 = reinterpret_cast<const device half*>(biases) + sb_base;
  } else {
    cs_a4 = reinterpret_cast<const device bfloat*>(scales) + sb_base * 4ul;
    cb_a4 = reinterpret_cast<const device bfloat*>(biases) + sb_base * 4ul;
  }

  float acc[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    acc[r] = 0.0f;
  }

  if constexpr (Fmt == kFmtA4G64 && Rows == 2) {
    const uint sub_g64 = ((begin + uint(sg)) >> 1u) & 3u;
    const device bfloat* cs_sub = cs_a4 + ulong(sub_g64);
    const device bfloat* cb_sub = cb_a4 + ulong(sub_g64);
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
      const uint4 w4 =
          *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
      const uint sb = g >> 3u;
      const float2 s24 = float2(float(cs_sub[ulong(sb) * 256ul]) * 0x1p24f);
      const float2 m2 = float2(float(cb_sub[ulong(sb) * 256ul]));
      const device uint4* xr0 =
          reinterpret_cast<const device uint4*>(x + ulong(g) * 32ul);
      const device uint4* xr1 = reinterpret_cast<const device uint4*>(
          x + ulong(K) + ulong(g) * 32ul);
#pragma unroll
      for (ushort k = 0; k < 4; ++k) {
        const uint v = w4[k];
        const float2 w04 =
            fma(float2(as_type<half2>(v & 0x000F000Fu)), s24, m2);
        const float2 w15 =
            fma(float2(as_type<half2>((v >> 4u) & 0x000F000Fu)), s24, m2);
        const float2 w26 =
            fma(float2(as_type<half2>((v >> 8u) & 0x000F000Fu)), s24, m2);
        const float2 w37 =
            fma(float2(as_type<half2>((v >> 12u) & 0x000F000Fu)), s24, m2);
        const uint4 x0 = xr0[k];
        const float4 f0_lo = float4(as_type<bfloat4>(x0.xy));
        const float4 f0_hi = float4(as_type<bfloat4>(x0.zw));
        acc0 = fma(
            w04.x,
            f0_lo.x,
            fma(w15.x,
                f0_lo.y,
                fma(w26.x, f0_lo.z, fma(w37.x, f0_lo.w, acc0))));
        acc0 = fma(
            w04.y,
            f0_hi.x,
            fma(w15.y,
                f0_hi.y,
                fma(w26.y, f0_hi.z, fma(w37.y, f0_hi.w, acc0))));
        const uint4 x1 = xr1[k];
        const float4 f1_lo = float4(as_type<bfloat4>(x1.xy));
        const float4 f1_hi = float4(as_type<bfloat4>(x1.zw));
        acc1 = fma(
            w04.x,
            f1_lo.x,
            fma(w15.x,
                f1_lo.y,
                fma(w26.x, f1_lo.z, fma(w37.x, f1_lo.w, acc1))));
        acc1 = fma(
            w04.y,
            f1_hi.x,
            fma(w15.y,
                f1_hi.y,
                fma(w26.y, f1_hi.z, fma(w37.y, f1_hi.w, acc1))));
      }
    }
    acc[0] = acc0;
    acc[1] = acc1;
  } else {
    const uint span = end - begin;
    const uint sg_begin = begin + (uint(sg) * span) / uint(kMatSplits);
    const uint sg_end = begin + ((uint(sg) + 1u) * span) / uint(kMatSplits);
    uint g = sg_begin;
    while (g < sg_end) {
      const uint sb = g >> 3u;
      const uint sb_end = min((sb + 1u) << 3u, sg_end);
      if constexpr (Fmt == kFmtQ4KU) {
        const float2 sm = cb_u[ulong(sb) * 64ul];
        const float s24 = sm.x * 0x1p24f;
        const float m = sm.y;
        float2 d0[Rows];
        float2 d1[Rows];
        float xs[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
          xs[r] = 0.0f;
        }
        for (; g < sb_end; ++g) {
          const uint4 w4 = *reinterpret_cast<const device uint4*>(
              c0 + ulong(g) * 64ul * 4ul);
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint v = w4[k];
            const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
            const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
            const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
            const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const float4 s4 = f_lo + f_hi;
              xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
        }
      } else if constexpr (Fmt == kFmtQ4K) {
        const half2 d_sb = cb_h2[ulong(sb) * 64ul];
        const float d_x24 = float(d_sb.x) * 0x1p24f;
        const float d_y_neg = -float(d_sb.y);
        const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
        for (; g < sb_end; ++g) {
          const uint sub = g & 7u;
          const uint sm = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
          const float s24 = d_x24 * float(sm & 0xFFu);
          const float m = d_y_neg * float(sm >> 8u);
          const uint4 w4 = *reinterpret_cast<const device uint4*>(
              c0 + ulong(g) * 64ul * 4ul);
          float2 d0[Rows];
          float2 d1[Rows];
          float xs[Rows];
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            d0[r] = float2(0.0f);
            d1[r] = float2(0.0f);
            xs[r] = 0.0f;
          }
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint v = w4[k];
            const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
            const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
            const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
            const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const float4 s4 = f_lo + f_hi;
              xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const float2 d = d0[r] + d1[r];
            acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
          }
        }
      } else if constexpr (Fmt == kFmtIQ3S) {
        const float d_sb24 = float(cb_h1[ulong(sb) * 64ul]) * 0x1p24f;
        const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
        for (; g < sb_end; ++g) {
          const uint sub = g & 7u;
          const uint sc = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
          const float s24 = d_sb24 * float(1u + 2u * ((sc >> 8u) & 0xFu));
          const device uint32_t* w3 = c0 + ulong(g) * 64ul * 3ul;
          const uint u0 = w3[0];
          const uint u1 = w3[1];
          const uint u2 = w3[2];
          float2 d0[Rows];
          float2 d1[Rows];
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            d0[r] = float2(0.0f);
            d1[r] = float2(0.0f);
          }
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint qs_w = (k < 2u) ? u0 : u1;
            const uint hw = (qs_w >> (16u * (k & 1u))) & 0xFFFFu;
            const uint idx0 =
                (hw & 0xFFu) | (((sc >> (2u * uint(k))) & 1u) << 8u);
            const uint idx1 =
                (hw >> 8u) | (((sc >> (2u * uint(k) + 1u)) & 1u) << 8u);
            const uint g_lo = kq_iq3s_grid[idx0];
            const uint g_hi = kq_iq3s_grid[idx1];
            const uint sgn = (u2 >> (8u * uint(k))) & 0xFFu;
            const uint sgn_pair = (sgn & 0xFu) | ((sgn >> 4u) << 16u);
            const float2 q0 = float2(as_type<half2>(
                (g_lo & 0xFFu) | ((g_hi << 16u) & 0x00FF0000u) |
                ((sgn_pair << 15u) & 0x80008000u)));
            const float2 q1 = float2(as_type<half2>(
                ((g_lo >> 8u) & 0xFFu) | ((g_hi << 8u) & 0x00FF0000u) |
                ((sgn_pair << 14u) & 0x80008000u)));
            const float2 q2 = float2(as_type<half2>(
                ((g_lo >> 16u) & 0xFFu) | (g_hi & 0x00FF0000u) |
                ((sgn_pair << 13u) & 0x80008000u)));
            const float2 q3 = float2(as_type<half2>(
                (g_lo >> 24u) | ((g_hi >> 8u) & 0x00FF0000u) |
                ((sgn_pair << 12u) & 0x80008000u)));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const float2 d = d0[r] + d1[r];
            acc[r] = fma(s24, d.x + d.y, acc[r]);
          }
        }
      } else {
        // kFmtA4G64, Rows == 1
        const bfloat4 s_sb =
            *reinterpret_cast<const device bfloat4*>(cs_a4 + ulong(sb) * 256ul);
        const bfloat4 b_sb =
            *reinterpret_cast<const device bfloat4*>(cb_a4 + ulong(sb) * 256ul);
        while (g < sb_end) {
          const uint sub = (g >> 1u) & 3u;
          const uint g64_end = min(((g >> 1u) + 1u) << 1u, sb_end);
          const float s24 = float(s_sb[sub]) * 0x1p24f;
          const float m = float(b_sb[sub]);
          float2 d0 = float2(0.0f);
          float2 d1 = float2(0.0f);
          float xs = 0.0f;
          for (; g < g64_end; ++g) {
            const uint4 w4 = *reinterpret_cast<const device uint4*>(
                c0 + ulong(g) * 64ul * 4ul);
            const device uint4* xr =
                reinterpret_cast<const device uint4*>(x + ulong(g) * 32ul);
#pragma unroll
            for (ushort k = 0; k < 4; ++k) {
              const uint4 x8 = xr[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const uint v = w4[k];
              const float4 s4 = f_lo + f_hi;
              xs += (s4.x + s4.y) + (s4.z + s4.w);
              d0 = fma(
                  float2(as_type<half2>(v & 0x000F000Fu)),
                  float2(f_lo.x, f_hi.x),
                  d0);
              d1 = fma(
                  float2(as_type<half2>((v >> 4u) & 0x000F000Fu)),
                  float2(f_lo.y, f_hi.y),
                  d1);
              d0 = fma(
                  float2(as_type<half2>((v >> 8u) & 0x000F000Fu)),
                  float2(f_lo.z, f_hi.z),
                  d0);
              d1 = fma(
                  float2(as_type<half2>((v >> 12u) & 0x000F000Fu)),
                  float2(f_lo.w, f_hi.w),
                  d1);
            }
          }
          const float2 d = d0 + d1;
          acc[0] = fma(s24, d.x + d.y, fma(m, xs, acc[0]));
        }
      }
    }
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    shared.parts[sg][r][lane] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float own[Rows];
  const uint n_full = N_half * 2u;
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        total += shared.parts[s][r][lane];
      }
      own[r] = total;
      if (splits > 1u) {
        partials
            [(ulong(split) * ulong(Rows) + ulong(r)) * ulong(n_full) +
             ulong(tile * 32u + lane)] = total;
      } else {
        const float peer = simd_shuffle_xor(total, 16);
        if (lane < 16u) {
          y[ulong(r) * ulong(N_half) + ulong(col0 + lc)] =
              matrix_bf16_swiglu(bfloat(total), bfloat(peer));
        }
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device atomic_uint* counter = counters + tile;
  if (!kq_split::split_arrive_last(counter, splits, tid, &shared.arrival)) {
    return;
  }
  if (sg == 0u) {
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      float total = 0.0f;
      for (uint s = 0; s < splits; ++s) {
        total += (s == split)
            ? own[r]
            : partials
                  [(ulong(s) * ulong(Rows) + ulong(r)) * ulong(n_full) +
                   ulong(tile * 32u + lane)];
      }
      const float peer = simd_shuffle_xor(total, 16);
      if (lane < 16u) {
        y[ulong(r) * ulong(N_half) + ulong(col0 + lc)] =
            matrix_bf16_swiglu(bfloat(total), bfloat(peer));
      }
    }
  }
  kq_split::split_release(counter, tid);
}

// ============================================================================
// Fused Zero-DRAM Column Argmax (M = 1, 2) & 2-Stage Top-K (K = 16 / K <= 64)
// ============================================================================

// Column-tile Stage 1 fused argmax for `q4k@t64` / uniform `q4ku@t64` at
// M = 1 or M = 2 (`splits = 1`, zero `[M, N]` logit DRAM writes).
// Uses the exact K-accumulation order of `q4k_col_impl<Fmt, Rows, float>` for
// 0-ULP parity with `try_q4k_head_f32` at M = 1, 2, and reuses
// `q4k_qmm_matrix_nax_t64_u_argmax_p2` for Stage 2.
// Grid: (ceil(N / 32), 1, 1), Threadgroup: (32, 8, 1) = 256.
template <MatrixFormat Fmt, ushort Rows>
METAL_FUNC void q4k_col_argmax_p1_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device float* partial_vals,
    device int32_t* partial_ids,
    uint K,
    uint N,
    uint M,
    float softcap,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup ColShared<Rows>& shared) {
  static_assert(Rows == 1 || Rows == 2, "Col argmax Rows must be 1 or 2");
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU,
      "Col argmax Stage 1 supports kFmtQ4K and kFmtQ4KU only");
  (void)M;

  const uint tile = group.x;
  const uint num_tiles = (N + uint(kMatCols) - 1u) / uint(kMatCols);
  if (tile >= num_tiles) {
    return;
  }
  const uint col0 = tile * uint(kMatCols);
  const uint col = col0 + uint(lane);
  const bool valid_col = (col < N);
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(lane);
  const device uint32_t* c0 =
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul;
  const ulong sb_base =
      ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

  const device uint4* cs_sb = nullptr;
  const device float2* cb_u = nullptr;
  const device half2* cb_h2 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    cb_u = reinterpret_cast<const device float2*>(biases) + sb_base;
  } else {
    cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
    cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_base;
  }

  float acc[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    acc[r] = 0.0f;
  }

  const uint sg_begin = (uint(sg) * groups) / uint(kMatSplits);
  const uint sg_end = ((uint(sg) + 1u) * groups) / uint(kMatSplits);
  uint g = sg_begin;

  while (g < sg_end) {
    const uint sb = g >> 3u;
    const uint sb_end = min((sb + 1u) << 3u, sg_end);

    if constexpr (Fmt == kFmtQ4KU) {
      const float2 sm = cb_u[ulong(sb) * 64ul];
      const float s24 = sm.x * 0x1p24f;
      const float m = sm.y;
      float2 d0[Rows];
      float2 d1[Rows];
      float xs[Rows];
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        d0[r] = float2(0.0f);
        d1[r] = float2(0.0f);
        xs[r] = 0.0f;
      }
      for (; g < sb_end; ++g) {
        const uint4 w4 =
            *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint v = w4[k];
          const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
          const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
          const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
          const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const float4 s4 = f_lo + f_hi;
            xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
      }
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        const float2 d = d0[r] + d1[r];
        acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
      }
    } else {
      const half2 d_sb = cb_h2[ulong(sb) * 64ul];
      const float d_x24 = float(d_sb.x) * 0x1p24f;
      const float d_y_neg = -float(d_sb.y);
      const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
      for (; g < sb_end; ++g) {
        const uint sub = g & 7u;
        const uint sm = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
        const float s24 = d_x24 * float(sm & 0xFFu);
        const float m = d_y_neg * float(sm >> 8u);
        const uint4 w4 =
            *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
        float2 d0[Rows];
        float2 d1[Rows];
        float xs[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
          xs[r] = 0.0f;
        }
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint v = w4[k];
          const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
          const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
          const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
          const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const uint4 x8 = reinterpret_cast<const device uint4*>(
                x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
            const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
            const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
            const float4 s4 = f_lo + f_hi;
            xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
            d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
            d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
            d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
            d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
        }
      }
    }
  }

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    shared.parts[sg][r][lane] = acc[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < Rows) {
    const ushort r = sg;
    uint best_k = 0u;
    int32_t best_i = -1;
    if (valid_col) {
      float total = 0.0f;
#pragma unroll
      for (uint s = 0; s < uint(kMatSplits); ++s) {
        total += shared.parts[s][r][lane];
      }
      best_k = argmax_float_key(argmax_apply_softcap(total, softcap));
      best_i = int32_t(col);
    }
#pragma unroll
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const uint ok = simd_shuffle_xor(best_k, mask);
      const int32_t oi = simd_shuffle_xor(best_i, mask);
      if (oi >= 0 &&
          (best_i < 0 || ok > best_k || (ok == best_k && oi < best_i))) {
        best_k = ok;
        best_i = oi;
      }
    }
    if (lane == 0u) {
      const ulong out_slot = ulong(tile) * ulong(Rows) + ulong(r);
      partial_vals[out_slot] = argmax_key_to_float(best_k);
      partial_ids[out_slot] = best_i;
    }
  }
}

// Bit-layout-identical to `Dflash2RowsMass` (`[rows, 3]` float32 = 12 bytes).
struct TopKMass {
  float maximum;
  float sum;
  uint admitted;
};

// Bit flags packed into the high bits of `k_out_flags` (low byte holds
// `k_out` in `1..=64`), keeping the exact 11 compiled metallib entry points
// with zero new pipeline variants:
//   - `kTopK64FlagSkipMass`: skip full-vocab online-softmax mass reduction in
//     Stage 1 and Stage 2, writing deterministic zeros `{0.0f, 0.0f, 0u}` to
//     `out_masses[row]`.
//   - `kTopK64FlagAscending`: emit `(out_ids, out_vals)` in ascending
//     `(val ASC, id DESC)` order (putting max / smallest-id tie at `k_out - 1`),
//     matching `desc.take(rev_idx, -1)` bit-for-bit without extra `take` ops.
constant constexpr uint kTopK64FlagSkipMass = 1u << 31u;
constant constexpr uint kTopK64FlagAscending = 1u << 30u;

// Fast-math-safe IEEE-754 float32 -> uint32 top-K key:
//   - Empty sentinel / OOB / NaN (and -INFINITY when ExcludeNegInf == true): 0u
//   - -INFINITY (when ExcludeNegInf == false, matching dflash2_topk16): 0x00800000u
//   - -0.0f and +0.0f both map to 0x80000000u (lower token ID wins ties)
//   - +INFINITY maps to 0xFF800000u
template <bool ExcludeNegInf>
METAL_FUNC uint topk_float_key(float v) {
  const uint u = as_type<uint>(v);
  const uint mag = u & 0x7FFFFFFFu;
  if (mag > 0x7F800000u) {
    return 0u;
  }
  if constexpr (ExcludeNegInf) {
    if (u == 0xFF800000u) {
      return 0u;
    }
  }
  return (u & 0x80000000u) ? (0x80000000u - mag) : (0x80000000u + mag);
}

METAL_FUNC float topk_key_to_float(uint k) {
  if (k == 0u) {
    return as_type<float>(0xFF800000u);
  }
  return (k >= 0x80000000u)
      ? as_type<float>(k - 0x80000000u)
      : as_type<float>(0x80000000u | (0x80000000u - k));
}

// Strict total order `(key DESC, id ASC)` over `(key, id)` pairs with empty
// sentinel `(0u, 0xFFFFFFFFu)`.
METAL_FUNC bool topk_beats(uint ka, uint ia, uint kb, uint ib) {
  return (ka > kb) || (ka == kb && ia < ib);
}

// Fast-math-safe merge of two online-softmax `TopKMass` summaries.
// Arguments to `fast::exp` are strictly <= 0.0f (zero overflow risk).
METAL_FUNC TopKMass topk_mass_merge(TopKMass a, TopKMass b) {
  if (a.admitted == 0u) {
    return b;
  }
  if (b.admitted == 0u) {
    return a;
  }
  const uint ka = topk_float_key<true>(a.maximum);
  const uint kb = topk_float_key<true>(b.maximum);
  const float m = (ka >= kb) ? a.maximum : b.maximum;
  const float sa =
      (ka >= kb) ? a.sum : (a.sum * metal::fast::exp(a.maximum - m));
  const float sb =
      (kb >= ka) ? b.sum : (b.sum * metal::fast::exp(b.maximum - m));
  return TopKMass{m, sa + sb, a.admitted + b.admitted};
}

METAL_FUNC void topk_cswap_xor(
    thread uint& k,
    thread uint& id,
    ushort mask,
    bool want_larger) {
  const uint ok = simd_shuffle_xor(k, mask);
  const uint oid = simd_shuffle_xor(id, mask);
  const bool other_wins = topk_beats(ok, oid, k, id);
  if (want_larger ? other_wins : !other_wins) {
    k = ok;
    id = oid;
  }
}

// 5-step bitonic merge of a 32-element bitonic sequence into descending order.
METAL_FUNC void topk_bitonic_merge_32_desc(
    thread uint& k,
    thread uint& id,
    ushort lane) {
#pragma unroll
  for (ushort mask = 16; mask > 0; mask >>= 1) {
    topk_cswap_xor(k, id, mask, (lane & mask) == 0u);
  }
}

// 15-step 32-element bitonic sort into strictly descending `(key DESC, id ASC)`.
METAL_FUNC void topk_bitonic_sort_32_desc(
    thread uint& k,
    thread uint& id,
    ushort lane) {
#pragma unroll
  for (ushort size = 2; size <= 32; size <<= 1) {
    const bool asc = ((lane & size) != 0u);
#pragma unroll
    for (ushort mask = size >> 1; mask > 0; mask >>= 1) {
      const bool lower_half = ((lane & mask) == 0u);
      topk_cswap_xor(k, id, mask, lower_half != asc);
    }
  }
}

// Merge sorted-desc `A[lane]` and sorted-asc `B[31 - lane]` into:
//   - `(ak, aid)` = top 32 descending
//   - `(bk, bid)` = bottom 32 descending
METAL_FUNC void topk_merge_32_32_to_64_desc(
    thread uint& ak,
    thread uint& aid,
    thread uint& bk,
    thread uint& bid,
    ushort lane) {
  if (topk_beats(bk, bid, ak, aid)) {
    const uint tk = ak;
    ak = bk;
    bk = tk;
    const uint ti = aid;
    aid = bid;
    bid = ti;
  }
  topk_bitonic_merge_32_desc(ak, aid, lane);
  topk_bitonic_merge_32_desc(bk, bid, lane);
}

// Merge sorted-desc `A[lane]` and sorted-asc `B[31 - lane]` keeping top 32 desc.
METAL_FUNC void topk_merge_32_32_to_top32_desc(
    thread uint& ak,
    thread uint& aid,
    uint bk,
    uint bid,
    ushort lane) {
  if (topk_beats(bk, bid, ak, aid)) {
    ak = bk;
    aid = bid;
  }
  topk_bitonic_merge_32_desc(ak, aid, lane);
}

// Merge one 32-column tile of row `r` into TG-resident sorted descending
// `top_keys[0..63]` / compact `uint8_t top_ids[0..63]` (local offset `0..255`
// within the TG's `<= 8` tiles; `top_keys == 0u` is the empty sentinel) and
// full-vocab online-softmax `TopKMass`. Single simdgroup (`lane 0..31`) owns
// the row exclusively.
METAL_FUNC void topk64_tile_update(
    float total,
    uint col,
    uint local_col,
    uint valid_vocab,
    float softcap,
    uint suppressed_token,
    uint k_out,
    bool skip_mass,
    uint tile_idx,
    ushort lane,
    threadgroup uint* top_keys,
    threadgroup uint8_t* top_ids,
    threadgroup TopKMass& mass_slot) {
  const bool active = (col < valid_vocab) && (col != suppressed_token);
  float val = 0.0f;
  uint nk = 0u;
  uint ni = 0xFFu;
  if (active) {
    val = argmax_apply_softcap(total, softcap);
    nk = topk_float_key<true>(val);
    if (nk != 0u) {
      ni = local_col;
    }
  }

  if (!skip_mass) {
    const uint tile_adm = simd_sum((nk != 0u) ? 1u : 0u);
    if (tile_adm > 0u) {
      const uint max_k = simd_max(nk);
      const float tile_max = topk_key_to_float(max_k);
      const float w = (nk == 0u) ? 0.0f
          : ((nk == max_k) ? 1.0f : metal::fast::exp(val - tile_max));
      const float tile_sum = simd_sum(w);
      if (lane == 0u) {
        const TopKMass tm{tile_max, tile_sum, tile_adm};
        mass_slot = (tile_idx == 0u) ? tm : topk_mass_merge(mass_slot, tm);
      }
    } else if (tile_idx == 0u && lane == 0u) {
      mass_slot = TopKMass{-FLT_MAX, 0.0f, 0u};
    }
  }

  if (tile_idx == 0u) {
    topk_bitonic_sort_32_desc(nk, ni, lane);
    top_keys[lane] = nk;
    top_ids[lane] = uint8_t(ni);
    if (k_out > 32u) {
      top_keys[32u + lane] = 0u;
      top_ids[32u + lane] = uint8_t(0xFFu);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else if (k_out <= 32u) {
    const uint tk = top_keys[k_out - 1u];
    const uint ti = uint(top_ids[k_out - 1u]);
    if (!simd_any(topk_beats(nk, ni, tk, ti))) {
      return;
    }
    topk_bitonic_sort_32_desc(nk, ni, lane);
    const uint pk = top_keys[31u - lane];
    const uint pi = uint(top_ids[31u - lane]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    topk_merge_32_32_to_top32_desc(nk, ni, pk, pi, lane);
    top_keys[lane] = nk;
    top_ids[lane] = uint8_t(ni);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else if (tile_idx == 1u) {
    topk_bitonic_sort_32_desc(nk, ni, lane);
    uint hk = top_keys[lane];
    uint hi = uint(top_ids[lane]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint bk = simd_shuffle(nk, ushort(31u - lane));
    uint bi = simd_shuffle(ni, ushort(31u - lane));
    topk_merge_32_32_to_64_desc(hk, hi, bk, bi, lane);
    top_keys[lane] = hk;
    top_ids[lane] = uint8_t(hi);
    top_keys[32u + lane] = bk;
    top_ids[32u + lane] = uint8_t(bi);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    const uint tk = top_keys[k_out - 1u];
    const uint ti = uint(top_ids[k_out - 1u]);
    if (!simd_any(topk_beats(nk, ni, tk, ti))) {
      return;
    }
    topk_bitonic_sort_32_desc(nk, ni, lane);
    // Merge new[0..31] with lo[31..0] -> top 32 in `nk, ni` (`mid[0..31]`).
    const uint lk = top_keys[63u - lane];
    const uint li = uint(top_ids[63u - lane]);
    const uint hi31_k = top_keys[31];
    const uint hi31_i = uint(top_ids[31]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    topk_merge_32_32_to_top32_desc(nk, ni, lk, li, lane);
    const uint mid0_k = simd_broadcast(nk, 0);
    const uint mid0_i = simd_broadcast(ni, 0);
    if (!topk_beats(mid0_k, mid0_i, hi31_k, hi31_i)) {
      top_keys[32u + lane] = nk;
      top_ids[32u + lane] = uint8_t(ni);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      return;
    }
    uint hk = top_keys[lane];
    uint hi = uint(top_ids[lane]);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint mk = simd_shuffle(nk, ushort(31u - lane));
    uint mi = simd_shuffle(ni, ushort(31u - lane));
    topk_merge_32_32_to_64_desc(hk, hi, mk, mi, lane);
    top_keys[lane] = hk;
    top_ids[lane] = uint8_t(hi);
    top_keys[32u + lane] = mk;
    top_ids[32u + lane] = uint8_t(mi);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
}

METAL_FUNC void topk64_merge_sorted32_into_regs(
    thread uint& hk,
    thread uint& hi,
    thread uint& lk,
    thread uint& li,
    uint ck,
    uint ci,
    uint k_out,
    ushort lane) {
  if (k_out <= 32u) {
    const uint rck = simd_shuffle(ck, ushort(31u - lane));
    const uint rci = simd_shuffle(ci, ushort(31u - lane));
    topk_merge_32_32_to_top32_desc(hk, hi, rck, rci, lane);
    return;
  }
  const uint rlk = simd_shuffle(lk, ushort(31u - lane));
  const uint rli = simd_shuffle(li, ushort(31u - lane));
  topk_merge_32_32_to_top32_desc(ck, ci, rlk, rli, lane);
  const uint mid0_k = simd_broadcast(ck, 0);
  const uint mid0_i = simd_broadcast(ci, 0);
  const uint hi31_k = simd_broadcast(hk, 31);
  const uint hi31_i = simd_broadcast(hi, 31);
  if (!topk_beats(mid0_k, mid0_i, hi31_k, hi31_i)) {
    lk = ck;
    li = ci;
    return;
  }
  uint mk = simd_shuffle(ck, ushort(31u - lane));
  uint mi = simd_shuffle(ci, ushort(31u - lane));
  topk_merge_32_32_to_64_desc(hk, hi, mk, mi, lane);
  lk = mk;
  li = mi;
}

template <ushort Height>
struct MatrixTopK64Shared {
  // Compact `uint8_t` local column IDs (for `TilesPerTG == 8`):
  //   - Height=8:  kFragRows=8  -> 10.8 KiB (< 16 KiB -> 2-3 TGs/core, 1 barrier/tile)
  //   - Height=16: kFragRows=8  -> 13.5 KiB (< 16 KiB -> 2 TGs/core, 2 barriers/tile)
  //   - Height=32: kFragRows=16 -> 27.0 KiB (< 32 KiB, 2 barriers/tile)
  static constexpr constant ushort kFragRows = (Height == 32) ? 16 : 8;
  float parts[kMatSplits][kFragRows][kMatCols];
  uint top_keys[Height][64];
  uint8_t top_ids[Height][64];
  TopKMass mass[Height];
};

template <ushort Rows>
struct ColTopK64Shared {
  union {
    float parts[2][kMatSplits][Rows][kMatCols];
    struct {
      uint keys[kMatSplits][64];
      uint ids[kMatSplits][64];
      TopKMass sg_mass[kMatSplits];
    } merge;
  };
};

// Stage 1 fused `q4k@t64` / uniform `q4ku@t64` MatmulLaneQuads GEMM +
// multi-tile warp bitonic top-K (`1 <= k_out <= 64`) with fused softcap +
// suppressed token + full-vocab online-softmax `TopKMass` (`TilesPerTG = 8`
// = 256 cols/TG so local column offsets fit in `uint8_t`).
// Grid: (num_groups, 1, ceil(M / Height)), Threadgroup: (32, 8, 1) = 256.
// Output layout is row-major `[M, num_groups, k_out]` for coalesced Stage-1
// writes AND coalesced Stage-2 reads.
template <MatrixFormat Fmt, ushort Height, ushort TilesPerTG = 8>
METAL_FUNC void q4k_matrix_nax_topk64_p1_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device float* partial_vals,
    device uint32_t* partial_ids,
    device TopKMass* partial_masses,
    uint K,
    uint valid_vocab,
    uint M,
    uint k_out_flags,
    float softcap,
    uint suppressed_token,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup MatrixTopK64Shared<Height>& shared) {
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU,
      "TopK64 Stage 1 supports kFmtQ4K and kFmtQ4KU only");
  static_assert(
      Height == 8 || Height == 16 || Height == 32,
      "TopK64 Stage 1 Height must be 8, 16, or 32");
  static_assert(
      TilesPerTG <= 8,
      "TopK64 Stage 1 uint8_t local IDs require TilesPerTG <= 8");

  const uint k_out = k_out_flags & 0xFFu;
  const bool skip_mass = (k_out_flags & kTopK64FlagSkipMass) != 0u;
  const uint num_tiles = (valid_vocab + uint(kMatCols) - 1u) / uint(kMatCols);
  const uint num_groups =
      (num_tiles + uint(TilesPerTG) - 1u) / uint(TilesPerTG);
  const uint tile_base = group.x * uint(TilesPerTG);
  const uint row0 = group.z * uint(Height);
  if (tile_base >= num_tiles || row0 >= M) {
    return;
  }
  const uint tile_end = min(tile_base + uint(TilesPerTG), num_tiles);
  const uint tile_count = tile_end - tile_base;
  const uint group_col0 = tile_base * uint(kMatCols);
  const uint live = min(M - row0, uint(Height));
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;

  constexpr ushort kOpHeight = (Height < 16) ? 16 : Height;
  constexpr ushort kARowsPerLane = kOpHeight / 8;

  constexpr auto desc = matmul2d_descriptor(
      kOpHeight,
      kMatCols,
      kMatStep,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const device bfloat* x_rows = x + ulong(row0) * ulong(K);
  const ushort2 coord = MatmulLaneQuads::at(lane);
  const ushort chunk = coord.x >> 2u;

  const uint last = live - 1u;
  const device bfloat* xr0 = x_rows +
      ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(coord.x);
  const device bfloat* xr1 = (Height > 8)
      ? (x_rows + ulong(min(uint(coord.y) + 8u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr2 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;
  const device bfloat* xr3 = (kARowsPerLane > 2)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) +
         ulong(coord.x))
      : xr0;

  for (uint t = 0u; t < tile_count; ++t) {
    const uint col0 = (tile_base + t) * uint(kMatCols);
    const uint plane_tile = col0 >> 6u;
    const uint plane_row = (col0 & 63u) + uint(coord.y);

    const device ushort* c0_h = reinterpret_cast<const device ushort*>(
        w +
        (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul) +
        ulong(chunk);
    const ulong sb_row_base =
        ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);
    const device ushort* cs_q4k = nullptr;
    const device half2* cb_h = nullptr;
    const device float2* cb_u = nullptr;
    if constexpr (Fmt == kFmtQ4KU) {
      (void)scales;
      cb_u = reinterpret_cast<const device float2*>(biases) + sb_row_base;
    } else {
      cs_q4k = reinterpret_cast<const device ushort*>(scales) +
          sb_row_base * 8ul + ulong(sg);
      cb_h = reinterpret_cast<const device half2*>(biases) + sb_row_base;
    }

    auto ct_a =
        op.template get_left_input_cooperative_tensor<bfloat, half, float>();
    auto first =
        op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto second =
        op.template get_right_input_cooperative_tensor<bfloat, half, float>();
    auto sums = op.template get_destination_cooperative_tensor<
        decltype(ct_a),
        decltype(first),
        float>();
#pragma unroll
    for (ushort e = 0; e < sums.get_capacity(); ++e) {
      sums[e] = 0.0f;
    }

    for (uint g = uint(sg); g < groups; g += uint(kMatSplits)) {
      const device ushort* g0_h = c0_h + ulong(g) * 64ul * 8ul;
      const uint sb = g >> 3u;
      const device ushort* gs =
          (Fmt == kFmtQ4K) ? (cs_q4k + ulong(sb) * 64ul * 8ul) : nullptr;
      const device half2* gb_h =
          (Fmt == kFmtQ4K) ? (cb_h + ulong(sb) * 64ul) : nullptr;
      const device float2* gb_u =
          (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;

#pragma unroll
      for (ushort j = 0; j < 4; ++j) {
        const device ushort* rh4 = g0_h + ulong(j) * 64ul;
        const uint u = uint(rh4[0]) | (uint(rh4[4]) << 16u);

        float s;
        float m;
        if constexpr (Fmt == kFmtQ4KU) {
          const float2 sm = gb_u[8u * uint(j)];
          s = sm.x * 0x1p24f;
          m = sm.y;
        } else {
          const ushort sm = gs[ulong(j) * 64ul];
          const half2 d = gb_h[8u * uint(j)];
          s = (float(d.x) * float(sm & 0xFFu)) * 0x1p24f;
          m = -(float(d.y) * float(sm >> 8u));
        }

        const half2 h0 = half2(
            fma(float2(as_type<half2>(u & 0x000F000Fu)), float2(s), float2(m)));
        const half2 h1 = half2(fma(
            float2(as_type<half2>((u >> 4u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h2 = half2(fma(
            float2(as_type<half2>((u >> 8u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        const half2 h3 = half2(fma(
            float2(as_type<half2>((u >> 12u) & 0x000F000Fu)),
            float2(s),
            float2(m)));
        first[4u * j + 0u] = h0.x;
        first[4u * j + 1u] = h1.x;
        first[4u * j + 2u] = h2.x;
        first[4u * j + 3u] = h3.x;
        second[4u * j + 0u] = h0.y;
        second[4u * j + 1u] = h1.y;
        second[4u * j + 2u] = h2.y;
        second[4u * j + 3u] = h3.y;
      }

      const ulong off0 = ulong(g * 32u);
      {
        const bfloat4 a0 = *reinterpret_cast<const device bfloat4*>(xr0 + off0);
        ct_a[0] = a0.x;
        ct_a[1] = a0.y;
        ct_a[2] = a0.z;
        ct_a[3] = a0.w;
        if constexpr (Height == 8) {
          ct_a[4] = bfloat(0.0f);
          ct_a[5] = bfloat(0.0f);
          ct_a[6] = bfloat(0.0f);
          ct_a[7] = bfloat(0.0f);
        } else {
          const bfloat4 a1 =
              *reinterpret_cast<const device bfloat4*>(xr1 + off0);
          ct_a[4] = a1.x;
          ct_a[5] = a1.y;
          ct_a[6] = a1.z;
          ct_a[7] = a1.w;
        }
        if constexpr (kARowsPerLane > 2) {
          const bfloat4 a2 =
              *reinterpret_cast<const device bfloat4*>(xr2 + off0);
          const bfloat4 a3 =
              *reinterpret_cast<const device bfloat4*>(xr3 + off0);
          ct_a[8] = a2.x;
          ct_a[9] = a2.y;
          ct_a[10] = a2.z;
          ct_a[11] = a2.w;
          ct_a[12] = a3.x;
          ct_a[13] = a3.y;
          ct_a[14] = a3.z;
          ct_a[15] = a3.w;
        }
        op.run(ct_a, first, sums);
      }
      {
        const ulong off1 = off0 + ulong(kMatStep);
        const bfloat4 b0 = *reinterpret_cast<const device bfloat4*>(xr0 + off1);
        ct_a[0] = b0.x;
        ct_a[1] = b0.y;
        ct_a[2] = b0.z;
        ct_a[3] = b0.w;
        if constexpr (Height == 8) {
          ct_a[4] = bfloat(0.0f);
          ct_a[5] = bfloat(0.0f);
          ct_a[6] = bfloat(0.0f);
          ct_a[7] = bfloat(0.0f);
        } else {
          const bfloat4 b1 =
              *reinterpret_cast<const device bfloat4*>(xr1 + off1);
          ct_a[4] = b1.x;
          ct_a[5] = b1.y;
          ct_a[6] = b1.z;
          ct_a[7] = b1.w;
        }
        if constexpr (kARowsPerLane > 2) {
          const bfloat4 b2 =
              *reinterpret_cast<const device bfloat4*>(xr2 + off1);
          const bfloat4 b3 =
              *reinterpret_cast<const device bfloat4*>(xr3 + off1);
          ct_a[8] = b2.x;
          ct_a[9] = b2.y;
          ct_a[10] = b2.z;
          ct_a[11] = b2.w;
          ct_a[12] = b3.x;
          ct_a[13] = b3.y;
          ct_a[14] = b3.z;
          ct_a[15] = b3.w;
        }
        op.run(ct_a, second, sums);
      }
    }

    // Phase 1: Reduce `sums` across all 8 SGs into per-SG register totals
    // `my_totals[0..kSubBatches-1]` so `sums` (up to 32 float registers) is
    // 100% dead BEFORE Phase 2 runs `topk64_tile_update`.
    constexpr ushort kSubBatches = Height / 8;
    constexpr ushort kFragRows = MatrixTopK64Shared<Height>::kFragRows;
    float my_totals[kSubBatches];
#pragma unroll
    for (ushort b = 0; b < kSubBatches; ++b) {
      my_totals[b] = 0.0f;
    }

    if constexpr (kFragRows == 8) {
#pragma unroll
      for (ushort b = 0; b < kSubBatches; ++b) {
        const uint first_row = uint(b) * 8u;
        if (first_row >= live) {
          break;
        }
        const uint b_rows = min(live - first_row, 8u);
        const uint want_y = uint(b & 1u) * 8u;
        if (t > 0u || b > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (uint(coord.y) < b_rows) {
#pragma unroll
          for (ushort e = 0; e < 16; ++e) {
            const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
            if (offset.y == want_y) {
              shared.parts[sg][uint(coord.y)][uint(coord.x) + offset.x] =
                  float(sums[e]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (uint(sg) < b_rows) {
          float total = 0.0f;
#pragma unroll
          for (uint s = 0; s < uint(kMatSplits); ++s) {
            total += shared.parts[s][sg][lane];
          }
          my_totals[b] = total;
        }
      }
    } else {
      constexpr ushort kBatch = Height / 16;
#pragma unroll
      for (ushort f = 0; f < kBatch; ++f) {
        const uint first_row = uint(f) * 16u;
        if (first_row >= live) {
          break;
        }
        const uint f_rows = min(live - first_row, 16u);
        if (t > 0u || f > 0u) {
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
#pragma unroll
        for (ushort e = 0; e < 16; ++e) {
          const uint2 offset = MatmulLaneQuads::offset(e, kMatRuns);
          const uint rr = uint(coord.y) + offset.y;
          if (rr < f_rows) {
            shared.parts[sg][rr][uint(coord.x) + offset.x] =
                float(sums[f * 16 + e]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (ushort o = 0; o < 2; ++o) {
          const uint rr = uint(sg) + uint(o) * uint(kMatSplits);
          if (rr < f_rows) {
            float total = 0.0f;
#pragma unroll
            for (uint s = 0; s < uint(kMatSplits); ++s) {
              total += shared.parts[s][rr][lane];
            }
            my_totals[f * 2 + o] = total;
          }
        }
      }
    }

    // Phase 2: `sums` is dead; run ONE non-unrolled loop over this SG's rows
    // with ZERO barriers between rows so all 8 SGs run asynchronously.
    const uint col = col0 + uint(lane);
    const uint local_col = t * uint(kMatCols) + uint(lane);
    for (ushort b = 0; b < kSubBatches; ++b) {
      const uint r_local = uint(b) * 8u + uint(sg);
      if (r_local < live) {
        topk64_tile_update(
            my_totals[b],
            col,
            local_col,
            valid_vocab,
            softcap,
            suppressed_token,
            k_out,
            skip_mass,
            t,
            lane,
            shared.top_keys[r_local],
            shared.top_ids[r_local],
            shared.mass[r_local]);
      }
    }
  }

  // Each SG exclusively owns `r_local % 8 == sg`; emit coalesced row-major
  // `[M, num_groups, k_out]` partials directly with no extra barrier.
  for (uint r_local = uint(sg); r_local < live; r_local += uint(kMatSplits)) {
    const uint gr = row0 + r_local;
    const ulong base_slot =
        (ulong(gr) * ulong(num_groups) + ulong(group.x)) * ulong(k_out);
    for (uint idx = uint(lane); idx < k_out; idx += 32u) {
      const uint kv = shared.top_keys[r_local][idx];
      partial_vals[base_slot + ulong(idx)] = topk_key_to_float(kv);
      partial_ids[base_slot + ulong(idx)] = (kv == 0u)
          ? 0xFFFFFFFFu
          : (group_col0 + uint(shared.top_ids[r_local][idx]));
    }
    if (!skip_mass && lane == 0u) {
      partial_masses[ulong(gr) * ulong(num_groups) + ulong(group.x)] =
          shared.mass[r_local];
    }
  }
}

// Column-tile Stage 1 fused top-K (`1 <= k_out <= 64`) + softcap + suppressed
// token + full-vocab `TopKMass` for `q4k@t64` / uniform `q4ku@t64` at
// M = 1 or M = 2 (0-ULP parity with `q4k_col_impl<Fmt, Rows, float>`).
// Double-buffered `parts[2]` keeps the K-loop 100% free of bitonic sort /
// softcap / exp, then all 8 SGs sort and merge their tiles in parallel.
// Grid: (num_groups, 1, 1), Threadgroup: (32, 8, 1) = 256.
template <MatrixFormat Fmt, ushort Rows, ushort TilesPerTG = 8>
METAL_FUNC void q4k_col_topk64_p1_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device bfloat* x,
    device float* partial_vals,
    device uint32_t* partial_ids,
    device TopKMass* partial_masses,
    uint K,
    uint valid_vocab,
    uint M,
    uint k_out_flags,
    float softcap,
    uint suppressed_token,
    uint3 group,
    ushort sg,
    ushort lane,
    threadgroup ColTopK64Shared<Rows>& shared) {
  static_assert(Rows == 1 || Rows == 2, "Col TopK Rows must be 1 or 2");
  static_assert(
      Fmt == kFmtQ4K || Fmt == kFmtQ4KU,
      "Col TopK Stage 1 supports kFmtQ4K and kFmtQ4KU only");
  static_assert(
      TilesPerTG <= kMatSplits,
      "Col TopK parallel merge requires TilesPerTG <= 8");
  (void)M;

  const uint k_out = k_out_flags & 0xFFu;
  const bool skip_mass = (k_out_flags & kTopK64FlagSkipMass) != 0u;
  const uint num_tiles = (valid_vocab + uint(kMatCols) - 1u) / uint(kMatCols);
  const uint num_groups =
      (num_tiles + uint(TilesPerTG) - 1u) / uint(TilesPerTG);
  const uint tile_base = group.x * uint(TilesPerTG);
  if (tile_base >= num_tiles) {
    return;
  }
  const uint tile_end = min(tile_base + uint(TilesPerTG), num_tiles);
  const uint tile_count = tile_end - tile_base;
  const uint groups = K >> 5u;
  const uint num_sb = K >> 8u;
  const uint sg_begin = (uint(sg) * groups) / uint(kMatSplits);
  const uint sg_end = ((uint(sg) + 1u) * groups) / uint(kMatSplits);

  float my_total[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    my_total[r] = 0.0f;
  }

  for (uint t = 0u; t < tile_count; ++t) {
    const uint col0 = (tile_base + t) * uint(kMatCols);
    const uint plane_tile = col0 >> 6u;
    const uint plane_row = (col0 & 63u) + uint(lane);
    const device uint32_t* c0 =
        w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul;
    const ulong sb_base =
        ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

    const device uint4* cs_sb = nullptr;
    const device float2* cb_u = nullptr;
    const device half2* cb_h2 = nullptr;
    if constexpr (Fmt == kFmtQ4KU) {
      (void)scales;
      cb_u = reinterpret_cast<const device float2*>(biases) + sb_base;
    } else {
      cs_sb = reinterpret_cast<const device uint4*>(scales) + sb_base;
      cb_h2 = reinterpret_cast<const device half2*>(biases) + sb_base;
    }

    float acc[Rows];
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      acc[r] = 0.0f;
    }

    uint g = sg_begin;
    while (g < sg_end) {
      const uint sb = g >> 3u;
      const uint sb_end = min((sb + 1u) << 3u, sg_end);

      if constexpr (Fmt == kFmtQ4KU) {
        const float2 sm = cb_u[ulong(sb) * 64ul];
        const float s24 = sm.x * 0x1p24f;
        const float m = sm.y;
        float2 d0[Rows];
        float2 d1[Rows];
        float xs[Rows];
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          d0[r] = float2(0.0f);
          d1[r] = float2(0.0f);
          xs[r] = 0.0f;
        }
        for (; g < sb_end; ++g) {
          const uint4 w4 = *reinterpret_cast<const device uint4*>(
              c0 + ulong(g) * 64ul * 4ul);
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint v = w4[k];
            const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
            const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
            const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
            const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const float4 s4 = f_lo + f_hi;
              xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
        }
#pragma unroll
        for (ushort r = 0; r < Rows; ++r) {
          const float2 d = d0[r] + d1[r];
          acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
        }
      } else {
        const half2 d_sb = cb_h2[ulong(sb) * 64ul];
        const float d_x24 = float(d_sb.x) * 0x1p24f;
        const float d_y_neg = -float(d_sb.y);
        const uint4 sc4 = cs_sb[ulong(sb) * 64ul];
        for (; g < sb_end; ++g) {
          const uint sub = g & 7u;
          const uint sm = (sc4[sub >> 1u] >> (16u * (sub & 1u))) & 0xFFFFu;
          const float s24 = d_x24 * float(sm & 0xFFu);
          const float m = d_y_neg * float(sm >> 8u);
          const uint4 w4 = *reinterpret_cast<const device uint4*>(
              c0 + ulong(g) * 64ul * 4ul);
          float2 d0[Rows];
          float2 d1[Rows];
          float xs[Rows];
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            d0[r] = float2(0.0f);
            d1[r] = float2(0.0f);
            xs[r] = 0.0f;
          }
#pragma unroll
          for (ushort k = 0; k < 4; ++k) {
            const uint v = w4[k];
            const float2 q0 = float2(as_type<half2>(v & 0x000F000Fu));
            const float2 q1 = float2(as_type<half2>((v >> 4u) & 0x000F000Fu));
            const float2 q2 = float2(as_type<half2>((v >> 8u) & 0x000F000Fu));
            const float2 q3 = float2(as_type<half2>((v >> 12u) & 0x000F000Fu));
#pragma unroll
            for (ushort r = 0; r < Rows; ++r) {
              const uint4 x8 = reinterpret_cast<const device uint4*>(
                  x + ulong(r) * ulong(K) + ulong(g) * 32ul)[k];
              const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
              const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
              const float4 s4 = f_lo + f_hi;
              xs[r] += (s4.x + s4.y) + (s4.z + s4.w);
              d0[r] = fma(q0, float2(f_lo.x, f_hi.x), d0[r]);
              d1[r] = fma(q1, float2(f_lo.y, f_hi.y), d1[r]);
              d0[r] = fma(q2, float2(f_lo.z, f_hi.z), d0[r]);
              d1[r] = fma(q3, float2(f_lo.w, f_hi.w), d1[r]);
            }
          }
#pragma unroll
          for (ushort r = 0; r < Rows; ++r) {
            const float2 d = d0[r] + d1[r];
            acc[r] = fma(s24, d.x + d.y, fma(m, xs[r], acc[r]));
          }
        }
      }
    }

    const uint buf = t & 1u;
#pragma unroll
    for (ushort r = 0; r < Rows; ++r) {
      shared.parts[buf][sg][r][lane] = acc[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (uint(sg) == t) {
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        float total = 0.0f;
#pragma unroll
        for (uint s = 0; s < uint(kMatSplits); ++s) {
          total += shared.parts[buf][s][r][lane];
        }
        my_total[r] = total;
      }
    }
  }

  // Ensure the final tile owner finished reading `shared.parts` before reusing
  // the union as `shared.merge`.
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const bool sg_live = (uint(sg) < tile_count);
  const uint my_col = (tile_base + uint(sg)) * uint(kMatCols) + uint(lane);
  const bool col_active =
      sg_live && (my_col < valid_vocab) && (my_col != suppressed_token);

#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    if (r > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float val = 0.0f;
    uint nk = 0u;
    uint ni = 0xFFFFFFFFu;
    if (col_active) {
      val = argmax_apply_softcap(my_total[r], softcap);
      nk = topk_float_key<true>(val);
      if (nk != 0u) {
        ni = my_col;
      }
    }

    if (!skip_mass) {
      const uint tile_adm = sg_live ? simd_sum((nk != 0u) ? 1u : 0u) : 0u;
      if (tile_adm > 0u) {
        const uint max_k = simd_max(nk);
        const float tile_max = topk_key_to_float(max_k);
        const float w_e = (nk == 0u) ? 0.0f
            : ((nk == max_k) ? 1.0f : metal::fast::exp(val - tile_max));
        const float tile_sum = simd_sum(w_e);
        if (lane == 0u) {
          shared.merge.sg_mass[sg] = TopKMass{tile_max, tile_sum, tile_adm};
        }
      } else if (lane == 0u) {
        shared.merge.sg_mass[sg] = TopKMass{-FLT_MAX, 0.0f, 0u};
      }
    }

    if (sg_live) {
      topk_bitonic_sort_32_desc(nk, ni, lane);
    }

    shared.merge.keys[sg][lane] = nk;
    shared.merge.ids[sg][lane] = ni;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!skip_mass && sg == 0u && lane == 0u) {
      TopKMass total_m = shared.merge.sg_mass[0];
      for (uint s = 1u; s < tile_count; ++s) {
        total_m = topk_mass_merge(total_m, shared.merge.sg_mass[s]);
      }
      partial_masses[ulong(r) * ulong(num_groups) + ulong(group.x)] = total_m;
    }

    uint hk = nk;
    uint hi = ni;
    uint lk = 0u;
    uint li = 0xFFFFFFFFu;
    if (sg < 4u) {
      const uint pk = shared.merge.keys[sg + 4u][31u - lane];
      const uint pi = shared.merge.ids[sg + 4u][31u - lane];
      if (k_out <= 32u) {
        topk_merge_32_32_to_top32_desc(hk, hi, pk, pi, lane);
      } else {
        lk = pk;
        li = pi;
        topk_merge_32_32_to_64_desc(hk, hi, lk, li, lane);
      }
      shared.merge.keys[sg][lane] = hk;
      shared.merge.ids[sg][lane] = hi;
      if (k_out > 32u) {
        shared.merge.keys[sg][32u + lane] = lk;
        shared.merge.ids[sg][32u + lane] = li;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (ushort stride = 2; stride > 0; stride >>= 1) {
      if (sg < stride) {
        const uint pk0 = shared.merge.keys[sg + stride][lane];
        const uint pi0 = shared.merge.ids[sg + stride][lane];
        topk64_merge_sorted32_into_regs(hk, hi, lk, li, pk0, pi0, k_out, lane);
        if (k_out > 32u) {
          const uint pk1 = shared.merge.keys[sg + stride][32u + lane];
          const uint pi1 = shared.merge.ids[sg + stride][32u + lane];
          topk64_merge_sorted32_into_regs(
              hk, hi, lk, li, pk1, pi1, k_out, lane);
        }
        shared.merge.keys[sg][lane] = hk;
        shared.merge.ids[sg][lane] = hi;
        if (k_out > 32u) {
          shared.merge.keys[sg][32u + lane] = lk;
          shared.merge.ids[sg][32u + lane] = li;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sg == 0u) {
      const ulong base_slot =
          (ulong(r) * ulong(num_groups) + ulong(group.x)) * ulong(k_out);
      if (uint(lane) < k_out) {
        partial_vals[base_slot + ulong(lane)] = topk_key_to_float(hk);
        partial_ids[base_slot + ulong(lane)] = hi;
      }
      if (32u + uint(lane) < k_out) {
        partial_vals[base_slot + ulong(32u + uint(lane))] =
            topk_key_to_float(lk);
        partial_ids[base_slot + ulong(32u + uint(lane))] = li;
      }
    }
  }
}

struct TopK64P2Shared {
  uint keys[kMatSplits][64];
  uint ids[kMatSplits][64];
  TopKMass sg_mass[kMatSplits];
};

// Stage 2 top-K (`1 <= k_out <= 64`) + optional full-vocab `TopKMass` merge
// over Stage 1's `[M, num_groups, k_out]` partials and `[M, num_groups]`
// masses. Emits `(out_ids [M, k_out] i32, out_vals [M, k_out] f32)` in
// **DESCENDING** `(val DESC, id ASC)` order by default, or **ASCENDING**
// `(val ASC, id DESC)` (putting max / smallest-id tie at `k_out - 1`) when
// `kTopK64FlagAscending` is set, and `out_masses [M]` `TopKMass` (or
// deterministic `{0.0f, 0.0f, 0u}` when `kTopK64FlagSkipMass` is set).
// Grid: (M, 1, 1), Threadgroup: (32, 8, 1) = 256.
METAL_FUNC void q4k_matrix_nax_topk64_p2_impl(
    const device float* partial_vals,
    const device uint32_t* partial_ids,
    const device TopKMass* partial_masses,
    device int32_t* out_ids,
    device float* out_vals,
    device TopKMass* out_masses,
    uint num_groups,
    uint M,
    uint k_out_flags,
    uint row,
    ushort sg,
    ushort lane,
    threadgroup TopK64P2Shared& shared) {
  if (row >= M) {
    return;
  }
  const uint k_out = k_out_flags & 0xFFu;
  const bool skip_mass = (k_out_flags & kTopK64FlagSkipMass) != 0u;
  const bool ascending = (k_out_flags & kTopK64FlagAscending) != 0u;
  const uint tid = uint(sg) * 32u + uint(lane);

  // 1. Deterministic full-vocab `TopKMass` reduction over all `num_groups`.
  if (!skip_mass) {
    const ulong mass_base = ulong(row) * ulong(num_groups);
    TopKMass lm{-FLT_MAX, 0.0f, 0u};
    for (uint g = tid; g < num_groups; g += uint(kMatThreads)) {
      lm = topk_mass_merge(lm, partial_masses[mass_base + ulong(g)]);
    }
    const uint sg_adm = simd_sum(lm.admitted);
    if (sg_adm > 0u) {
      const uint lk_m =
          (lm.admitted > 0u) ? topk_float_key<true>(lm.maximum) : 0u;
      const uint sg_mk = simd_max(lk_m);
      const float sg_max = topk_key_to_float(sg_mk);
      const float scaled = (lm.admitted == 0u) ? 0.0f
          : ((lk_m == sg_mk)
                 ? lm.sum
                 : (lm.sum * metal::precise::exp(lm.maximum - sg_max)));
      const float sg_sum = simd_sum(scaled);
      if (lane == 0u) {
        shared.sg_mass[sg] = TopKMass{sg_max, sg_sum, sg_adm};
      }
    } else if (lane == 0u) {
      shared.sg_mass[sg] = TopKMass{-FLT_MAX, 0.0f, 0u};
    }
  }

  // 2. Register-resident bitonic merge of per-group sorted top-K partials.
  uint hk = 0u;
  uint hi = 0xFFFFFFFFu;
  uint lk = 0u;
  uint li = 0xFFFFFFFFu;
  const ulong row_base = ulong(row) * ulong(num_groups) * ulong(k_out);

  for (uint g = uint(sg); g < num_groups; g += uint(kMatSplits)) {
    const ulong off = row_base + ulong(g) * ulong(k_out);
    const uint g0_i = partial_ids[off];
    if (g0_i == 0xFFFFFFFFu) {
      continue;
    }
    const uint g0_k = topk_float_key<true>(partial_vals[off]);
    const uint tk = (k_out <= 32u) ? simd_shuffle(hk, ushort(k_out - 1u))
                                   : simd_shuffle(lk, ushort(k_out - 33u));
    const uint ti = (k_out <= 32u) ? simd_shuffle(hi, ushort(k_out - 1u))
                                   : simd_shuffle(li, ushort(k_out - 33u));
    if (!topk_beats(g0_k, g0_i, tk, ti)) {
      continue;
    }

    uint ck = 0u;
    uint ci = 0xFFFFFFFFu;
    if (uint(lane) < k_out) {
      ci = partial_ids[off + ulong(lane)];
      if (ci != 0xFFFFFFFFu) {
        ck = topk_float_key<true>(partial_vals[off + ulong(lane)]);
      }
    }
    topk64_merge_sorted32_into_regs(hk, hi, lk, li, ck, ci, k_out, lane);

    if (k_out > 32u) {
      const uint g32_i = partial_ids[off + 32ul];
      if (g32_i != 0xFFFFFFFFu) {
        const uint g32_k = topk_float_key<true>(partial_vals[off + 32ul]);
        const uint tk2 = simd_shuffle(lk, ushort(k_out - 33u));
        const uint ti2 = simd_shuffle(li, ushort(k_out - 33u));
        if (topk_beats(g32_k, g32_i, tk2, ti2)) {
          uint c2k = 0u;
          uint c2i = 0xFFFFFFFFu;
          const uint idx2 = 32u + uint(lane);
          if (idx2 < k_out) {
            c2i = partial_ids[off + ulong(idx2)];
            if (c2i != 0xFFFFFFFFu) {
              c2k = topk_float_key<true>(partial_vals[off + ulong(idx2)]);
            }
          }
          topk64_merge_sorted32_into_regs(
              hk, hi, lk, li, c2k, c2i, k_out, lane);
        }
      }
    }
  }

  shared.keys[sg][lane] = hk;
  shared.ids[sg][lane] = hi;
  if (k_out > 32u) {
    shared.keys[sg][32u + lane] = lk;
    shared.ids[sg][32u + lane] = li;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Finalize `out_masses[row]` on SG 0 lane 0 in fixed SG order `0..7` (or
  // write deterministic zeros when `skip_mass` is set so `outputs[2]` is
  // always initialized).
  if (sg == 0u && lane == 0u) {
    if (skip_mass) {
      out_masses[row] = TopKMass{0.0f, 0.0f, 0u};
    } else {
      TopKMass total = shared.sg_mass[0];
#pragma unroll
      for (ushort s = 1; s < kMatSplits; ++s) {
        total = topk_mass_merge(total, shared.sg_mass[s]);
      }
      out_masses[row] = total;
    }
  }

#pragma unroll
  for (ushort stride = 4; stride > 0; stride >>= 1) {
    if (sg < stride) {
      const uint pk0 = shared.keys[sg + stride][lane];
      const uint pi0 = shared.ids[sg + stride][lane];
      topk64_merge_sorted32_into_regs(hk, hi, lk, li, pk0, pi0, k_out, lane);
      if (k_out > 32u) {
        const uint pk1 = shared.keys[sg + stride][32u + lane];
        const uint pi1 = shared.ids[sg + stride][32u + lane];
        topk64_merge_sorted32_into_regs(hk, hi, lk, li, pk1, pi1, k_out, lane);
      }
      shared.keys[sg][lane] = hk;
      shared.ids[sg][lane] = hi;
      if (k_out > 32u) {
        shared.keys[sg][32u + lane] = lk;
        shared.ids[sg][32u + lane] = li;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (sg == 0u) {
    const ulong out_base = ulong(row) * ulong(k_out);
    if (uint(lane) < k_out) {
      const uint dst0 = ascending ? (k_out - 1u - uint(lane)) : uint(lane);
      out_ids[out_base + ulong(dst0)] =
          (hi == 0xFFFFFFFFu) ? -1 : int32_t(hi);
      out_vals[out_base + ulong(dst0)] = topk_key_to_float(hk);
    }
    const uint idx2 = 32u + uint(lane);
    if (idx2 < k_out) {
      const uint dst1 = ascending ? (k_out - 1u - idx2) : idx2;
      out_ids[out_base + ulong(dst1)] =
          (li == 0xFFFFFFFFu) ? -1 : int32_t(li);
      out_vals[out_base + ulong(dst1)] = topk_key_to_float(lk);
    }
  }
}

} // namespace kq_matrix
