// Zero-staging, zero-K-loop-barrier Metal 4 NAX MatmulLaneQuads decode kernels
// for Q4_K Tiled64 (`q4k@t64`), uniform-subblock compacted Q4_K (`q4ku`), and
// MLX affine 4-bit group-64 Tiled64 (`a4g64@t64`).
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
//   - 8 simdgroups (256 threads/TG), BN = 32 output columns, BK = 16 (2x16 per
//     32-element group `g`), `for (uint g = begin + sg; g < end; g += 8)`.
//   - ZERO threadgroup staging of A or B, ZERO `threadgroup_barrier` inside the
//     K-loop.
//   - 1 uint32 load + 1 `simd_shuffle_xor(val, 1)` maps contiguous nibbles
//     (`w[0..3]` = elems 0..31) into Splash's `(lo16=0..15, hi16=16..31)` pair
//     layout, followed by FP16 subnormal FMA unpack (`s * 0x1p24f`) directly into
//     `matmul2d(Height, 32, 16)` right-input cooperative tensors.
//   - Supports Height = 8, 16, 32 (single accumulator; Height = 8 executes
//     matmul2d(16, 32, 16) to avoid the 2.1x Apple10 matmul2d(8, 32, 16) cliff
//     while preserving the `m8` kernel family and storing only `live <= 8`
//     rows), register-loaded `ct_a` with clamped row pointers (zero `dextents`,
//     zero OOB reads on `x` for any M >= 1, zero padding copy), `grid.z` row
//     groups, `bfloat` and `float` outputs, optional fused `UpWithGate` SwiGLU
//     store epilogue (`bf16(silu(gate) * up)` matching MLX 0-ULP), and
//     deterministic `splits >= 1` reduction.
//   - Also provides uniform `q4ku` & `a4g64` column-tile kernels for M = 1
//     (contiguous per-SG super-block slices + factored `s * dot(q, x) + m * sum(x)`)
//     and M = 2, plus generic `float`/`half` fallback kernels.
//
// Apple10+ only (MatmulLaneQuads cooperative tensor operand layout).
// Standalone pure-Metal header (zero MLX header dependencies).
#pragma once
#pragma clang fp reassociate(off)

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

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
  float parts[kMatSplits][kFragRows][kMatCols];
  uint arrival;
};

// Zero-staging MatmulLaneQuads decode/small-batch GEMM for Q4_K, uniform Q4_KU,
// and MLX affine A4G64 Tiled64.
// Grid: (N / 32, splits, ceil(M / Height)), Threadgroup: (32, 8, 1) = 256.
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
    const device bfloat* aux = nullptr) {
  static_assert(
      Height == 8 || Height == 16 || Height == 32,
      "Height must be 8, 16, or 32");

  const uint tile = group.x;
  const uint split = group.y;
  const uint row_group = group.z;
  const uint row0 = row_group * uint(Height);
  if (row0 >= M) {
    return;
  }
  const uint live = min(M - row0, uint(Height));
  const uint col0 = tile * uint(kMatCols);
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
  // mlx-node stores w[0..3] as contiguous 8-nibble words (0..7, 8..15, 16..23,
  // 24..31). Lanes `lane` and `lane ^ 1` share `coord.y` (the same 4 columns)
  // and pair chunks (0,1) and (2,3). Loading `idx32` and shuffling once with
  // `lane ^ 1` yields `u` with lo16 = elems 4*chunk..+3 and hi16 = elems
  // 16+4*chunk..+3.
  const uint idx32 = uint(chunk >> 1u) + (uint(chunk & 1u) << 1u);
  const bool odd_chunk = (chunk & 1u) != 0u;

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const device uint32_t* c0 =
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul +
      ulong(idx32);

  // `g` steps by 8 every iteration so both `sub = g & 7` (Q4_K 32-elem sub-block)
  // and `sub_g64 = (g >> 1) & 3` (A4G64 64-elem group) are loop-invariant.
  const uint sub = (begin + uint(sg)) & 7u;
  const uint sub_g64 = ((begin + uint(sg)) >> 1u) & 3u;
  const device ushort* cs_q4k = nullptr;
  const device half2* cb_h = nullptr;
  const device float2* cb_u = nullptr;
  const device bfloat* cs_a4 = nullptr;
  const device bfloat* cb_a4 = nullptr;
  if constexpr (Fmt == kFmtQ4KU) {
    (void)scales;
    (void)sub;
    (void)sub_g64;
    cb_u = reinterpret_cast<const device float2*>(biases) +
        ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);
  } else if constexpr (Fmt == kFmtA4G64) {
    (void)sub;
    cs_a4 = reinterpret_cast<const device bfloat*>(scales) +
        (ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row)) * 4ul +
        ulong(sub_g64);
    cb_a4 = reinterpret_cast<const device bfloat*>(biases) +
        (ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row)) * 4ul +
        ulong(sub_g64);
  } else {
    (void)sub_g64;
    cs_q4k = reinterpret_cast<const device ushort*>(scales) +
        (ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row)) * 8ul +
        ulong(sub);
    cb_h = reinterpret_cast<const device half2*>(biases) +
        ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);
  }

  // Clamp inactive row pointers to `live - 1` (`live >= 1`) so every lane
  // loads `ct_a` directly from valid device memory with zero `dextents`
  // runtime bounds checks inside the K-loop and zero OOB reads for any M >= 1.
  // Padded rows [live, kOpHeight) are never stored in the epilogue.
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

  for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
    const device uint32_t* g0 = c0 + ulong(g) * 64ul * 4ul;
    const uint sb = g >> 3u;
    const device ushort* gs =
        (Fmt == kFmtQ4K) ? (cs_q4k + ulong(sb) * 64ul * 8ul) : nullptr;
    const device half2* gb_h =
        (Fmt == kFmtQ4K) ? (cb_h + ulong(sb) * 64ul) : nullptr;
    const device float2* gb_u =
        (Fmt == kFmtQ4KU) ? (cb_u + ulong(sb) * 64ul) : nullptr;
    const device bfloat* gs_a4 =
        (Fmt == kFmtA4G64) ? (cs_a4 + ulong(sb) * 256ul) : nullptr;
    const device bfloat* gb_a4 =
        (Fmt == kFmtA4G64) ? (cb_a4 + ulong(sb) * 256ul) : nullptr;

#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint val = g0[ulong(j) * 32ul];
      const uint peer = simd_shuffle_xor(val, ushort(1));
      const uint u = odd_chunk ? ((peer >> 16u) | (val & 0xFFFF0000u))
                               : ((val & 0xFFFFu) | (peer << 16u));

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
             ulong(col0 + c)] = total;
      } else {
        const ulong out_idx = ulong(gr) * ulong(N) + ulong(col0 + c);
        y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
  device atomic_uint* counter = counters + row_group * (N >> 5u) + tile;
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
                   ulong(col0 + c)];
      }
      const ulong out_idx = ulong(gr) * ulong(N) + ulong(col0 + c);
      y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
    }
  }
  kq_split::split_release(counter, tid);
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
//   - maps `+/-INFINITY` to `+/-20.0f` before `precise::tanh`
//   - uses `metal::precise::divide` + `metal::precise::tanh` with FMA
//     contraction disabled so saturated & near-tie logits match bit-for-bit.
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
  float scaled;
  if (mag == 0x7F800000u) {
    scaled = (ux & 0x80000000u) ? -20.0f : 20.0f;
  } else {
    const float ratio = metal::precise::divide(x, cap);
    scaled = metal::clamp(ratio, -20.0f, 20.0f);
  }
  return cap * metal::precise::tanh(scaled);
}

struct MatrixArgmaxShared {
  float parts[kMatSplits][16][kMatCols];
};

// Stage 1 fused uniform `q4ku@t64` MatmulLaneQuads GEMM + per-tile 32-col
// warp argmax (`splits = 1`, zero `[M, N]` logit writes to DRAM).
// Grid: (ceil(N / 32), 1, ceil(M / Height)), Threadgroup: (32, 8, 1) = 256.
// Writes tile-major `partial_vals[tile * M + gr]` (f32) and
// `partial_ids[tile * M + gr]` (i32) so each TG hits 1 contiguous 64B/128B
// cache line per buffer instead of 2*M scattered RMW lines.
template <ushort Height>
METAL_FUNC void q4k_matrix_nax_u_argmax_p1_impl(
    const device uint32_t* w,
    const device float2* biases,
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
  const uint idx32 = uint(chunk >> 1u) + (uint(chunk & 1u) << 1u);
  const bool odd_chunk = (chunk & 1u) != 0u;

  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const device uint32_t* c0 =
      w + (ulong(plane_tile) * ulong(groups) * 64ul + ulong(plane_row)) * 4ul +
      ulong(idx32);
  const device float2* cb_u =
      biases + ulong(plane_tile) * ulong(num_sb) * 64ul + ulong(plane_row);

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
    const device uint32_t* g0 = c0 + ulong(g) * 64ul * 4ul;
    const device float2* gb_u = cb_u + ulong(g >> 3u) * 64ul;

#pragma unroll
    for (ushort j = 0; j < 4; ++j) {
      const uint val = g0[ulong(j) * 32ul];
      const uint peer = simd_shuffle_xor(val, ushort(1));
      const uint u = odd_chunk ? ((peer >> 16u) | (val & 0xFFFF0000u))
                               : ((val & 0xFFFFu) | (peer << 16u));

      const float2 sm = gb_u[8u * uint(j)];
      const float s = sm.x * 0x1p24f;
      const float m = sm.y;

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
  float parts[kMatSplits][Rows][kMatCols];
  uint arrival;
};

// Column-tile decode kernel for uniform-subblock compacted Q4_K (`q4ku`) at
// M = 1 or M = 2 (bfloat16 input -> bfloat16 or float32 output, with optional
// fused SwiGLU store epilogue).
// Grid: (N / 32, splits, 1), Threadgroup: (32, 8, 1) = 256 threads.
// Lane `lane` owns output column `col0 + lane`; simdgroup `sg` strides by 8
// across 32-element groups `[begin, end)`.
template <ushort Rows, typename Out, MatrixEpilogue Ep = kEpNone>
METAL_FUNC void q4k_col_u_impl(
    const device uint32_t* w,
    const device float2* uniform_biases,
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
    const device bfloat* aux = nullptr) {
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
  const device float2* cb_u =
      uniform_biases + ulong(plane_tile) * ulong(num_sb) * 64ul +
      ulong(plane_row);

  float acc[Rows];
#pragma unroll
  for (ushort r = 0; r < Rows; ++r) {
    acc[r] = 0.0f;
  }

  if constexpr (Rows == 1) {
    // Partition `[begin, end)` contiguously across the 8 SGs so consecutive
    // iterations stay inside the same 256-element super-block (loading `cb_u`
    // once per super-block instead of every 32-element group) and factor
    // `s * dot(q, x) + m * sum(x)` with 2 parallel `float2` accumulators.
    const uint span = end - begin;
    const uint sg_begin = begin + (uint(sg) * span) / uint(kMatSplits);
    const uint sg_end = begin + ((uint(sg) + 1u) * span) / uint(kMatSplits);
    float row_acc = 0.0f;
    uint g = sg_begin;
    while (g < sg_end) {
      const uint sb = g >> 3u;
      const uint sb_end = min((sb + 1u) << 3u, sg_end);
      const float2 sm = cb_u[ulong(sb) * 64ul];
      const float s24 = sm.x * 0x1p24f;
      const float m = sm.y;
      float2 d0 = float2(0.0f);
      float2 d1 = float2(0.0f);
      float xs = 0.0f;
      for (; g < sb_end; ++g) {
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
    acc[0] = row_acc;
  } else {
    for (uint g = begin + uint(sg); g < end; g += uint(kMatSplits)) {
      const uint4 w4 =
          *reinterpret_cast<const device uint4*>(c0 + ulong(g) * 64ul * 4ul);
      const float2 sm = cb_u[ulong(g >> 3u) * 64ul];
      const float2 s24 = float2(sm.x * 0x1p24f);
      const float2 m2 = float2(sm.y);
#pragma unroll
      for (ushort r = 0; r < Rows; ++r) {
        const device uint4* xr = reinterpret_cast<const device uint4*>(
            x + ulong(r) * ulong(K) + ulong(g) * 32ul);
        float row_acc = acc[r];
#pragma unroll
        for (ushort k = 0; k < 4; ++k) {
          const uint4 x8 = xr[k];
          const float4 f_lo = float4(as_type<bfloat4>(x8.xy));
          const float4 f_hi = float4(as_type<bfloat4>(x8.zw));
          const uint v = w4[k];
          const float2 w04 =
              fma(float2(as_type<half2>(v & 0x000F000Fu)), s24, m2);
          const float2 w15 =
              fma(float2(as_type<half2>((v >> 4u) & 0x000F000Fu)), s24, m2);
          const float2 w26 =
              fma(float2(as_type<half2>((v >> 8u) & 0x000F000Fu)), s24, m2);
          const float2 w37 =
              fma(float2(as_type<half2>((v >> 12u) & 0x000F000Fu)), s24, m2);
          row_acc = fma(
              w04.x,
              f_lo.x,
              fma(w15.x,
                  f_lo.y,
                  fma(w26.x, f_lo.z, fma(w37.x, f_lo.w, row_acc))));
          row_acc = fma(
              w04.y,
              f_hi.x,
              fma(w15.y,
                  f_hi.y,
                  fma(w26.y, f_hi.z, fma(w37.y, f_hi.w, row_acc))));
        }
        acc[r] = row_acc;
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
             ulong(col0 + lane)] = total;
      } else {
        const ulong out_idx = ulong(r) * ulong(N) + ulong(col0 + lane);
        y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
      }
    }
  }

  if (splits <= 1u) {
    return;
  }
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
      const ulong out_idx = ulong(r) * ulong(N) + ulong(col0 + lane);
      y[out_idx] = apply_epilogue<Ep, Out>(total, aux, out_idx);
    }
  }
  kq_split::split_release(counter, tid);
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

} // namespace kq_matrix
