// Standalone Metal 4 (`-std=metal4.0 -O3`) Tiled64 INT8-activation NAX prefill
// kernels (`int8 x int8 -> int32` with per-64 activation quantization).
//
// Zero MLX header dependencies, plain non-template `kernel void` entrypoints:
//   - `kquant_quantize_prefill_int8`: per-64 symmetric INT8 activation
//     quantizer producing:
//       * `xq [M_pad, K]` (`int8`) in Even/Odd nibble-aligned slot order:
//         each 32-element half stores even indices `{0,2,4,6}` of chunk `c` at
//         `c*4..+3` and odd indices `{1,3,5,7}` at `16 + c*4..+3` so `Q4_K`
//         unpacks `v & 0x0F0F0F0F` and `(v >> 4) & 0x0F0F0F0F` directly into
//         `ct_b` with zero byte interleaving
//       * `x_sa [K/64, M_pad]` (`float32`) per-64 scale (0x7fc00000 on NaN/Inf)
//       * `x_ysum [M_pad, U_pad]` (`float32`, `U_pad = ((K/32 + 15)/16)*16`)
//         per-32 `(scale * 2^-12) * sum32(qa)` for Q4_K/Q5_K m-term
//         (exact FP32 exponent shift: never overflows for any finite bf16
//         input and preserves bit-exact affine cancellation)
//   - 17 plain GEMM kernels:
//     * `IQ4_XS` / `IQ4_NL` (6 kernels, BM=32, BN=64, 64 threads): v4
//       double-buffered `tg_s[2][8][64]` (4096 B), 1 barrier / 256 K, walk-16
//       schedule, `matmul2d(16, 32, 16)`, Even/Odd nibble lookup.
//     * `Q5_K` (3 kernels, BM=32, BN=64, 64 threads): Split-Pass with
//       double-buffered `tg_s[2][8][64]` (4096 B, direct 5-bit Even/Odd unpack,
//       zero LUT) + Pass 2 FP32 `matmul2d(32, 32, 16)`.
//     * `Q4_K` & uniform `Q4_KU` (8 kernels: `{plain, res, swiglu, swiglu_i8out}`
//       x `{general, uniform}`, BM=64, BN=64, 4 SGs = 128 threads):
//       - 2x2 SG grid, each SG computes 32x32 via `matmul2d(32, 32, 32)`,
//         walk-32 L2 tile schedule, named `float4 cf00..cf13` accumulators.
//       - Direct Even/Odd register nibble unpack (`v & 0x0F0F0F0F`,
//         `(v>>4) & 0x0F0F0F0F`) with `h=1` weight prefetch — zero byte
//         interleaving and zero TG LUT lookups.
//       - Uniform `q4ku`: zero TG memory and zero barriers in the K-loop,
//         two back-to-back `matmul2d(32, 32, 32)` per 64 K fold, plus a
//         2x-unrolled coalesced `simd_shuffle_xor` post-loop `m`-term.
//       - General `q4k`: Pass-2-first FP32 `matmul2d(32, 32, 16)` `m`-term
//         (reusing 8192 B `raw_tg` as double-buffered `tg_mb[2][64][16]` and
//         per-SG combine buffer, freeing `m_acc` registers before Pass 1)
//         followed by double-buffered `tg_s[2][8][64]` Pass 1 with `h=1`
//         weight prefetch.
//       - Fused `swiglu_i8out` epilogue uses 512 B `tg_amax` (reusing `raw_tg`
//         for general `q4k`) + `simd_shuffle_xor(1)` Even/Odd repack to emit
//         `(out_xq, out_x_sa, out_x_ysum)` matching `kquant_quantize_prefill_int8`
//         bit-for-bit.

#pragma clang fp reassociate(off)

#include "kquant_prefill_nax.h"

namespace kq_prefill_i8 {

using namespace metal;
using namespace mpp::tensor_ops;
using namespace kq_m8;
using namespace kq_prefill;

constant constexpr uint kI8FragM = 16;
constant constexpr uint kI8FragN = 32;
constant constexpr uint kI8FragK = 16;
constant constexpr uint kI8RowFrags = 2;
constant constexpr uint kI8Elements = 16;
constant constexpr uint kI8BM = kI8RowFrags * kI8FragM; // 32
constant constexpr uint kI8BN = 64;
constant constexpr uint kI8GridX = 16;
constant constexpr uint kI8Walk = 16;
constant constexpr uint kI8WalkQ4K = 32;

// Lane's (col, row) in Apple10 matmul2d int8 16x16 fragment layout.
METAL_FUNC short2 i8_coord(ushort lane) {
  const short qid = lane >> 2;
  return short2(
      ((qid & 2) | (lane & 1)) * 4,
      (qid & 4) | ((lane >> 1) & 3));
}

// L2-locality tile walk: `Walk` consecutive threadgroups process up to `Walk`
// row tiles of the same 64-column weight tile before advancing columns.
template <uint Walk>
METAL_FUNC uint2 i8_walk(uint at, uint2 grid) {
  const uint block = at / (Walk * grid.x);
  const uint height = min(Walk, grid.y - block * Walk);
  const uint i = at - block * Walk * grid.x;
  return uint2(i / height, block * Walk + i % height);
}

template <int epilogue>
METAL_FUNC void store_bf16_quad(
    device bfloat* y,
    const device bfloat* aux,
    ulong o0,
    float v0,
    float v1,
    float v2,
    float v3) {
  if constexpr (epilogue == KQ_EP_NONE) {
    *reinterpret_cast<device bfloat4*>(y + o0) =
        bfloat4(bfloat(v0), bfloat(v1), bfloat(v2), bfloat(v3));
  } else {
    const bfloat4 a4 = *reinterpret_cast<const device bfloat4*>(aux + o0);
    if constexpr (epilogue == KQ_EP_RESIDUAL) {
      *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
          kq_bf16_residual(a4.x, bfloat(v0)),
          kq_bf16_residual(a4.y, bfloat(v1)),
          kq_bf16_residual(a4.z, bfloat(v2)),
          kq_bf16_residual(a4.w, bfloat(v3)));
    } else {
      static_assert(epilogue == KQ_EP_SWIGLU, "unknown store epilogue");
      *reinterpret_cast<device bfloat4*>(y + o0) = bfloat4(
          kq_bf16_swiglu(a4.x, bfloat(v0)),
          kq_bf16_swiglu(a4.y, bfloat(v1)),
          kq_bf16_swiglu(a4.z, bfloat(v2)),
          kq_bf16_swiglu(a4.w, bfloat(v3)));
    }
  }
}

// ============================================================================
// v4 IQ4_XS & IQ4_NL:
//   - Double-buffered tg_s[2][8][64] (4096 B) + tl256[256] (512 B) = 4608 B
//   - 1 threadgroup_barrier per 256-element super-block
//   - Per-64 activation scale x_sa[g64, m], pair LUT lookup via tl256
// ============================================================================
template <bool IsIQ4NL, int epilogue>
METAL_FUNC void iq4_i8_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device half* biases,
    const device int8_t* xq,
    const device float* x_sa,
    device bfloat* y,
    const device bfloat* aux,
    int K,
    int N,
    int M,
    int M_pad,
    threadgroup uchar* raw_tg,
    uint2 group,
    ushort lane,
    ushort sg) {
  const uint col_tiles = uint(N) / kI8BN;
  const uint row_tiles = (uint(M) + kI8BM - 1u) / kI8BM;
  const uint at = group.y * kI8GridX + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint lid = uint(sg) * 32u + uint(lane);
  threadgroup float (*tg_s)[8][64] =
      reinterpret_cast<threadgroup float (*)[8][64]>(raw_tg);
  threadgroup char2* tl256 =
      reinterpret_cast<threadgroup char2*>(raw_tg + 4096u);
  for (uint i = lid; i < 256u; i += 64u) {
    tl256[i] = char2(kIQ4[i & 15u], kIQ4[i >> 4u]);
  }

  const uint2 tile = i8_walk<kI8Walk>(at, uint2(col_tiles, row_tiles));
  const uint row_base = tile.y * kI8BM;
  const uint col_local = uint(sg) * kI8FragN;
  const short2 coord = i8_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_lane = col_local + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kI8BN + n_run_local;

  constexpr auto desc = matmul2d_descriptor(
      kI8FragM,
      kI8FragN,
      kI8FragK,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(
      kI8FragM,
      kI8FragN,
      kI8FragK,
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
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();

  float cf[kI8RowFrags][kI8Elements];
#pragma unroll
  for (uint i = 0u; i < kI8RowFrags; ++i) {
#pragma unroll
    for (uint e = 0u; e < kI8Elements; ++e) {
      cf[i][e] = 0.0f;
    }
  }

  const uint units = uint(K) / 32u;
  const uint num_sb = uint(K) / 256u;
  const device uint32_t* w_base =
      w + (ulong(tile.x) * units * 64u + n_lane) * 4u + cx;
  const device int8_t* x_base = xq + ulong(m_base) * uint(K) + cx * 4u;
  const ulong x_s8 = ulong(8u) * uint(K);
  const ulong x_s16 = ulong(16u) * uint(K);
  const ulong sb_tile_base = ulong(tile.x) * num_sb * 64u + lid;
  const ulong u_tile_base = ulong(tile.x) * units * 64u + lid;

  for (uint sb = 0u; sb < num_sb; ++sb) {
    const uint buf = sb & 1u;
    if constexpr (IsIQ4NL) {
      const ulong u_sb = u_tile_base + ulong(sb) * 8u * 64u;
#pragma unroll
      for (uint u = 0u; u < 8u; ++u) {
        const ulong idx = u_sb + ulong(u) * 64u;
        tg_s[buf][u][lid] =
            float(biases[idx]) * float(as_type<int8_t>(scales[idx]));
      }
    } else {
      const ulong col_sb = sb_tile_base + ulong(sb) * 64u;
      const float d_col = float(biases[col_sb]);
      const uint2 sc2 =
          *reinterpret_cast<const device uint2*>(scales + col_sb * 8u);
      const char4 c0 = as_type<char4>(sc2.x);
      const char4 c1 = as_type<char4>(sc2.y);
      tg_s[buf][0][lid] = d_col * float(c0.x);
      tg_s[buf][1][lid] = d_col * float(c0.y);
      tg_s[buf][2][lid] = d_col * float(c0.z);
      tg_s[buf][3][lid] = d_col * float(c0.w);
      tg_s[buf][4][lid] = d_col * float(c1.x);
      tg_s[buf][5][lid] = d_col * float(c1.y);
      tg_s[buf][6][lid] = d_col * float(c1.z);
      tg_s[buf][7][lid] = d_col * float(c1.w);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(disable)
    for (uint g = 0u; g < 4u; ++g) {
      const uint g64 = sb * 4u + g;
      const device float* xsg = x_sa + ulong(g64) * uint(M_pad) + m_base;
      const float sa00 = xsg[0];
      const float sa01 = xsg[8];
      const float sa10 = xsg[16];
      const float sa11 = xsg[24];
#pragma clang loop unroll(disable)
      for (uint h = 0u; h < 2u; ++h) {
        const uint u = g * 2u + h;
        const uint g32 = sb * 8u + u;
        const device uint32_t* w_u = w_base + ulong(g32) * 256u;
        uint wv[4];
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          wv[q] = w_u[q * 32u];
        }
#pragma unroll
        for (uint t = 0u; t < 2u; ++t) {
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const uint nibs =
                (t == 0u) ? (wv[q] & 0x0F0F0F0Fu) : ((wv[q] >> 4u) & 0x0F0F0F0Fu);
            const uint packed = nibs | (nibs >> 4u);
            const char2 p0 = tl256[packed & 0xFFu];
            const char2 p1 = tl256[(packed >> 16u) & 0xFFu];
            const uint base = q * 4u;
            ct_b[base + 0u] = p0.x;
            ct_b[base + 1u] = p0.y;
            ct_b[base + 2u] = p1.x;
            ct_b[base + 3u] = p1.y;
          }
          const ulong xo = ulong(g32) * 32u + t * 16u;
#pragma unroll
          for (uint hf = 0u; hf < kI8RowFrags; ++hf) {
            const device int8_t* xa = x_base + ulong(hf) * x_s16 + xo;
            const char4 a0 =
                as_type<char4>(*reinterpret_cast<const device uint*>(xa));
            const char4 a1 = as_type<char4>(
                *reinterpret_cast<const device uint*>(xa + x_s8));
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
        const float4 s0 = *reinterpret_cast<const threadgroup float4*>(
            &tg_s[buf][u][n_run_local]);
        const float4 s1 = *reinterpret_cast<const threadgroup float4*>(
            &tg_s[buf][u][n_run_local + 16u]);
#pragma unroll
        for (uint e = 0u; e < kI8Elements; ++e) {
          const uint r = (e & 7u) >> 2u;
          const float s = (e >> 3u) ? s1[e & 3u] : s0[e & 3u];
          cf[0][e] = fma((r ? sa01 : sa00) * s, float(acc0[e]), cf[0][e]);
          cf[1][e] = fma((r ? sa11 : sa10) * s, float(acc1[e]), cf[1][e]);
        }
      }
    }
  }

#pragma unroll
  for (uint i = 0u; i < kI8RowFrags; ++i) {
#pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint m = m_base + i * kI8FragM + r * 8u;
      if (m >= uint(M)) {
        continue;
      }
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint eb = h * 8u + r * 4u;
        const ulong o0 = ulong(m) * uint(N) + n_run + h * 16u;
        store_bf16_quad<epilogue>(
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

// ============================================================================
// v6 Split-Pass Q4_K & Q5_K:
//   Pass 1 (Hot INT8 loop): ZERO m-term, ZERO tg_m!
//     - Q4_K: double-buffered tg_s[2][8][64] (4096 B) + tl256[256] (512 B) = 4608 B
//     - Q5_K: single-buffered tg_s[8][64] (2048 B) + tl1024[1024] (2048 B) = 4096 B
//   Pass 2 (After K-loop): exact FP32 1/32-FLOP matmul2d(32, 32, 16) for m-term!
//     - Single-buffered tg_mb[64][16] float (4096 B inside raw_tg)
//     - `x_ysum` stores `(x_sa * 2^-12) * sum32(qa)` and `tg_mb` stores
//       `(-dmin * mn) * 2^+12` (exact exponent shift, zero overflow for any
//       finite bf16 input, bit-exact affine cancellation when `d*sc*q == dmin*mn`)
//     - Handles odd num_sb cleanly (zero-pads second sb slot + U_pad tail cols)
//   Combine: 2 row halves x (16 x 64 float = 4096 B inside raw_tg), vectorized
//     bfloat4 store with fused NONE / RESIDUAL / SWIGLU epilogue.
// ============================================================================
template <bool IsQ5K, int epilogue>
METAL_FUNC void q45k_split_i8_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device half* biases,
    const device int8_t* xq,
    const device float* x_sa,
    const device float* x_ysum,
    device bfloat* y,
    const device bfloat* aux,
    int K,
    int N,
    int M,
    int M_pad,
    threadgroup uchar* raw_tg,
    uint2 group,
    ushort lane,
    ushort sg) {
  const uint col_tiles = uint(N) / kI8BN;
  const uint row_tiles = (uint(M) + kI8BM - 1u) / kI8BM;
  const uint at = group.y * kI8GridX + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint lid = uint(sg) * 32u + uint(lane);
  const uint2 tile = i8_walk<kI8Walk>(at, uint2(col_tiles, row_tiles));
  const uint row_base = tile.y * kI8BM;
  const uint col_local = uint(sg) * kI8FragN;
  const short2 coord = i8_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_lane = col_local + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kI8BN + n_run_local;

  // raw_tg layout in Pass 1:
  //   Q5K (4096 B): tg_s0 (2048 B @ 0) + tl1024 (2048 B @ 2048)
  //   Q4K (4096 B): double-buffered tg_s0/tg_s1 (zero LUT)
  threadgroup float (*tg_s0)[64] =
      reinterpret_cast<threadgroup float (*)[64]>(raw_tg);
  threadgroup float (*tg_s1)[64] =
      reinterpret_cast<threadgroup float (*)[64]>(raw_tg + 2048u);
  threadgroup char2* tl = reinterpret_cast<threadgroup char2*>(raw_tg + 2048u);
  if constexpr (IsQ5K) {
    for (uint i = lid; i < 1024u; i += 64u) {
      tl[i] = char2(int8_t(i & 31u), int8_t(i >> 5u));
    }
  }

  constexpr auto desc = matmul2d_descriptor(
      kI8FragM,
      kI8FragN,
      kI8FragK,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc_set = matmul2d_descriptor(
      kI8FragM,
      kI8FragN,
      kI8FragK,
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
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();
  auto acc1 = op.template get_destination_cooperative_tensor<
      decltype(ct_a),
      decltype(ct_b),
      int32_t>();

  float cf[kI8RowFrags][kI8Elements];
#pragma unroll
  for (uint i = 0u; i < kI8RowFrags; ++i) {
#pragma unroll
    for (uint e = 0u; e < kI8Elements; ++e) {
      cf[i][e] = 0.0f;
    }
  }

  const uint units = uint(K) / 32u;
  const uint u_pad = ((units + 15u) / 16u) * 16u;
  const uint num_sb = uint(K) / 256u;
  constexpr uint kBits = IsQ5K ? 5u : 4u;
  const device uint32_t* w_base =
      w + (ulong(tile.x) * units * 64u + n_lane) * kBits + cx;
  const device int8_t* x_base = xq + ulong(m_base) * uint(K) + cx * 4u;
  const ulong x_s8 = ulong(8u) * uint(K);
  const ulong x_s16 = ulong(16u) * uint(K);
  const ulong sb_tile_base = ulong(tile.x) * num_sb * 64u + lid;

  // Precomputed pure-32-bit shift constants for Q5_K (zero 64-bit shifts).
  const uint q5_t0_rsh = cx * 8u;
  const uint q5_t0_lsh = (32u - q5_t0_rsh) & 31u;
  const uint q5_t0_mask = (cx >= 2u) ? 0xFFFFFFFFu : 0u;
  const bool q5_t1_hi = (cx >= 2u);
  const uint q5_t1_ash = 20u + 8u * (cx & 1u);
  const uint q5_t1_bsh = 12u - 8u * (cx & 1u);
  const uint q5_t1_hrsh = 4u + 8u * (cx & 1u);

  // ---------------- PASS 1: Pure INT8 dot product (ZERO m-term) -------------
  for (uint sb = 0u; sb < num_sb; ++sb) {
    threadgroup float (*tg_s)[64] = IsQ5K ? tg_s0 : ((sb & 1u) ? tg_s1 : tg_s0);
    if constexpr (IsQ5K) {
      if (sb > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    const ulong col_sb = sb_tile_base + ulong(sb) * 64u;
    const float d_col = float(biases[col_sb * 2u]);
    const uint4 sc4 =
        *reinterpret_cast<const device uint4*>(scales + col_sb * 16u);
#pragma unroll
    for (uint p = 0u; p < 4u; ++p) {
      const uchar4 b = as_type<uchar4>(sc4[p]);
      tg_s[2u * p + 0u][lid] = d_col * float(b.x);
      tg_s[2u * p + 1u][lid] = d_col * float(b.z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(disable)
    for (uint g = 0u; g < 4u; ++g) {
      const uint g64 = sb * 4u + g;
      const device float* xsg = x_sa + ulong(g64) * uint(M_pad) + m_base;
      const float sa00 = xsg[0];
      const float sa01 = xsg[8];
      const float sa10 = xsg[16];
      const float sa11 = xsg[24];
#pragma clang loop unroll(disable)
      for (uint h = 0u; h < 2u; ++h) {
        const uint u = g * 2u + h;
        const uint g32 = sb * 8u + u;
        if constexpr (IsQ5K) {
          const device uint32_t* w_u = w_base + ulong(g32) * 320u;
          uint v0[4], v1[4];
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            const device uint32_t* wq = w_u + q * 40u;
            const uint w0 = wq[0];
            const uint w1 = wq[1];
            v0[q] = (w0 >> q5_t0_rsh) | ((w1 << q5_t0_lsh) & q5_t0_mask);
            v1[q] = q5_t1_hi ? (w1 >> q5_t1_hrsh)
                             : ((w0 >> q5_t1_ash) | (w1 << q5_t1_bsh));
          }
#pragma unroll
          for (uint t = 0u; t < 2u; ++t) {
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
              const uint a = v0[q] >> (t * 5u);
              const uint b = v1[q] >> (t * 5u);
              const char2 p0 = tl[(a & 31u) | ((a >> 5u) & 0x3E0u)];
              const char2 p1 = tl[(b & 31u) | ((b >> 5u) & 0x3E0u)];
              const uint base = q * 4u;
              ct_b[base + 0u] = p0.x;
              ct_b[base + 1u] = p0.y;
              ct_b[base + 2u] = p1.x;
              ct_b[base + 3u] = p1.y;
            }
            const ulong xo = ulong(g32) * 32u + t * 16u;
#pragma unroll
            for (uint hf = 0u; hf < kI8RowFrags; ++hf) {
              const device int8_t* xa = x_base + ulong(hf) * x_s16 + xo;
              const char4 a0 =
                  as_type<char4>(*reinterpret_cast<const device uint*>(xa));
              const char4 a1 = as_type<char4>(
                  *reinterpret_cast<const device uint*>(xa + x_s8));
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
        } else {
          const device uint32_t* w_u = w_base + ulong(g32) * 256u;
          uint wv[4];
#pragma unroll
          for (uint q = 0u; q < 4u; ++q) {
            wv[q] = w_u[q * 32u];
          }
#pragma unroll
          for (uint t = 0u; t < 2u; ++t) {
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
              const char4 b = as_type<char4>(
                  (t == 0u) ? (wv[q] & 0x0F0F0F0Fu)
                            : ((wv[q] >> 4u) & 0x0F0F0F0Fu));
              const uint base = q * 4u;
              ct_b[base + 0u] = b.x;
              ct_b[base + 1u] = b.y;
              ct_b[base + 2u] = b.z;
              ct_b[base + 3u] = b.w;
            }
            const ulong xo = ulong(g32) * 32u + t * 16u;
#pragma unroll
            for (uint hf = 0u; hf < kI8RowFrags; ++hf) {
              const device int8_t* xa = x_base + ulong(hf) * x_s16 + xo;
              const char4 a0 =
                  as_type<char4>(*reinterpret_cast<const device uint*>(xa));
              const char4 a1 = as_type<char4>(
                  *reinterpret_cast<const device uint*>(xa + x_s8));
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
        }
        const float4 s0 =
            *reinterpret_cast<const threadgroup float4*>(&tg_s[u][n_run_local]);
        const float4 s1 = *reinterpret_cast<const threadgroup float4*>(
            &tg_s[u][n_run_local + 16u]);
#pragma unroll
        for (uint e = 0u; e < kI8Elements; ++e) {
          const uint r = (e & 7u) >> 2u;
          const float s = (e >> 3u) ? s1[e & 3u] : s0[e & 3u];
          cf[0][e] = fma((r ? sa01 : sa00) * s, float(acc0[e]), cf[0][e]);
          cf[1][e] = fma((r ? sa11 : sa10) * s, float(acc1[e]), cf[1][e]);
        }
      }
    }
  }

  // ---------------- PASS 2: Exact FP32 1/32-FLOP matmul2d(32, 32, 16) -------
  // Reuse `raw_tg` (4096 B) as single-buffered `tg_mb[64][16]` float!
  // `x_ysum` stores `(x_sa * 2^-12) * sum32(qa)` in float32 (since
  // |sum32(qa)| <= 4064 < 2^12, it never overflows for any finite bf16 input),
  // and `tg_mb` stores `(-dmin * mn) * 2^+12` in float32 (exact exponent shift,
  // zero mantissa rounding, exact cancellation when `d * sc * q == dmin * mn`).
  threadgroup float* tg_mb = reinterpret_cast<threadgroup float*>(raw_tg);

  constexpr auto desc_m = matmul2d_descriptor(
      32,
      32,
      16,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_m, execution_simdgroups<1>> op_m;
  auto tA_m = tensor(
      const_cast<device float*>(x_ysum + ulong(row_base) * u_pad),
      dextents<int, 2>{int(u_pad), 32},
      array<int, 2>{1, int(u_pad)});
  tensor<threadgroup float, dextents<int, 2>, tensor_inline> tB_m(
      tg_mb + col_local * 16u, dextents<int, 2>{16, 32}, array<int, 2>{1, 16});
  auto a_m0 = tA_m.template slice<16, 32>(0, 0);
  auto b_m0 = tB_m.template slice<16, 32>(0, 0);
  auto m_acc = op_m.template get_destination_cooperative_tensor<
      decltype(a_m0),
      decltype(b_m0),
      float>();
#pragma unroll
  for (ushort i = 0; i < m_acc.get_capacity(); ++i) {
    m_acc[i] = 0.0f;
  }

  const uint num_m_steps = (num_sb + 1u) / 2u;
  for (uint ms = 0u; ms < num_m_steps; ++ms) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint sbi = 0u; sbi < 2u; ++sbi) {
      threadgroup float* dst = tg_mb + lid * 16u + sbi * 8u;
      const uint sb_idx = ms * 2u + sbi;
      if (sb_idx < num_sb) {
        const ulong col_sb = sb_tile_base + ulong(sb_idx) * 64u;
        const float m_col = -(float(biases[col_sb * 2u + 1u]) * 4096.0f);
        const uint4 sc4 =
            *reinterpret_cast<const device uint4*>(scales + col_sb * 16u);
#pragma unroll
        for (uint p = 0u; p < 4u; ++p) {
          const uchar4 b = as_type<uchar4>(sc4[p]);
          dst[2u * p + 0u] = m_col * float(b.y);
          dst[2u * p + 1u] = m_col * float(b.w);
        }
      } else {
#pragma unroll
        for (uint p = 0u; p < 8u; ++p) {
          dst[p] = 0.0f;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl = tA_m.template slice<16, 32>(int(ms * 16u), 0);
    op_m.run(a_sl, b_m0, m_acc);
  }

  // ---------------- Combine Pass 1 (`cf`) + Pass 2 (`m_acc`) ----------------
  // Reuse `raw_tg` (4096 B = 16 x 64 float) across 2 row halves.
  threadgroup float* tg_half = reinterpret_cast<threadgroup float*>(raw_tg);
#pragma unroll
  for (uint half_i = 0u; half_i < 2u; ++half_i) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (ushort i = 0; i < m_acc.get_capacity(); ++i) {
      if (!m_acc.is_valid_element(i)) {
        continue;
      }
      const auto idx = m_acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      if ((r >> 4u) == half_i) {
        tg_half[(r & 15u) * 64u + col_local + uint(idx[0])] = float(m_acc[i]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint r = 0u; r < 2u; ++r) {
      const uint local_r = uint(coord.y) + r * 8u;
      const uint m = row_base + half_i * 16u + local_r;
      if (m >= uint(M)) {
        continue;
      }
#pragma unroll
      for (uint h = 0u; h < 2u; ++h) {
        const uint eb = h * 8u + r * 4u;
        const float4 mv = *reinterpret_cast<const threadgroup float4*>(
            tg_half + local_r * 64u + n_run_local + h * 16u);
        const ulong o0 = ulong(m) * uint(N) + n_run + h * 16u;
        store_bf16_quad<epilogue>(
            y,
            aux,
            o0,
            cf[half_i][eb + 0u] + mv.x,
            cf[half_i][eb + 1u] + mv.y,
            cf[half_i][eb + 2u] + mv.z,
            cf[half_i][eb + 3u] + mv.w);
      }
    }
  }
}

// ============================================================================
// BM=64, BN=64 (4 SGs = 128 threads) Q4_K & uniform Q4_KU INT8 Prefill:
//   - 2x2 SG grid: sg_m = sg >> 1 (32 rows/SG), sg_n = sg & 1 (32 cols/SG).
//   - Walk-32 L2 tile schedule, named `float4 cf00..cf13` accumulators.
//   - Direct Even/Odd register nibble unpack (`v & 0x0F0F0F0F`,
//     `(v>>4) & 0x0F0F0F0F`) into `matmul2d(32, 32, 32)` with `h=1` weight
//     prefetch (ZERO byte interleaving, ZERO TG LUT).
//   - Uniform `IsUniform == true`: ZERO TG memory and ZERO K-loop barriers;
//     2 back-to-back `matmul2d(32, 32, 32)` calls per 64 K fold, plus a
//     separate 2x-unrolled coalesced `simd_shuffle_xor` post-loop `m`-term
//     (keeping `m0, m1` and `x_ysum` out of the hot INT8 register set).
//   - General `IsUniform == false`: Pass-2-first FP32 `matmul2d(32, 32, 16)`
//     `m`-term reusing 8192 B `raw_tg` (`tg_mb[2][64][16]` + per-SG combine
//     buffer -> `m_acc` is dead before Pass 1 starts), followed by double-
//     buffered `tg_s[2][8][64]` Pass 1 with `h=1` weight prefetch.
//   - Optional `EmitInt8 == true` (with `epilogue == KQ_EP_SWIGLU`) emits
//     Even/Odd `(out_xq, out_x_sa, out_x_ysum)` directly using 512 B `tg_amax`
//     (reusing `raw_tg` for general `Q4_K`), matching `kq_bf16_swiglu` +
//     `kquant_quantize_prefill_int8` bit-for-bit.
// ============================================================================
constant constexpr uint kI8BM64 = 64;

template <bool IsUniform, int epilogue, bool EmitInt8>
METAL_FUNC void q4k_i8_bm64_impl(
    const device uint32_t* w,
    const device uint8_t* scales,
    const device void* biases,
    const device int8_t* xq,
    const device float* x_sa,
    const device float* x_ysum,
    device bfloat* y,
    const device bfloat* aux,
    device int8_t* out_xq,
    device float* out_x_sa,
    device float* out_x_ysum,
    int K,
    int N,
    int M,
    int M_pad,
    threadgroup uchar* raw_tg,
    uint2 group,
    ushort lane,
    ushort sg) {
  static_assert(
      !EmitInt8 || epilogue == KQ_EP_SWIGLU,
      "EmitInt8 is only instantiated with KQ_EP_SWIGLU");

  const uint col_tiles = uint(N) / kI8BN;
  const uint row_tiles = (uint(M) + kI8BM64 - 1u) / kI8BM64;
  const uint at = group.y * kI8GridX + group.x;
  if (at >= col_tiles * row_tiles) {
    return;
  }

  const uint2 tile = i8_walk<kI8WalkQ4K>(at, uint2(col_tiles, row_tiles));
  const uint sg_m = uint(sg) >> 1u;
  const uint sg_n = uint(sg) & 1u;
  const uint row_base = tile.y * kI8BM64 + sg_m * 32u;
  const bool sg_has_rows = (row_base < uint(M));

  if constexpr (IsUniform && !EmitInt8) {
    if (!sg_has_rows) {
      return;
    }
  }

  const uint col_local = sg_n * kI8FragN;
  const short2 coord = i8_coord(lane);
  const uint cx = uint(coord.x) >> 2u;
  const uint m_base = row_base + uint(coord.y);
  const uint n_lane = col_local + uint(coord.y);
  const uint n_run_local = col_local + uint(coord.x);
  const uint n_run = tile.x * kI8BN + n_run_local;
  const uint units = uint(K) >> 5u;
  const uint u_pad = ((units + 15u) / 16u) * 16u;
  const uint num_sb = uint(K) >> 8u;

  float4 cf00 = 0.0f;
  float4 cf01 = 0.0f;
  float4 cf02 = 0.0f;
  float4 cf03 = 0.0f;
  float4 cf10 = 0.0f;
  float4 cf11 = 0.0f;
  float4 cf12 = 0.0f;
  float4 cf13 = 0.0f;

  if constexpr (IsUniform) {
    (void)scales;
    if (sg_has_rows) {
      const ulong sb_tile_n =
          ulong(tile.x) * ulong(num_sb) * 64ul + ulong(n_run_local);
      const device float2* cb_u =
          reinterpret_cast<const device float2*>(biases) + sb_tile_n;

      constexpr auto desc_set = matmul2d_descriptor(
          32,
          32,
          32,
          false,
          true,
          false,
          matmul2d_descriptor::mode::multiply);
      constexpr auto desc_acc = matmul2d_descriptor(
          32,
          32,
          32,
          false,
          true,
          false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc_set, execution_simdgroup> op_set;
      matmul2d<desc_acc, execution_simdgroup> op_acc;

      auto ct_a = op_set.template get_left_input_cooperative_tensor<
          int8_t,
          int8_t,
          int32_t>();
      auto ct_b = op_set.template get_right_input_cooperative_tensor<
          int8_t,
          int8_t,
          int32_t>();
      auto acc = op_set.template get_destination_cooperative_tensor<
          decltype(ct_a),
          decltype(ct_b),
          int32_t>();

      const device uint32_t* w_base =
          w + (ulong(tile.x) * ulong(units) * 64ul + ulong(n_lane)) * 4ul +
          ulong(cx);
      const device int8_t* x_base =
          xq + ulong(m_base) * ulong(K) + ulong(cx) * 4ul;
      const uint x_s8 = uint(K) << 3u;
      const uint x_s16 = uint(K) << 4u;

      auto load_a = [&](ulong g32) __attribute__((always_inline)) {
        const device int8_t* xp0 = x_base + g32 * 32ul;
        const device int8_t* xp1 = xp0 + ulong(x_s16);
        const char4 a00 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0));
        const char4 a01 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8));
        const char4 a02 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + 16u));
        const char4 a03 = as_type<char4>(
            *reinterpret_cast<const device uint*>(xp0 + x_s8 + 16u));
        const char4 a10 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1));
        const char4 a11 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8));
        const char4 a12 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + 16u));
        const char4 a13 = as_type<char4>(
            *reinterpret_cast<const device uint*>(xp1 + x_s8 + 16u));
        ct_a[0] = a00.x;
        ct_a[1] = a00.y;
        ct_a[2] = a00.z;
        ct_a[3] = a00.w;
        ct_a[4] = a01.x;
        ct_a[5] = a01.y;
        ct_a[6] = a01.z;
        ct_a[7] = a01.w;
        ct_a[8] = a02.x;
        ct_a[9] = a02.y;
        ct_a[10] = a02.z;
        ct_a[11] = a02.w;
        ct_a[12] = a03.x;
        ct_a[13] = a03.y;
        ct_a[14] = a03.z;
        ct_a[15] = a03.w;
        ct_a[16] = a10.x;
        ct_a[17] = a10.y;
        ct_a[18] = a10.z;
        ct_a[19] = a10.w;
        ct_a[20] = a11.x;
        ct_a[21] = a11.y;
        ct_a[22] = a11.z;
        ct_a[23] = a11.w;
        ct_a[24] = a12.x;
        ct_a[25] = a12.y;
        ct_a[26] = a12.z;
        ct_a[27] = a12.w;
        ct_a[28] = a13.x;
        ct_a[29] = a13.y;
        ct_a[30] = a13.z;
        ct_a[31] = a13.w;
      };
      auto unpack_b = [&](uint v0, uint v1, uint v2, uint v3)
          __attribute__((always_inline)) {
        const uint ws[4] = {v0, v1, v2, v3};
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const uint v = ws[q];
          const char4 ev = as_type<char4>(v & 0x0F0F0F0Fu);
          const char4 od = as_type<char4>((v >> 4u) & 0x0F0F0F0Fu);
          const uint base = q * 4u;
          ct_b[base + 0u] = ev.x;
          ct_b[base + 1u] = ev.y;
          ct_b[base + 2u] = ev.z;
          ct_b[base + 3u] = ev.w;
          ct_b[16u + base + 0u] = od.x;
          ct_b[16u + base + 1u] = od.y;
          ct_b[16u + base + 2u] = od.z;
          ct_b[16u + base + 3u] = od.w;
        }
      };

      for (uint sb = 0u; sb < num_sb; ++sb) {
        const device float2* bm = cb_u + ulong(sb) * 64ul;
        const float4 s0 = float4(bm[0].x, bm[1].x, bm[2].x, bm[3].x);
        const float4 s1 = float4(bm[16].x, bm[17].x, bm[18].x, bm[19].x);

#pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
          const uint g64 = sb * 4u + g;
          const uint g32 = g64 * 2u;
          const device uint32_t* w_u0 = w_base + ulong(g32) * 256ul;
          const device uint32_t* w_u1 = w_u0 + 256ul;
          const uint v00 = w_u0[0];
          const uint v01 = w_u0[32];
          const uint v02 = w_u0[64];
          const uint v03 = w_u0[96];
          const uint v10 = w_u1[0];
          const uint v11 = w_u1[32];
          const uint v12 = w_u1[64];
          const uint v13 = w_u1[96];
          const device float* xsg =
              x_sa + ulong(g64) * ulong(M_pad) + ulong(m_base);

          unpack_b(v00, v01, v02, v03);
          load_a(ulong(g32));
          op_set.run(ct_a, ct_b, acc);

          const float sa00 = xsg[0];
          const float sa01 = xsg[8];
          const float sa10 = xsg[16];
          const float sa11 = xsg[24];
          unpack_b(v10, v11, v12, v13);
          load_a(ulong(g32 + 1u));
          op_acc.run(ct_a, ct_b, acc);

          cf00 = fma(
              sa00 * s0,
              float4(
                  float(acc[0]), float(acc[1]), float(acc[2]), float(acc[3])),
              cf00);
          cf01 = fma(
              sa01 * s0,
              float4(
                  float(acc[4]), float(acc[5]), float(acc[6]), float(acc[7])),
              cf01);
          cf02 = fma(
              sa00 * s1,
              float4(
                  float(acc[8]), float(acc[9]), float(acc[10]), float(acc[11])),
              cf02);
          cf03 = fma(
              sa01 * s1,
              float4(
                  float(acc[12]),
                  float(acc[13]),
                  float(acc[14]),
                  float(acc[15])),
              cf03);
          cf10 = fma(
              sa10 * s0,
              float4(
                  float(acc[16]),
                  float(acc[17]),
                  float(acc[18]),
                  float(acc[19])),
              cf10);
          cf11 = fma(
              sa11 * s0,
              float4(
                  float(acc[20]),
                  float(acc[21]),
                  float(acc[22]),
                  float(acc[23])),
              cf11);
          cf12 = fma(
              sa10 * s1,
              float4(
                  float(acc[24]),
                  float(acc[25]),
                  float(acc[26]),
                  float(acc[27])),
              cf12);
          cf13 = fma(
              sa11 * s1,
              float4(
                  float(acc[28]),
                  float(acc[29]),
                  float(acc[30]),
                  float(acc[31])),
              cf13);
        }

        // Fold the m-term ONCE per 256-element super-block after `g = 0..3`:
        // zero `m0, m1` and zero `ysum` address registers live across `g`, and
        // preserves bit-exact per-superblock affine cancellation across K.
        const float4 m0 =
            float4(bm[0].y, bm[1].y, bm[2].y, bm[3].y) * 4096.0f;
        const float4 m1 =
            float4(bm[16].y, bm[17].y, bm[18].y, bm[19].y) * 4096.0f;
        const uint y_col = sb * 8u + cx * 2u;
        auto shuf_sum = [&](uint row) __attribute__((always_inline)) {
          const float2 v2 = *reinterpret_cast<const device float2*>(
              x_ysum + ulong(row) * ulong(u_pad) + ulong(y_col));
          float s = v2.x + v2.y;
          s += simd_shuffle_xor(s, ushort(1));
          s += simd_shuffle_xor(s, ushort(8));
          return s;
        };
        const float ys00 = shuf_sum(m_base + 0u);
        const float ys01 = shuf_sum(m_base + 8u);
        const float ys10 = shuf_sum(m_base + 16u);
        const float ys11 = shuf_sum(m_base + 24u);
        cf00 = fma(m0, float4(ys00), cf00);
        cf01 = fma(m0, float4(ys01), cf01);
        cf02 = fma(m1, float4(ys00), cf02);
        cf03 = fma(m1, float4(ys01), cf03);
        cf10 = fma(m0, float4(ys10), cf10);
        cf11 = fma(m0, float4(ys11), cf11);
        cf12 = fma(m1, float4(ys10), cf12);
        cf13 = fma(m1, float4(ys11), cf13);
      }
    }
  } else {
    // General non-uniform Q4_K: all 4 SGs cooperate on `raw_tg` (8192 B).
    const uint lid = uint(sg) * 32u + uint(lane);
    const uint t_col = lid & 63u;
    const uint t_half = lid >> 6u;
    const ulong sb_tile_base =
        ulong(tile.x) * ulong(num_sb) * 64ul + ulong(t_col);
    const device half2* cb_h = reinterpret_cast<const device half2*>(biases);

    // ---------------- PASS 1: Pure INT8 dot product -------------------------
    {
      threadgroup float (*tg_s)[8][64] =
          reinterpret_cast<threadgroup float (*)[8][64]>(raw_tg);
      constexpr auto desc_set = matmul2d_descriptor(
          32,
          32,
          32,
          false,
          true,
          false,
          matmul2d_descriptor::mode::multiply);
      matmul2d<desc_set, execution_simdgroup> op_set;
      auto ct_a = op_set.template get_left_input_cooperative_tensor<
          int8_t,
          int8_t,
          int32_t>();
      auto ct_b = op_set.template get_right_input_cooperative_tensor<
          int8_t,
          int8_t,
          int32_t>();
      auto acc = op_set.template get_destination_cooperative_tensor<
          decltype(ct_a),
          decltype(ct_b),
          int32_t>();

      const device uint32_t* w_base =
          w + (ulong(tile.x) * ulong(units) * 64ul + ulong(n_lane)) * 4ul +
          ulong(cx);
      const uint safe_m_base = sg_has_rows ? m_base : 0u;
      const device int8_t* x_base =
          xq + ulong(safe_m_base) * ulong(K) + ulong(cx) * 4ul;
      const uint x_s8 = uint(K) << 3u;
      const uint x_s16 = uint(K) << 4u;

      auto load_a = [&](ulong g32) __attribute__((always_inline)) {
        const device int8_t* xp0 = x_base + g32 * 32ul;
        const device int8_t* xp1 = xp0 + ulong(x_s16);
        const char4 a00 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0));
        const char4 a01 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + x_s8));
        const char4 a02 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp0 + 16u));
        const char4 a03 = as_type<char4>(
            *reinterpret_cast<const device uint*>(xp0 + x_s8 + 16u));
        const char4 a10 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1));
        const char4 a11 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + x_s8));
        const char4 a12 =
            as_type<char4>(*reinterpret_cast<const device uint*>(xp1 + 16u));
        const char4 a13 = as_type<char4>(
            *reinterpret_cast<const device uint*>(xp1 + x_s8 + 16u));
        ct_a[0] = a00.x;
        ct_a[1] = a00.y;
        ct_a[2] = a00.z;
        ct_a[3] = a00.w;
        ct_a[4] = a01.x;
        ct_a[5] = a01.y;
        ct_a[6] = a01.z;
        ct_a[7] = a01.w;
        ct_a[8] = a02.x;
        ct_a[9] = a02.y;
        ct_a[10] = a02.z;
        ct_a[11] = a02.w;
        ct_a[12] = a03.x;
        ct_a[13] = a03.y;
        ct_a[14] = a03.z;
        ct_a[15] = a03.w;
        ct_a[16] = a10.x;
        ct_a[17] = a10.y;
        ct_a[18] = a10.z;
        ct_a[19] = a10.w;
        ct_a[20] = a11.x;
        ct_a[21] = a11.y;
        ct_a[22] = a11.z;
        ct_a[23] = a11.w;
        ct_a[24] = a12.x;
        ct_a[25] = a12.y;
        ct_a[26] = a12.z;
        ct_a[27] = a12.w;
        ct_a[28] = a13.x;
        ct_a[29] = a13.y;
        ct_a[30] = a13.z;
        ct_a[31] = a13.w;
      };
      auto unpack_b = [&](uint v0, uint v1, uint v2, uint v3)
          __attribute__((always_inline)) {
        const uint ws[4] = {v0, v1, v2, v3};
#pragma unroll
        for (uint q = 0u; q < 4u; ++q) {
          const uint v = ws[q];
          const char4 ev = as_type<char4>(v & 0x0F0F0F0Fu);
          const char4 od = as_type<char4>((v >> 4u) & 0x0F0F0F0Fu);
          const uint base = q * 4u;
          ct_b[base + 0u] = ev.x;
          ct_b[base + 1u] = ev.y;
          ct_b[base + 2u] = ev.z;
          ct_b[base + 3u] = ev.w;
          ct_b[16u + base + 0u] = od.x;
          ct_b[16u + base + 1u] = od.y;
          ct_b[16u + base + 2u] = od.z;
          ct_b[16u + base + 3u] = od.w;
        }
      };

      for (uint sb = 0u; sb < num_sb; ++sb) {
        const uint buf = sb & 1u;
        const ulong col_sb = sb_tile_base + ulong(sb) * 64ul;
        const float d_col = float(cb_h[col_sb].x);
        const uint2 sc2 = *reinterpret_cast<const device uint2*>(
            scales + col_sb * 16ul + ulong(t_half) * 8ul);
        const uchar4 b0 = as_type<uchar4>(sc2.x);
        const uchar4 b1 = as_type<uchar4>(sc2.y);
        const uint u0 = t_half * 4u;
        tg_s[buf][u0 + 0u][t_col] = d_col * float(b0.x);
        tg_s[buf][u0 + 1u][t_col] = d_col * float(b0.z);
        tg_s[buf][u0 + 2u][t_col] = d_col * float(b1.x);
        tg_s[buf][u0 + 3u][t_col] = d_col * float(b1.z);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_has_rows) {
#pragma unroll
          for (uint g = 0u; g < 4u; ++g) {
            const uint g64 = sb * 4u + g;
            const device float* xsg =
                x_sa + ulong(g64) * ulong(M_pad) + ulong(m_base);
            const float sa00 = xsg[0];
            const float sa01 = xsg[8];
            const float sa10 = xsg[16];
            const float sa11 = xsg[24];
            const uint u = g * 2u;
            const uint g32 = g64 * 2u;
            const device uint32_t* w_u0 = w_base + ulong(g32) * 256ul;
            const device uint32_t* w_u1 = w_u0 + 256ul;
            const uint v00 = w_u0[0];
            const uint v01 = w_u0[32];
            const uint v02 = w_u0[64];
            const uint v03 = w_u0[96];
            const uint v10 = w_u1[0];
            const uint v11 = w_u1[32];
            const uint v12 = w_u1[64];
            const uint v13 = w_u1[96];

            unpack_b(v00, v01, v02, v03);
            load_a(ulong(g32));
            op_set.run(ct_a, ct_b, acc);
            {
              const float4 s0 = *reinterpret_cast<const threadgroup float4*>(
                  &tg_s[buf][u][n_run_local]);
              const float4 s1 = *reinterpret_cast<const threadgroup float4*>(
                  &tg_s[buf][u][n_run_local + 16u]);
              cf00 = fma(
                  sa00 * s0,
                  float4(
                      float(acc[0]),
                      float(acc[1]),
                      float(acc[2]),
                      float(acc[3])),
                  cf00);
              cf01 = fma(
                  sa01 * s0,
                  float4(
                      float(acc[4]),
                      float(acc[5]),
                      float(acc[6]),
                      float(acc[7])),
                  cf01);
              cf02 = fma(
                  sa00 * s1,
                  float4(
                      float(acc[8]),
                      float(acc[9]),
                      float(acc[10]),
                      float(acc[11])),
                  cf02);
              cf03 = fma(
                  sa01 * s1,
                  float4(
                      float(acc[12]),
                      float(acc[13]),
                      float(acc[14]),
                      float(acc[15])),
                  cf03);
              cf10 = fma(
                  sa10 * s0,
                  float4(
                      float(acc[16]),
                      float(acc[17]),
                      float(acc[18]),
                      float(acc[19])),
                  cf10);
              cf11 = fma(
                  sa11 * s0,
                  float4(
                      float(acc[20]),
                      float(acc[21]),
                      float(acc[22]),
                      float(acc[23])),
                  cf11);
              cf12 = fma(
                  sa10 * s1,
                  float4(
                      float(acc[24]),
                      float(acc[25]),
                      float(acc[26]),
                      float(acc[27])),
                  cf12);
              cf13 = fma(
                  sa11 * s1,
                  float4(
                      float(acc[28]),
                      float(acc[29]),
                      float(acc[30]),
                      float(acc[31])),
                  cf13);
            }

            unpack_b(v10, v11, v12, v13);
            load_a(ulong(g32 + 1u));
            op_set.run(ct_a, ct_b, acc);
            {
              const float4 s0 = *reinterpret_cast<const threadgroup float4*>(
                  &tg_s[buf][u + 1u][n_run_local]);
              const float4 s1 = *reinterpret_cast<const threadgroup float4*>(
                  &tg_s[buf][u + 1u][n_run_local + 16u]);
              cf00 = fma(
                  sa00 * s0,
                  float4(
                      float(acc[0]),
                      float(acc[1]),
                      float(acc[2]),
                      float(acc[3])),
                  cf00);
              cf01 = fma(
                  sa01 * s0,
                  float4(
                      float(acc[4]),
                      float(acc[5]),
                      float(acc[6]),
                      float(acc[7])),
                  cf01);
              cf02 = fma(
                  sa00 * s1,
                  float4(
                      float(acc[8]),
                      float(acc[9]),
                      float(acc[10]),
                      float(acc[11])),
                  cf02);
              cf03 = fma(
                  sa01 * s1,
                  float4(
                      float(acc[12]),
                      float(acc[13]),
                      float(acc[14]),
                      float(acc[15])),
                  cf03);
              cf10 = fma(
                  sa10 * s0,
                  float4(
                      float(acc[16]),
                      float(acc[17]),
                      float(acc[18]),
                      float(acc[19])),
                  cf10);
              cf11 = fma(
                  sa11 * s0,
                  float4(
                      float(acc[20]),
                      float(acc[21]),
                      float(acc[22]),
                      float(acc[23])),
                  cf11);
              cf12 = fma(
                  sa10 * s1,
                  float4(
                      float(acc[24]),
                      float(acc[25]),
                      float(acc[26]),
                      float(acc[27])),
                  cf12);
              cf13 = fma(
                  sa11 * s1,
                  float4(
                      float(acc[28]),
                      float(acc[29]),
                      float(acc[30]),
                      float(acc[31])),
                  cf13);
            }
          }
        }
      }
    }

    // ---------------- PASS 2: Exact FP32 NAX m-term (cf + m_acc) ------------
    // Keeping `m_acc` in its own zero-initialized accumulator matches Pass 1's
    // FP32 accumulation trajectory so exact affine cancellation holds across K.
    {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup float (*tg_mb)[64][16] =
          reinterpret_cast<threadgroup float (*)[64][16]>(raw_tg);
      constexpr auto desc_m = matmul2d_descriptor(
          32,
          32,
          16,
          false,
          true,
          false,
          matmul2d_descriptor::mode::multiply_accumulate);
      matmul2d<desc_m, execution_simdgroups<1>> op_m;
      const uint safe_row_base = sg_has_rows ? row_base : 0u;
      auto tA_m = tensor(
          const_cast<device float*>(x_ysum + ulong(safe_row_base) * ulong(u_pad)),
          dextents<int, 2>{int(u_pad), 32},
          array<int, 2>{1, int(u_pad)});
      tensor<threadgroup float, extents<int, 16, 32>, tensor_inline> tB_m0(
          &tg_mb[0][col_local][0], extents<int, 16, 32>(), array<int, 2>{1, 16});
      tensor<threadgroup float, extents<int, 16, 32>, tensor_inline> tB_m1(
          &tg_mb[1][col_local][0], extents<int, 16, 32>(), array<int, 2>{1, 16});
      auto a_m0 = tA_m.template slice<16, 32>(0, 0);
      auto m_acc = op_m.template get_destination_cooperative_tensor<
          decltype(a_m0),
          decltype(tB_m0),
          float>();
#pragma unroll
      for (ushort i = 0; i < m_acc.get_capacity(); ++i) {
        m_acc[i] = 0.0f;
      }

      const uint num_m_steps = (num_sb + 1u) / 2u;
      for (uint ms = 0u; ms < num_m_steps; ++ms) {
        const uint buf = ms & 1u;
        const uint sb_idx = ms * 2u + t_half;
        threadgroup float* dst = &tg_mb[buf][t_col][t_half * 8u];
        if (sb_idx < num_sb) {
          const ulong col_sb = sb_tile_base + ulong(sb_idx) * 64ul;
          const float m_col = -(float(cb_h[col_sb].y) * 4096.0f);
          const uint4 sc4 =
              *reinterpret_cast<const device uint4*>(scales + col_sb * 16ul);
#pragma unroll
          for (uint p = 0u; p < 4u; ++p) {
            const uchar4 b = as_type<uchar4>(sc4[p]);
            dst[2u * p + 0u] = m_col * float(b.y);
            dst[2u * p + 1u] = m_col * float(b.w);
          }
        } else {
#pragma unroll
          for (uint p = 0u; p < 8u; ++p) {
            dst[p] = 0.0f;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_has_rows) {
          auto a_sl = tA_m.template slice<16, 32>(int(ms * 16u), 0);
          if (buf == 0u) {
            op_m.run(a_sl, tB_m0, m_acc);
          } else {
            op_m.run(a_sl, tB_m1, m_acc);
          }
        }
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg_has_rows) {
        // Each SG uses its own disjoint 16x32 float slice (2048 B x 4 = 8192 B).
        threadgroup float* sg_buf =
            reinterpret_cast<threadgroup float*>(raw_tg) + uint(sg) * 512u;
#pragma unroll
        for (uint half_i = 0u; half_i < 2u; ++half_i) {
          if (half_i > 0u) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
          }
#pragma unroll
          for (ushort i = 0; i < m_acc.get_capacity(); ++i) {
            if (!m_acc.is_valid_element(i)) {
              continue;
            }
            const auto idx = m_acc.get_multidimensional_index(i);
            const uint r = uint(idx[1]);
            if ((r >> 4u) == half_i) {
              sg_buf[(r & 15u) * 32u + uint(idx[0])] = float(m_acc[i]);
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
          const uint r0 = uint(coord.y);
          const uint r1 = r0 + 8u;
          const uint c0 = uint(coord.x);
          const float4 m00 = *reinterpret_cast<const threadgroup float4*>(
              sg_buf + r0 * 32u + c0);
          const float4 m01 = *reinterpret_cast<const threadgroup float4*>(
              sg_buf + r1 * 32u + c0);
          const float4 m02 = *reinterpret_cast<const threadgroup float4*>(
              sg_buf + r0 * 32u + c0 + 16u);
          const float4 m03 = *reinterpret_cast<const threadgroup float4*>(
              sg_buf + r1 * 32u + c0 + 16u);
          if (half_i == 0u) {
            cf00 += m00;
            cf01 += m01;
            cf02 += m02;
            cf03 += m03;
          } else {
            cf10 += m00;
            cf11 += m01;
            cf12 += m02;
            cf13 += m03;
          }
        }
      }
    }
  }

  if constexpr (!EmitInt8) {
    (void)out_xq;
    (void)out_x_sa;
    (void)out_x_ysum;
    if (!sg_has_rows) {
      return;
    }
    auto store4 = [&](uint m, uint h, float4 v) __attribute__((always_inline)) {
      if (m < uint(M)) {
        const ulong o0 = ulong(m) * ulong(N) + ulong(n_run) + ulong(h) * 16ul;
        store_bf16_quad<epilogue>(y, aux, o0, v.x, v.y, v.z, v.w);
      }
    };
    store4(m_base + 0u, 0u, cf00);
    store4(m_base + 8u, 0u, cf01);
    store4(m_base + 0u, 1u, cf02);
    store4(m_base + 8u, 1u, cf03);
    store4(m_base + 16u, 0u, cf10);
    store4(m_base + 24u, 0u, cf11);
    store4(m_base + 16u, 1u, cf12);
    store4(m_base + 24u, 1u, cf13);
    return;
  }

  // EmitInt8 == true: compute BF16 SwiGLU in-place into `cf00..cf13`, reduce
  // 32-column half amax into `tg_amax[sg_m][sg_n][local_r]`, and emit Even/Odd
  // `(out_xq, out_x_sa, out_x_ysum)` matching `kquant_quantize_prefill_int8`
  // bit-for-bit.
  if constexpr (EmitInt8) {
    (void)y;
    if constexpr (!IsUniform) {
      // Wait for all SGs to finish reading `tg_s` before reusing `raw_tg`.
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup float (*tg_amax)[2][32] =
        reinterpret_cast<threadgroup float (*)[2][32]>(raw_tg);

    if (sg_has_rows) {
      auto swiglu_row = [&](uint local_r, thread float4& v0, thread float4& v1)
          __attribute__((always_inline)) {
        const uint m = row_base + local_r;
        float rmax = 0.0f;
        uint rnf = 0u;
        if (m < uint(M)) {
          const ulong o0 = ulong(m) * ulong(N) + ulong(n_run);
          const bfloat4 g0 = *reinterpret_cast<const device bfloat4*>(aux + o0);
          const bfloat4 g1 =
              *reinterpret_cast<const device bfloat4*>(aux + o0 + 16ul);
          const bfloat4 bv0 = bfloat4(
              kq_bf16_swiglu(g0.x, bfloat(v0.x)),
              kq_bf16_swiglu(g0.y, bfloat(v0.y)),
              kq_bf16_swiglu(g0.z, bfloat(v0.z)),
              kq_bf16_swiglu(g0.w, bfloat(v0.w)));
          const bfloat4 bv1 = bfloat4(
              kq_bf16_swiglu(g1.x, bfloat(v1.x)),
              kq_bf16_swiglu(g1.y, bfloat(v1.y)),
              kq_bf16_swiglu(g1.z, bfloat(v1.z)),
              kq_bf16_swiglu(g1.w, bfloat(v1.w)));
          const ushort4 u0 = as_type<ushort4>(bv0);
          const ushort4 u1 = as_type<ushort4>(bv1);
          const bool4 nf0 = (u0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
          const bool4 nf1 = (u1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
          rnf = uint(any(nf0) || any(nf1));
          const float4 f0 = float4(bv0);
          const float4 f1 = float4(bv1);
          const float4 a0 = select(fabs(f0), float4(0.0f), nf0);
          const float4 a1 = select(fabs(f1), float4(0.0f), nf1);
          const float4 am = max(a0, a1);
          rmax = max(max(am.x, am.y), max(am.z, am.w));
          v0 = f0;
          v1 = f1;
        }
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(1)));
        rmax = max(rmax, simd_shuffle_xor(rmax, ushort(8)));
        rnf |= simd_shuffle_xor(rnf, ushort(1));
        rnf |= simd_shuffle_xor(rnf, ushort(8));
        if (coord.x == 0u) {
          tg_amax[sg_m][sg_n][local_r] = (rnf != 0u) ? -1.0f : rmax;
        }
      };

      swiglu_row(uint(coord.y) + 0u, cf00, cf02);
      swiglu_row(uint(coord.y) + 8u, cf01, cf03);
      swiglu_row(uint(coord.y) + 16u, cf10, cf12);
      swiglu_row(uint(coord.y) + 24u, cf11, cf13);
    }

    // All 4 SGs reach this barrier unconditionally (no deadlock on M-tail).
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg_has_rows) {
      return;
    }

    const uint out_M_pad = ((uint(M) + 31u) / 32u) * 32u;
    const uint units_out = uint(N) / 32u;
    const uint u_pad_out = ((units_out + 15u) / 16u) * 16u;
    const uint tail_cols = u_pad_out - units_out;
    const bool zero_tail_cols =
        (tail_cols > 0u) && (tile.x == col_tiles - 1u) && (sg_n == 1u);

    // Even/Odd permuted slot offsets within `sg_n`'s 32-element half:
    //   cx=0 (even, chunk 0/2) -> (0, 8),   cx=1 (odd, chunk 0/2) -> (16, 24),
    //   cx=2 (even, chunk 1/3) -> (4, 12),  cx=3 (odd, chunk 1/3) -> (20, 28).
    const bool is_odd_cx = (cx & 1u) != 0u;
    const uint slot_eb0 = ((cx & 1u) << 4u) | ((cx & 2u) << 1u);
    const uint slot_eb1 = slot_eb0 + 8u;
    const uint half_col_base = tile.x * kI8BN + sg_n * 32u;
    const uint u_out = tile.x * 2u + sg_n;

    device uint* sa_out = reinterpret_cast<device uint*>(out_x_sa) +
        ulong(tile.x) * ulong(out_M_pad);
    device uint* ysum_u32 = reinterpret_cast<device uint*>(out_x_ysum);

    auto emit_row = [&](uint local_r, float4 v0, float4 v1)
        __attribute__((always_inline)) {
      const uint m = row_base + local_r;
      const ulong xq_half = ulong(m) * ulong(N) + ulong(half_col_base);
      const ulong ysum_row = ulong(m) * ulong(u_pad_out);

      if (zero_tail_cols) {
        for (uint tc = cx; tc < tail_cols; tc += 4u) {
          ysum_u32[ysum_row + ulong(units_out + tc)] = 0u;
        }
      }

      if (m >= uint(M)) {
        *reinterpret_cast<device char4*>(out_xq + xq_half + ulong(slot_eb0)) =
            char4(0);
        *reinterpret_cast<device char4*>(out_xq + xq_half + ulong(slot_eb1)) =
            char4(0);
        if (sg_n == 0u && coord.x == 0u) {
          sa_out[m] = 0u;
        }
        if (coord.x == 0u) {
          ysum_u32[ysum_row + ulong(u_out)] = 0u;
        }
        return;
      }

      const float my = tg_amax[sg_m][sg_n][local_r];
      const float peer = tg_amax[sg_m][sg_n ^ 1u][local_r];
      const bool full_nf = (my < 0.0f) || (peer < 0.0f);
      const float amax = full_nf ? 0.0f : max(my, peer);
      const bool coded = (!full_nf) && (amax > 0x1p-100f);
      const float scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
      const float inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;

      const char4 q0 = coded
          ? char4(
                int8_t(int(clamp(rint(v0.x * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v0.y * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v0.z * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v0.w * inv), -127.0f, 127.0f))))
          : char4(0);
      const char4 q1 = coded
          ? char4(
                int8_t(int(clamp(rint(v1.x * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v1.y * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v1.z * inv), -127.0f, 127.0f))),
                int8_t(int(clamp(rint(v1.w * inv), -127.0f, 127.0f))))
          : char4(0);

      // Pair `cx` (even: elems 0..3) and `cx ^ 1` (odd: elems 4..7) via
      // `lane ^ 1` (identical `coord.y` / row `m`) to emit Even `{0,2,4,6}`
      // at `c*4` and Odd `{1,3,5,7}` at `16 + c*4`.
      const char4 p0 =
          as_type<char4>(simd_shuffle_xor(as_type<uint>(q0), ushort(1)));
      const char4 p1 =
          as_type<char4>(simd_shuffle_xor(as_type<uint>(q1), ushort(1)));
      const char4 eo0 = is_odd_cx ? char4(p0.y, p0.w, q0.y, q0.w)
                                  : char4(q0.x, q0.z, p0.x, p0.z);
      const char4 eo1 = is_odd_cx ? char4(p1.y, p1.w, q1.y, q1.w)
                                  : char4(q1.x, q1.z, p1.x, p1.z);

      *reinterpret_cast<device char4*>(out_xq + xq_half + ulong(slot_eb0)) =
          eo0;
      *reinterpret_cast<device char4*>(out_xq + xq_half + ulong(slot_eb1)) =
          eo1;

      int s32 = (int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)) +
          (int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w));
      s32 += simd_shuffle_xor(s32, ushort(1));
      s32 += simd_shuffle_xor(s32, ushort(8));

      if (sg_n == 0u && coord.x == 0u) {
        sa_out[m] = full_nf ? 0x7fc00000u : as_type<uint>(scale);
      }
      if (coord.x == 0u) {
        const float scale_lo = scale * 0x1p-12f;
        ysum_u32[ysum_row + ulong(u_out)] = full_nf
            ? 0x7fc00000u
            : as_type<uint>(scale_lo * float(s32));
      }
    };

    emit_row(uint(coord.y) + 0u, cf00, cf02);
    emit_row(uint(coord.y) + 8u, cf01, cf03);
    emit_row(uint(coord.y) + 16u, cf10, cf12);
    emit_row(uint(coord.y) + 24u, cf11, cf13);
  }
}

} // namespace kq_prefill_i8

// Vectorized per-64-element symmetric INT8 activation quantizer for Tiled64
// NAX prefill.
// Grid: (K / 256, M_pad / 8, 1), Threadgroup: (32, 4, 1) = 4 simdgroups.
// Each simdgroup splits its 32 lanes into 4 rows x 8 lanes (`half32` x `c`):
//   - 1x 16-byte `uint4` load (8 bfloats) per lane, 2 iterations for 8 rows.
//   - 2x 4-byte `char4` stores in exact `slot = ((p & 4)<<2)|(c<<2)|(p & 3)`
//     order (`4*c` and `16 + 4*c` within each 32-element half).
//   - Bit-exact `x_sa` (`[K/64, M_pad]`) and `x_ysum` (`[M_pad, U_pad]`,
//     scaled by `2^-12`, `0x7fc00000u` on NaN/Inf, zero-padded on tail rows
//     and tail cols).
[[kernel, max_total_threads_per_threadgroup(128)]] void
kquant_quantize_prefill_int8(
    const device bfloat* x [[buffer(0)]],
    device int8_t* xq [[buffer(1)]],
    device float* x_sa [[buffer(2)]],
    device float* x_ysum [[buffer(3)]],
    const constant int& K [[buffer(4)]],
    const constant int& M [[buffer(5)]],
    const constant int& M_pad [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]]) {
  const uint g64 = group.x * 4u + simd_gid;
  const uint groups64 = uint(K) / 64u;
  const uint units = uint(K) / 32u;
  const uint u_pad = ((units + 15u) / 16u) * 16u;
  const uint m0 = group.y * 8u;

  const uint r_lane = simd_lid >> 3u; // 0..3: 4 rows in parallel per SG
  const uint lane8 = simd_lid & 7u;   // 0..7: 8 lanes cover 64 elements
  const uint half32 = lane8 >> 2u;    // 0 or 1: 32-element half
  const uint c = lane8 & 3u;          // 0..3: 8-element chunk in half32

  const ulong g_col = ulong(g64) * 64ul;
  const ulong half_off = ulong(half32) * 32ul;
  const uint u0 = g64 * 2u;
  const bool zero_tail_cols = (units < u_pad) && (g64 == groups64 - 1u);

  device uint* sa_out =
      reinterpret_cast<device uint*>(x_sa) + ulong(g64) * ulong(M_pad) + m0;
  device uint* ysum_u32 = reinterpret_cast<device uint*>(x_ysum);

#pragma unroll
  for (uint r_base = 0u; r_base < 8u; r_base += 4u) {
    const uint r = r_base + r_lane;
    const uint m = m0 + r;
    const ulong row_base = ulong(m) * ulong(K) + g_col;
    const ulong half_base = row_base + half_off;
    const ulong ysum_row = ulong(m) * ulong(u_pad);

    if (zero_tail_cols) {
      ysum_u32[ysum_row + ulong(units + lane8)] = 0u;
    }
    if (m >= uint(M)) {
      *reinterpret_cast<device char4*>(xq + half_base + ulong(c * 4u)) = char4(0);
      *reinterpret_cast<device char4*>(xq + half_base + ulong(16u + c * 4u)) =
          char4(0);
      if (lane8 == 0u) {
        sa_out[r] = 0u;
        ysum_u32[ysum_row + ulong(u0)] = 0u;
      }
      if (lane8 == 4u) {
        ysum_u32[ysum_row + ulong(u0 + 1u)] = 0u;
      }
      continue;
    }

    const uint4 raw = *reinterpret_cast<const device uint4*>(
        x + half_base + ulong(c * 8u));
    const bfloat4 b0 = as_type<bfloat4>(raw.xy);
    const bfloat4 b1 = as_type<bfloat4>(raw.zw);
    const ushort4 u_b0 = as_type<ushort4>(b0);
    const ushort4 u_b1 = as_type<ushort4>(b1);
    const bool4 nf0 = (u_b0 & ushort4(0x7f80u)) == ushort4(0x7f80u);
    const bool4 nf1 = (u_b1 & ushort4(0x7f80u)) == ushort4(0x7f80u);
    const float4 f0 = float4(b0);
    const float4 f1 = float4(b1);
    const float4 a0 = select(fabs(f0), float4(0.0f), nf0);
    const float4 a1 = select(fabs(f1), float4(0.0f), nf1);
    const float4 am = max(a0, a1);
    float ax = max(max(am.x, am.y), max(am.z, am.w));
    uint nf = uint(any(nf0) || any(nf1));

    // Reduce amax & NaN/Inf across the 8 lanes (bits 0..2 of simd_lid).
    ax = max(ax, simd_shuffle_xor(ax, ushort(1)));
    nf |= simd_shuffle_xor(nf, ushort(1));
    ax = max(ax, simd_shuffle_xor(ax, ushort(2)));
    nf |= simd_shuffle_xor(nf, ushort(2));
    ax = max(ax, simd_shuffle_xor(ax, ushort(4)));
    nf |= simd_shuffle_xor(nf, ushort(4));

    const bool any_nf = (nf != 0u);
    const bool coded = (!any_nf) && (ax > 0x1p-100f);
    const float scale = coded ? metal::precise::divide(ax, 127.0f) : 0.0f;
    const float inv = coded ? metal::precise::divide(127.0f, ax) : 0.0f;

    const char4 q0 = coded
        ? char4(
              int8_t(int(clamp(rint(f0.x * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f0.y * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f0.z * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f0.w * inv), -127.0f, 127.0f))))
        : char4(0);
    const char4 q1 = coded
        ? char4(
              int8_t(int(clamp(rint(f1.x * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f1.y * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f1.z * inv), -127.0f, 127.0f))),
              int8_t(int(clamp(rint(f1.w * inv), -127.0f, 127.0f))))
        : char4(0);

    *reinterpret_cast<device char4*>(xq + half_base + ulong(c * 4u)) =
        char4(q0.x, q0.z, q1.x, q1.z);
    *reinterpret_cast<device char4*>(xq + half_base + ulong(16u + c * 4u)) =
        char4(q0.y, q0.w, q1.y, q1.w);

    // Reduce sum32 across the 4 lanes of each 32-element half (bits 0..1).
    int s32 = (int(q0.x) + int(q0.y) + int(q0.z) + int(q0.w)) +
        (int(q1.x) + int(q1.y) + int(q1.z) + int(q1.w));
    s32 += simd_shuffle_xor(s32, ushort(1));
    s32 += simd_shuffle_xor(s32, ushort(2));

    if (lane8 == 0u) {
      const float scale_lo = scale * 0x1p-12f;
      sa_out[r] = any_nf ? 0x7fc00000u : as_type<uint>(scale);
      ysum_u32[ysum_row + ulong(u0)] =
          any_nf ? 0x7fc00000u : as_type<uint>(scale_lo * float(s32));
    }
    if (lane8 == 4u) {
      const float scale_lo = scale * 0x1p-12f;
      ysum_u32[ysum_row + ulong(u0 + 1u)] =
          any_nf ? 0x7fc00000u : as_type<uint>(scale_lo * float(s32));
    }
  }
}

// clang-format off
#define DEFINE_KQ_I8_IQ4_PLAIN(mode, IsNL) \
  kernel void mode##_qmm_t_nax_t64_i8_bf16( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device half* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    (void)x_ysum; \
    threadgroup uint4 raw_tg[4608 / 16]; \
    kq_prefill_i8::iq4_i8_impl<IsNL, kq_prefill::KQ_EP_NONE>( \
        w, scales, biases, xq, x_sa, y, nullptr, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_IQ4_EP(mode, ep_name, ep, IsNL) \
  kernel void mode##_qmm_t_nax_t64_i8_##ep_name##_bf16( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device half* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      const device bfloat* aux [[buffer(11)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    (void)x_ysum; \
    threadgroup uint4 raw_tg[4608 / 16]; \
    kq_prefill_i8::iq4_i8_impl<IsNL, ep>( \
        w, scales, biases, xq, x_sa, y, aux, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q45_PLAIN(mode, IsQ5K, TgBytes) \
  kernel void mode##_qmm_t_nax_t64_i8_bf16( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device half* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 raw_tg[(TgBytes) / 16]; \
    kq_prefill_i8::q45k_split_i8_impl<IsQ5K, kq_prefill::KQ_EP_NONE>( \
        w, scales, biases, xq, x_sa, x_ysum, y, nullptr, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q45_EP(mode, ep_name, ep, IsQ5K, TgBytes) \
  kernel void mode##_qmm_t_nax_t64_i8_##ep_name##_bf16( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device half* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      const device bfloat* aux [[buffer(11)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 raw_tg[(TgBytes) / 16]; \
    kq_prefill_i8::q45k_split_i8_impl<IsQ5K, ep>( \
        w, scales, biases, xq, x_sa, x_ysum, y, aux, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4K_BM64_PLAIN(Name) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 raw_tg[8192 / 16]; \
    kq_prefill_i8::q4k_i8_bm64_impl<false, kq_prefill::KQ_EP_NONE, false>( \
        w, scales, biases, xq, x_sa, x_ysum, y, nullptr, nullptr, nullptr, \
        nullptr, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4K_BM64_EP(Name, ep) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      const device bfloat* aux [[buffer(11)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 raw_tg[8192 / 16]; \
    kq_prefill_i8::q4k_i8_bm64_impl<false, ep, false>( \
        w, scales, biases, xq, x_sa, x_ysum, y, aux, nullptr, nullptr, \
        nullptr, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4K_BM64_SWIGLU_I8OUT(Name) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device int8_t* out_xq [[buffer(6)]], \
      device float* out_x_sa [[buffer(7)]], \
      device float* out_x_ysum [[buffer(8)]], \
      const constant int& K [[buffer(9)]], \
      const constant int& N [[buffer(10)]], \
      const constant int& M [[buffer(11)]], \
      const constant int& M_pad [[buffer(12)]], \
      const device bfloat* aux [[buffer(13)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup uint4 raw_tg[8192 / 16]; \
    kq_prefill_i8::q4k_i8_bm64_impl<false, kq_prefill::KQ_EP_SWIGLU, true>( \
        w, scales, biases, xq, x_sa, x_ysum, nullptr, aux, out_xq, out_x_sa, \
        out_x_ysum, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(raw_tg), group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4KU_BM64_PLAIN(Name) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    kq_prefill_i8::q4k_i8_bm64_impl<true, kq_prefill::KQ_EP_NONE, false>( \
        w, scales, biases, xq, x_sa, x_ysum, y, nullptr, nullptr, nullptr, \
        nullptr, K, N, M, M_pad, nullptr, group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4KU_BM64_EP(Name, ep) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device bfloat* y [[buffer(6)]], \
      const constant int& K [[buffer(7)]], \
      const constant int& N [[buffer(8)]], \
      const constant int& M [[buffer(9)]], \
      const constant int& M_pad [[buffer(10)]], \
      const device bfloat* aux [[buffer(11)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    kq_prefill_i8::q4k_i8_bm64_impl<true, ep, false>( \
        w, scales, biases, xq, x_sa, x_ysum, y, aux, nullptr, nullptr, \
        nullptr, K, N, M, M_pad, nullptr, group, lane, sg); \
  }

#define DEFINE_KQ_I8_Q4KU_BM64_SWIGLU_I8OUT(Name) \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name( \
      const device uint32_t* w [[buffer(0)]], \
      const device uint8_t* scales [[buffer(1)]], \
      const device void* biases [[buffer(2)]], \
      const device int8_t* xq [[buffer(3)]], \
      const device float* x_sa [[buffer(4)]], \
      const device float* x_ysum [[buffer(5)]], \
      device int8_t* out_xq [[buffer(6)]], \
      device float* out_x_sa [[buffer(7)]], \
      device float* out_x_ysum [[buffer(8)]], \
      const constant int& K [[buffer(9)]], \
      const constant int& N [[buffer(10)]], \
      const constant int& M [[buffer(11)]], \
      const constant int& M_pad [[buffer(12)]], \
      const device bfloat* aux [[buffer(13)]], \
      uint2 group [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], \
      ushort lane [[thread_index_in_simdgroup]]) { \
    threadgroup float tg_amax[2][2][32]; \
    kq_prefill_i8::q4k_i8_bm64_impl<true, kq_prefill::KQ_EP_SWIGLU, true>( \
        w, scales, biases, xq, x_sa, x_ysum, nullptr, aux, out_xq, out_x_sa, \
        out_x_ysum, K, N, M, M_pad, \
        reinterpret_cast<threadgroup uchar*>(tg_amax), group, lane, sg); \
  }

DEFINE_KQ_I8_IQ4_PLAIN(iq4xs, false)
DEFINE_KQ_I8_IQ4_EP(iq4xs, res,    kq_prefill::KQ_EP_RESIDUAL, false)
DEFINE_KQ_I8_IQ4_EP(iq4xs, swiglu, kq_prefill::KQ_EP_SWIGLU,   false)

DEFINE_KQ_I8_IQ4_PLAIN(iq4nl, true)
DEFINE_KQ_I8_IQ4_EP(iq4nl, res,    kq_prefill::KQ_EP_RESIDUAL, true)
DEFINE_KQ_I8_IQ4_EP(iq4nl, swiglu, kq_prefill::KQ_EP_SWIGLU,   true)

DEFINE_KQ_I8_Q4K_BM64_PLAIN(q4k_qmm_t_nax_t64_i8_bf16)
DEFINE_KQ_I8_Q4K_BM64_EP(q4k_qmm_t_nax_t64_i8_res_bf16, kq_prefill::KQ_EP_RESIDUAL)
DEFINE_KQ_I8_Q4K_BM64_EP(q4k_qmm_t_nax_t64_i8_swiglu_bf16, kq_prefill::KQ_EP_SWIGLU)
DEFINE_KQ_I8_Q4K_BM64_SWIGLU_I8OUT(q4k_qmm_t_nax_t64_i8_swiglu_i8out_bf16)

DEFINE_KQ_I8_Q4KU_BM64_PLAIN(q4k_qmm_t_nax_t64_i8_u_bf16)
DEFINE_KQ_I8_Q4KU_BM64_EP(q4k_qmm_t_nax_t64_i8_u_res_bf16, kq_prefill::KQ_EP_RESIDUAL)
DEFINE_KQ_I8_Q4KU_BM64_EP(q4k_qmm_t_nax_t64_i8_u_swiglu_bf16, kq_prefill::KQ_EP_SWIGLU)
DEFINE_KQ_I8_Q4KU_BM64_SWIGLU_I8OUT(q4k_qmm_t_nax_t64_i8_u_swiglu_i8out_bf16)

DEFINE_KQ_I8_Q45_PLAIN(q5k, true, 4096)
DEFINE_KQ_I8_Q45_EP(q5k, res,    kq_prefill::KQ_EP_RESIDUAL, true, 4096)
DEFINE_KQ_I8_Q45_EP(q5k, swiglu, kq_prefill::KQ_EP_SWIGLU,   true, 4096)
// clang-format on
