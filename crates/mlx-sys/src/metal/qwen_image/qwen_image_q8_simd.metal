// AOT Universal Non-NAX `simdgroup_matrix` BF16 Symmetric `Q8_0` GEMM (+ Optional SwiGLU)
// Compiled into `paged_attn.metallib` with `-x metal -O3 -mmacosx-version-min=<target>` (0 JIT).
// Standalone pure Metal (zero MLX headers); compatible with all Apple Silicon GPUs (M1-M5).
//
// Kernels:
//   - `qwen_image_21_q8_gemm_simd_bf16`:
//     Computes `out = x @ dequant(w_u32, scales)^T` in BF16 with FP32 accumulation.
//   - `qwen_image_21_q8_gemm_simd_swiglu_bf16`:
//     Computes `out = silu(gate) * (x @ dequant(w_u32, scales)^T)` in BF16 with FP32 accumulation.
//   - `qwen_image_21_q8_gemv_simd_bf16` / `qwen_image_21_q8_gemv_simd_swiglu_bf16`:
//     Zero-TG-memory, zero-barrier GEMV fast path for `1 <= M <= 4` (modulation / norm_out).
//
// Tile: BM=64, BN=64, BK=64 (+ exact 32-K tail for odd multiples of 32), 4 SGs = 128 threads
// (2x2 SG layout, 32x32 = 4x4 8x8 FP32 accumulators/SG).
// L2 tile swizzle: Walk-16 M-strip schedule (reuses each N-tile's weights across 16 M-tiles,
// halving DRAM weight reads at M=4096 while keeping `x` strips hot in L2).
// TG memory: `As[64][72]` BF16 (9 KiB) + `Bs[64][72]` BF16 (9 KiB) = 18 KiB (0-bank-conflict
// stride 72 = 144 B, reused as 4.5 KiB `C_tg[4][8][36]` float epilogue staging after K loop).

#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_stdlib>

using namespace metal;

// ============================================================================
// Parameter ABI (sizeof = 16 bytes; must match mlx_qwen_image_metal.cpp)
// ============================================================================

struct QwenImage21Q8GemmSimdParams {
  uint M;
  uint N;
  uint K;
  uint _pad0;
};

namespace {

constant constexpr uint kQ8SimdBM = 64u;
constant constexpr uint kQ8SimdBN = 64u;
constant constexpr uint kQ8SimdBK = 64u;
constant constexpr uint kQ8SimdPad = 72u; // 144 B/row: 16B aligned & 0-bank-conflict on 32-bank TG SRAM
constant constexpr uint kQ8SimdPlane = kQ8SimdBM * kQ8SimdPad; // 4608 bf16 (9,216 B)
constant constexpr uint kQ8SimdCStride = 36u; // 144 B/row: eliminates 4-way TG bank conflicts in epilogue
constant constexpr uint kQ8SimdWalk = 16u;

// Exact bijective Walk-W L2 tile schedule: W consecutive threadgroups process up to W M-tiles
// of the same N-tile without dropping boundary tiles.
template <uint Walk>
__attribute__((always_inline)) inline uint2 q8_simd_walk(uint2 tgid, uint2 tpg) {
  const uint at = tgid.y * tpg.x + tgid.x;
  const uint block = at / (Walk * tpg.x);
  const uint height = min(Walk, tpg.y - block * Walk);
  const uint i = at - block * Walk * tpg.x;
  return uint2(i / height, block * Walk + i % height);
}

__attribute__((always_inline)) inline float qwen_image_21_silu_f32(float x) {
  if (x >= 0.0f) {
    return x / (1.0f + metal::exp(-x));
  }
  const float ex = metal::exp(x);
  return (x * ex) / (1.0f + ex);
}

__attribute__((always_inline)) inline void q8_simd_dequant_store16(
    threadgroup uint4* w_dst,
    uint4 qw,
    float qs) {
  const bfloat4 w0 = bfloat4(float4(as_type<char4>(qw.x ^ 0x80808080u)) * qs);
  const bfloat4 w1 = bfloat4(float4(as_type<char4>(qw.y ^ 0x80808080u)) * qs);
  const bfloat4 w2 = bfloat4(float4(as_type<char4>(qw.z ^ 0x80808080u)) * qs);
  const bfloat4 w3 = bfloat4(float4(as_type<char4>(qw.w ^ 0x80808080u)) * qs);
  w_dst[0] = uint4(as_type<uint2>(w0), as_type<uint2>(w1));
  w_dst[1] = uint4(as_type<uint2>(w2), as_type<uint2>(w3));
}

template <uint kStep>
__attribute__((always_inline)) inline void q8_simd_mma(
    threadgroup const bfloat* As,
    threadgroup const bfloat* Bs,
    uint tm,
    uint tn,
    thread simdgroup_float8x8 (&acc)[4][4]) {
#pragma unroll
  for (uint kk = 0u; kk < kStep; kk += 8u) {
    simdgroup_bfloat8x8 ma[4];
#pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
      simdgroup_load(ma[mi], As + (tm + mi * 8u) * kQ8SimdPad + kk, kQ8SimdPad, ulong2(0), false);
    }
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
      simdgroup_bfloat8x8 mb;
      simdgroup_load(mb, Bs + (tn + ni * 8u) * kQ8SimdPad + kk, kQ8SimdPad, ulong2(0), true);
#pragma unroll
      for (uint mi = 0u; mi < 4u; ++mi) {
        simdgroup_multiply_accumulate(acc[mi][ni], ma[mi], mb, acc[mi][ni]);
      }
    }
  }
}

template <bool kSwiGlu>
__attribute__((always_inline)) inline void qwen_image_21_q8_gemm_simd_impl(
    const device bfloat* x,
    const device uint32_t* w_u32,
    const device half* scales,
    const device bfloat* gate,
    device bfloat* out,
    constant QwenImage21Q8GemmSimdParams& p,
    threadgroup bfloat* tg_mem,
    uint2 tgid,
    uint2 tpg,
    uint sg,
    uint lane) {
  if (p.M == 0u || p.N == 0u || p.K == 0u) {
    return;
  }

  const uint2 tile = q8_simd_walk<kQ8SimdWalk>(tgid, tpg);
  const uint col_base = tile.x * kQ8SimdBN;
  const uint row_base = tile.y * kQ8SimdBM;
  if (row_base >= p.M || col_base >= p.N) {
    return;
  }

  threadgroup bfloat* As = tg_mem;
  threadgroup bfloat* Bs = tg_mem + kQ8SimdPlane;

  const uint tid = sg * 32u + lane;
  const uint sg_m = sg >> 1u; // 0 or 1
  const uint sg_n = sg & 1u;  // 0 or 1
  const uint tm = sg_m * 32u;
  const uint tn = sg_n * 32u;

  simdgroup_float8x8 acc[4][4];
#pragma unroll
  for (uint mi = 0u; mi < 4u; ++mi) {
#pragma unroll
    for (uint ni = 0u; ni < 4u; ++ni) {
      acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  // Cooperative A loader: 128 threads x 4 uint4 = 64 x 64 bf16 (128 B = 1 cache line/row/step).
  const uint ar0 = tid >> 2u;       // 0..31
  const uint ac = (tid & 3u) * 8u;  // 0, 8, 16, 24

  // Cooperative B loader: 128 threads = 64 rows x 2 halves x 2 Q8 blocks (32 bytes/thread/step).
  const uint qr = tid >> 1u;    // 0..63
  const uint qhalf = tid & 1u;  // 0 or 1
  const ushort pair_base = ushort(lane & ~1u);

  const uint num_k64 = p.K >> 6u;
  const bool has_k32_tail = ((p.K & 32u) != 0u);
  const bool interior = (row_base + kQ8SimdBM <= p.M) && (col_base + kQ8SimdBN <= p.N);

  if (interior) {
    const device uint4* x4_row0 =
        reinterpret_cast<const device uint4*>(x + ulong(row_base + ar0) * ulong(p.K) + ulong(ac));
    const device uint4* x4_row1 = reinterpret_cast<const device uint4*>(
        x + ulong(row_base + ar0 + 32u) * ulong(p.K) + ulong(ac));
    const device uint4* w4_row =
        reinterpret_cast<const device uint4*>(w_u32) +
        ulong(col_base + qr) * ulong(p.K >> 4u) + ulong(qhalf);
    const device half* s_row = scales + ulong(col_base + qr) * ulong(p.K >> 5u);

    for (uint k_blk = 0u; k_blk < num_k64; ++k_blk) {
      if (k_blk > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac) = x4_row0[0];
      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac + 32u) = x4_row0[4];
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac) = x4_row1[0];
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac + 32u) = x4_row1[4];

      const uint4 qw0 = w4_row[0];
      const uint4 qw1 = w4_row[2];
      float qs0_src = 0.0f;
      float qs1_src = 0.0f;
      if (qhalf == 0u) {
        if (!has_k32_tail) {
          const half2 hs = *reinterpret_cast<const device half2*>(s_row);
          qs0_src = float(hs.x);
          qs1_src = float(hs.y);
        } else {
          qs0_src = float(s_row[0]);
          qs1_src = float(s_row[1]);
        }
      }
      const float qs0 = simd_shuffle(qs0_src, pair_base);
      const float qs1 = simd_shuffle(qs1_src, pair_base);

      x4_row0 += 8;
      x4_row1 += 8;
      w4_row += 4;
      s_row += 2;

      q8_simd_dequant_store16(
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + qhalf * 16u), qw0, qs0);
      q8_simd_dequant_store16(
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + 32u + qhalf * 16u), qw1, qs1);

      threadgroup_barrier(mem_flags::mem_threadgroup);
      q8_simd_mma<kQ8SimdBK>(As, Bs, tm, tn, acc);
    }

    if (has_k32_tail) {
      if (num_k64 > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac) = x4_row0[0];
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac) = x4_row1[0];
      const uint4 qw0 = w4_row[0];
      const float qs0 = simd_shuffle((qhalf == 0u) ? float(s_row[0]) : 0.0f, pair_base);
      q8_simd_dequant_store16(
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + qhalf * 16u), qw0, qs0);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      q8_simd_mma<32u>(As, Bs, tm, tn, acc);
    }
  } else {
    const uint m0 = row_base + ar0;
    const uint m1 = m0 + 32u;
    const bool m0_ok = (m0 < p.M);
    const bool m1_ok = (m1 < p.M);
    const device uint4* x4_row0 = reinterpret_cast<const device uint4*>(
        (m0_ok ? (x + ulong(m0) * ulong(p.K)) : x) + ulong(ac));
    const device uint4* x4_row1 = reinterpret_cast<const device uint4*>(
        (m1_ok ? (x + ulong(m1) * ulong(p.K)) : x) + ulong(ac));

    const uint n_row = col_base + qr;
    const bool n_ok = (n_row < p.N);
    const device uint4* w4_row =
        reinterpret_cast<const device uint4*>(w_u32) +
        ulong(n_ok ? n_row : 0u) * ulong(p.K >> 4u) + ulong(qhalf);
    const device half* s_row = scales + ulong(n_ok ? n_row : 0u) * ulong(p.K >> 5u);

    for (uint k_blk = 0u; k_blk < num_k64; ++k_blk) {
      if (k_blk > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }

      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac) =
          m0_ok ? x4_row0[0] : uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac + 32u) =
          m0_ok ? x4_row0[4] : uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac) =
          m1_ok ? x4_row1[0] : uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac + 32u) =
          m1_ok ? x4_row1[4] : uint4(0u);

      uint4 qw0 = uint4(0u);
      uint4 qw1 = uint4(0u);
      float qs0 = 0.0f;
      float qs1 = 0.0f;
      if (n_ok) {
        qw0 = w4_row[0];
        qw1 = w4_row[2];
        if (qhalf == 0u) {
          if (!has_k32_tail) {
            const half2 hs = *reinterpret_cast<const device half2*>(s_row);
            qs0 = float(hs.x);
            qs1 = float(hs.y);
          } else {
            qs0 = float(s_row[0]);
            qs1 = float(s_row[1]);
          }
        }
      }
      qs0 = simd_shuffle(qs0, pair_base);
      qs1 = simd_shuffle(qs1, pair_base);

      x4_row0 += 8;
      x4_row1 += 8;
      w4_row += 4;
      s_row += 2;

      threadgroup uint4* wd0 =
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + qhalf * 16u);
      threadgroup uint4* wd1 =
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + 32u + qhalf * 16u);
      if (n_ok) {
        q8_simd_dequant_store16(wd0, qw0, qs0);
        q8_simd_dequant_store16(wd1, qw1, qs1);
      } else {
        wd0[0] = uint4(0u);
        wd0[1] = uint4(0u);
        wd1[0] = uint4(0u);
        wd1[1] = uint4(0u);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      q8_simd_mma<kQ8SimdBK>(As, Bs, tm, tn, acc);
    }

    if (has_k32_tail) {
      if (num_k64 > 0u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      *reinterpret_cast<threadgroup uint4*>(As + ar0 * kQ8SimdPad + ac) =
          m0_ok ? x4_row0[0] : uint4(0u);
      *reinterpret_cast<threadgroup uint4*>(As + (ar0 + 32u) * kQ8SimdPad + ac) =
          m1_ok ? x4_row1[0] : uint4(0u);

      uint4 qw0 = uint4(0u);
      float qs0 = 0.0f;
      if (n_ok) {
        qw0 = w4_row[0];
        if (qhalf == 0u) {
          qs0 = float(s_row[0]);
        }
      }
      qs0 = simd_shuffle(qs0, pair_base);
      threadgroup uint4* wd0 =
          reinterpret_cast<threadgroup uint4*>(Bs + qr * kQ8SimdPad + qhalf * 16u);
      if (n_ok) {
        q8_simd_dequant_store16(wd0, qw0, qs0);
      } else {
        wd0[0] = uint4(0u);
        wd0[1] = uint4(0u);
      }

      threadgroup_barrier(mem_flags::mem_threadgroup);
      q8_simd_mma<32u>(As, Bs, tm, tn, acc);
    }
  }

  // Ensure all SGs finished reading As/Bs before reusing tg_mem as C_tg
  // (4 SGs x 8x36 floats = 4.5 KiB <= 18 KiB).
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* sg_c =
      reinterpret_cast<threadgroup float*>(tg_mem) + sg * (8u * kQ8SimdCStride);
  const bool vec4_ok = ((p.N & 3u) == 0u) && (col_base + tn + 32u <= p.N);

  if (vec4_ok) {
    // Coalesced bfloat4 epilogue: 8 threads/row x 4 consecutive bf16s = 32 cols/row, 2 passes of 4 rows.
    const uint ep_r0 = lane >> 3u;
    const uint ep_c = (lane & 7u) << 2u;
    const uint n_col4 = col_base + tn + ep_c;
#pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
#pragma unroll
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(acc[mi][ni], sg_c + ni * 8u, kQ8SimdCStride, ulong2(0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
      for (uint rp = 0u; rp < 2u; ++rp) {
        const uint r = ep_r0 + rp * 4u;
        const uint m_row = row_base + tm + mi * 8u + r;
        if (m_row < p.M) {
          const ulong out_idx = ulong(m_row) * ulong(p.N) + ulong(n_col4);
          float4 v =
              *reinterpret_cast<threadgroup float4*>(sg_c + r * kQ8SimdCStride + ep_c);
          if constexpr (kSwiGlu) {
            const float4 g = float4(*reinterpret_cast<const device bfloat4*>(gate + out_idx));
            v = float4(
                qwen_image_21_silu_f32(g.x) * v.x,
                qwen_image_21_silu_f32(g.y) * v.y,
                qwen_image_21_silu_f32(g.z) * v.z,
                qwen_image_21_silu_f32(g.w) * v.w);
          }
          *reinterpret_cast<device bfloat4*>(out + out_idx) = bfloat4(v);
        }
      }
      if (mi < 3u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else {
    const uint n_col = col_base + tn + lane;
    const bool col_ok = (n_col < p.N);
#pragma unroll
    for (uint mi = 0u; mi < 4u; ++mi) {
#pragma unroll
      for (uint ni = 0u; ni < 4u; ++ni) {
        simdgroup_store(acc[mi][ni], sg_c + ni * 8u, kQ8SimdCStride, ulong2(0), false);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      if (col_ok) {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
          const uint m_row = row_base + tm + mi * 8u + r;
          if (m_row < p.M) {
            const ulong out_idx = ulong(m_row) * ulong(p.N) + ulong(n_col);
            float v = sg_c[r * kQ8SimdCStride + lane];
            if constexpr (kSwiGlu) {
              v = qwen_image_21_silu_f32(float(gate[out_idx])) * v;
            }
            out[out_idx] = bfloat(v);
          }
        }
      }
      if (mi < 3u) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Zero-TG-memory, zero-barrier GEMV fast path for 1 <= M <= 4 (e.g. modulation.1, norm_out.linear).
// Grid: ((N + 3) / 4, 1, 1), TG: (128, 1, 1) = 4 SGs (1 output column per SG).
template <bool kSwiGlu>
__attribute__((always_inline)) inline void qwen_image_21_q8_gemv_simd_impl(
    const device bfloat* x,
    const device uint32_t* w_u32,
    const device half* scales,
    const device bfloat* gate,
    device bfloat* out,
    constant QwenImage21Q8GemmSimdParams& p,
    uint tgid,
    uint sg,
    uint lane) {
  const uint n = tgid * 4u + sg;
  if (p.M == 0u || p.N == 0u || p.K == 0u || n >= p.N) {
    return;
  }

  const uint num_groups = p.K >> 5u;
  const device uint4* w4_row =
      reinterpret_cast<const device uint4*>(w_u32) + ulong(n) * ulong(p.K >> 4u);
  const device half* s_row = scales + ulong(n) * ulong(num_groups);
  const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

  if (p.M == 1u) {
    float acc = 0.0f;
    for (uint g = lane; g < num_groups; g += 32u) {
      const uint4 w0 = w4_row[ulong(g) * 2ul];
      const uint4 w1 = w4_row[ulong(g) * 2ul + 1ul];
      const float s = float(s_row[g]);
      const ulong x_off = ulong(g) * 4ul;
      const uint4 xv0 = x4[x_off + 0ul];
      const uint4 xv1 = x4[x_off + 1ul];
      const uint4 xv2 = x4[x_off + 2ul];
      const uint4 xv3 = x4[x_off + 3ul];

      float gsum = dot(float4(as_type<bfloat4>(xv0.xy)), float4(as_type<char4>(w0.x ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv0.zw)), float4(as_type<char4>(w0.y ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv1.xy)), float4(as_type<char4>(w0.z ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv1.zw)), float4(as_type<char4>(w0.w ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv2.xy)), float4(as_type<char4>(w1.x ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv2.zw)), float4(as_type<char4>(w1.y ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv3.xy)), float4(as_type<char4>(w1.z ^ 0x80808080u)));
      gsum += dot(float4(as_type<bfloat4>(xv3.zw)), float4(as_type<char4>(w1.w ^ 0x80808080u)));
      acc = fma(gsum, s, acc);
    }
    const float total = simd_sum(acc);
    if (lane == 0u) {
      float v = total;
      if constexpr (kSwiGlu) {
        v = qwen_image_21_silu_f32(float(gate[n])) * v;
      }
      out[n] = bfloat(v);
    }
    return;
  }

  const ulong x_stride_u4 = ulong(p.K >> 3u);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint g = lane; g < num_groups; g += 32u) {
    const uint4 w0 = w4_row[ulong(g) * 2ul];
    const uint4 w1 = w4_row[ulong(g) * 2ul + 1ul];
    const float s = float(s_row[g]);

    const float4 fw0 = float4(as_type<char4>(w0.x ^ 0x80808080u));
    const float4 fw1 = float4(as_type<char4>(w0.y ^ 0x80808080u));
    const float4 fw2 = float4(as_type<char4>(w0.z ^ 0x80808080u));
    const float4 fw3 = float4(as_type<char4>(w0.w ^ 0x80808080u));

    float gsum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const ulong x_base = ulong(g) * 4ul;
    for (uint m = 0u; m < p.M; ++m) {
      const ulong xm = ulong(m) * x_stride_u4 + x_base;
      const uint4 xv0 = x4[xm + 0ul];
      const uint4 xv1 = x4[xm + 1ul];
      gsum[m] = dot(float4(as_type<bfloat4>(xv0.xy)), fw0) +
                dot(float4(as_type<bfloat4>(xv0.zw)), fw1) +
                dot(float4(as_type<bfloat4>(xv1.xy)), fw2) +
                dot(float4(as_type<bfloat4>(xv1.zw)), fw3);
    }

    const float4 fw4 = float4(as_type<char4>(w1.x ^ 0x80808080u));
    const float4 fw5 = float4(as_type<char4>(w1.y ^ 0x80808080u));
    const float4 fw6 = float4(as_type<char4>(w1.z ^ 0x80808080u));
    const float4 fw7 = float4(as_type<char4>(w1.w ^ 0x80808080u));
    for (uint m = 0u; m < p.M; ++m) {
      const ulong xm = ulong(m) * x_stride_u4 + x_base;
      const uint4 xv2 = x4[xm + 2ul];
      const uint4 xv3 = x4[xm + 3ul];
      gsum[m] += dot(float4(as_type<bfloat4>(xv2.xy)), fw4) +
                 dot(float4(as_type<bfloat4>(xv2.zw)), fw5) +
                 dot(float4(as_type<bfloat4>(xv3.xy)), fw6) +
                 dot(float4(as_type<bfloat4>(xv3.zw)), fw7);
      acc[m] = fma(gsum[m], s, acc[m]);
    }
  }
  for (uint m = 0u; m < p.M; ++m) {
    const float total = simd_sum(acc[m]);
    if (lane == 0u) {
      const ulong out_idx = ulong(m) * ulong(p.N) + ulong(n);
      float v = total;
      if constexpr (kSwiGlu) {
        v = qwen_image_21_silu_f32(float(gate[out_idx])) * v;
      }
      out[out_idx] = bfloat(v);
    }
  }
}

} // namespace

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_q8_gemm_simd_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImage21Q8GemmSimdParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat tg_mem[2u * kQ8SimdPlane];
  qwen_image_21_q8_gemm_simd_impl<false>(x, w_u32, scales, gate, out, p, tg_mem, tgid, tpg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_q8_gemm_simd_swiglu_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImage21Q8GemmSimdParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup bfloat tg_mem[2u * kQ8SimdPlane];
  qwen_image_21_q8_gemm_simd_impl<true>(x, w_u32, scales, gate, out, p, tg_mem, tgid, tpg, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_q8_gemv_simd_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImage21Q8GemmSimdParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  qwen_image_21_q8_gemv_simd_impl<false>(x, w_u32, scales, gate, out, p, tgid, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_21_q8_gemv_simd_swiglu_bf16(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device bfloat* gate [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImage21Q8GemmSimdParams& p [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  qwen_image_21_q8_gemv_simd_impl<true>(x, w_u32, scales, gate, out, p, tgid, sg, lane);
}
