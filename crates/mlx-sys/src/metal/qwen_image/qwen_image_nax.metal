// AOT Metal 4 NAX Fused LoRA addmm + Epilogue for Qwen-Image DiT
// Compiled into `paged_attn.metallib` with `-x metal -std=metal4.0 -O3 -mmacosx-version-min=<target>` (0 JIT).
// Standalone pure Metal 4 (zero MLX headers); gated on Apple10+ NAX at runtime.
//
// Computes:
//   out[M, N] = epilogue(base[M, N] + h[M, R] @ up_scaled[N, R]^T)
// where:
//   h:         [M, R] bfloat with row stride `h_stride` (>= R, e.g. 192 for sliced Q/K/V without copy; 0 => R)
//   up_scaled: [N, R] bfloat contiguous (N >= 64, N % 64 == 0, non-transposed [out_features, rank])
//   base:      [M, N] bfloat contiguous (base projection + bias)
//   out:       [M, N] bfloat contiguous
//   R:         LoRA rank (R >= 16, R % 16 == 0; specialized 1-shot fast paths for R == 64 and R == 32)
//
// Kernels:
//   1. `qwen_image_lora_addmm_nax_bf16`:          BM=64, BN=64, 4 SGs (128t), epilogue = ADD
//      Grid: (N / 64, ceil(M / 64), 1), TG: (128, 1, 1)
//   2. `qwen_image_lora_addmm_gelu_nax_bf16`:     BM=64, BN=64, 4 SGs (128t), epilogue = ADD + GELU_APPROX
//      Grid: (N / 64, ceil(M / 64), 1), TG: (128, 1, 1)
//   3. `qwen_image_lora_addmm_m32_nax_bf16`:      BM=32, BN=64, 2 SGs (64t),  epilogue = ADD (for M <= 32)
//      Grid: (N / 64, ceil(M / 32), 1), TG: (64, 1, 1)
//   4. `qwen_image_lora_addmm_m32_gelu_nax_bf16`: BM=32, BN=64, 2 SGs (64t),  epilogue = ADD + GELU_APPROX (for M <= 32)
//      Grid: (N / 64, ceil(M / 32), 1), TG: (64, 1, 1)
//   5. `qwen_image_int8_lora_down_nax_bf16`:      BM=16, BN=64, 1-2 SGs (32-64t), INT8-act LoRA down-projection
//      Computes `out[M, R] = (xq * x_sa) @ down_t` directly from Splash Tiled64 `(xq [M_pad, K] int8,
//      x_sa [K/64, M_pad] f32)` and contiguous `down_t [K, R] bf16` via native Apple10 NAX
//      `int8_t x bfloat -> float` `matmul2d(16, 32, 64, false, false, false)` + per-64 FP32 `x_sa` FMA.
//      0 B threadgroup memory, 0 barriers, zero intermediate BF16 dequant rounding.
//      Grid: (ceil(M / 16), ceil(R / 64), 1), TG: (R <= 32 ? 32 : 64, 1, 1)
//
// Architecture:
//   - Zero threadgroup memory (0 B) and zero barriers in the entire kernel!
//   - 2D Walk-16 L2 tile swizzle over `(N / 64, ceil(M / BM))` keeps 64-col `up_scaled` tiles hot in L2.
//   - Native `2 x matmul2d(16, 32, K)` per SG with single-shot `mode::multiply` for R == 64 (and R == 32).
//   - Register-direct coalesced `bfloat4` loads/stores + FP32 `gelu_approx4` directly from NAX registers.

#pragma clang fp reassociate(off)

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Parameter ABI (sizeof = 16 bytes; must match mlx_qwen_image_metal.cpp)
// ============================================================================

struct QwenImageLoraAddmmNaxParams {
  uint M;        // number of rows (>= 1)
  uint N;        // number of output columns (N >= 64, N % 64 == 0)
  uint R;        // LoRA rank (R >= 16, R % 16 == 0)
  uint h_stride; // row stride of `h` in bfloat elements (>= R; 0 defaults to R)
};

struct QwenImageInt8LoraDownNaxParams {
  uint M;     // original row count (>= 1, <= M_pad)
  uint M_pad; // padded row count (>= M, M_pad % 32 == 0)
  uint K;     // inner dimension (K >= 64, K % 64 == 0)
  uint R;     // LoRA rank (R >= 16, R % 16 == 0)
};

namespace {

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline float4 qwen_image_nax_gelu_approx4(float4 v) {
  const float4 inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
  return 0.5f * v * (1.0f + metal::precise::tanh(inner));
}
#pragma clang fp contract(fast)

// Walk-W L2 tile schedule: W consecutive threadgroups process up to W row tiles
// of the same 64-column `up_scaled` tile before advancing to the next column tile.
template <uint Walk>
__attribute__((always_inline)) inline uint2 qwen_image_nax_walk_w(uint at, uint2 grid) {
  const uint block = at / (Walk * grid.x);
  const uint height = min(Walk, grid.y - block * Walk);
  const uint i = at - block * Walk * grid.x;
  return uint2(i / height, block * Walk + i % height);
}

// Exact lane coordinate for 16x32 execution_simdgroup NAX output fragment.
__attribute__((always_inline)) inline ushort2 qwen_image_nax_sc16(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Register-direct coalesced bfloat4 epilogue (0 B TG mem, 0 barriers).
template <uint EPILOGUE, typename AccCT>
__attribute__((always_inline)) inline void qwen_image_lora_store_16x32_vec4(
    thread const AccCT& acc,
    const device bfloat* base,
    device bfloat* out,
    uint N,
    uint row0,
    uint col0,
    uint rows,
    uint lane) {
  const ushort2 sc = qwen_image_nax_sc16(ushort(lane));
  const uint c0 = col0 + uint(sc.x);
  const uint c1 = c0 + 16u;

  const uint r_a = uint(sc.y);
  if (r_a < rows) {
    const ulong off_a = ulong(row0 + r_a) * ulong(N);
    float4 v0 = float4(*reinterpret_cast<const device bfloat4*>(base + off_a + ulong(c0))) +
        float4(acc[0], acc[1], acc[2], acc[3]);
    float4 v1 = float4(*reinterpret_cast<const device bfloat4*>(base + off_a + ulong(c1))) +
        float4(acc[8], acc[9], acc[10], acc[11]);
    if constexpr (EPILOGUE == 1u) {
      v0 = qwen_image_nax_gelu_approx4(v0);
      v1 = qwen_image_nax_gelu_approx4(v1);
    }
    *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c0)) = bfloat4(v0);
    *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c1)) = bfloat4(v1);
  }

  const uint r_b = r_a + 8u;
  if (r_b < rows) {
    const ulong off_b = ulong(row0 + r_b) * ulong(N);
    float4 v0 = float4(*reinterpret_cast<const device bfloat4*>(base + off_b + ulong(c0))) +
        float4(acc[4], acc[5], acc[6], acc[7]);
    float4 v1 = float4(*reinterpret_cast<const device bfloat4*>(base + off_b + ulong(c1))) +
        float4(acc[12], acc[13], acc[14], acc[15]);
    if constexpr (EPILOGUE == 1u) {
      v0 = qwen_image_nax_gelu_approx4(v0);
      v1 = qwen_image_nax_gelu_approx4(v1);
    }
    *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c0)) = bfloat4(v0);
    *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c1)) = bfloat4(v1);
  }
}

// Compute a single SG's (<= 32 rows) x 32 cols tile and store directly from registers.
template <uint EPILOGUE>
__attribute__((always_inline)) inline void qwen_image_lora_sg_tile(
    const device bfloat* h,
    const device bfloat* up_scaled,
    const device bfloat* base,
    device bfloat* out,
    uint M,
    uint N,
    uint R,
    uint h_ld,
    uint sg_row0,
    uint sg_col0,
    uint lane) {
  if (sg_row0 >= M || sg_col0 >= N || R == 0u) {
    return;
  }

  const uint rows = min(32u, M - sg_row0);
  device bfloat* h_sg = const_cast<device bfloat*>(h) + ulong(sg_row0) * ulong(h_ld);
  device bfloat* u_sg = const_cast<device bfloat*>(up_scaled) + ulong(sg_col0) * ulong(R);

  // Fast path 1: R == 64 (single mode::multiply, zero 0-init, 1 NAX op per 16 rows).
  if (R == 64u) {
    constexpr auto d64 = matmul2d_descriptor(
        16, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d64, execution_simdgroup> op64;
    auto tB = tensor(u_sg, extents<int, 64, 32>(), array<int, 2>{1, 64});
    auto a_proto = tensor(h_sg, extents<int, 64, 16>(), array<int, 2>{1, int(h_ld)});
    auto acc0 =
        op64.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tB), float>();
    auto acc1 =
        op64.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tB), float>();

    if (rows == 32u) {
      auto a1 = tensor(
          h_sg + 16ul * ulong(h_ld), extents<int, 64, 16>(), array<int, 2>{1, int(h_ld)});
      op64.run(a_proto, tB, acc0);
      op64.run(a1, tB, acc1);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, 16u, lane);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(
          acc1, base, out, N, sg_row0 + 16u, sg_col0, 16u, lane);
    } else {
      const uint r0 = min(16u, rows);
      auto a0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          h_sg, dextents<int, 2>{64, int(r0)}, array<int, 2>{1, int(h_ld)});
      op64.run(a0, tB, acc0);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, r0, lane);
      if (rows > 16u) {
        const uint r1 = rows - 16u;
        auto a1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            h_sg + 16ul * ulong(h_ld), dextents<int, 2>{64, int(r1)}, array<int, 2>{1, int(h_ld)});
        op64.run(a1, tB, acc1);
        qwen_image_lora_store_16x32_vec4<EPILOGUE>(
            acc1, base, out, N, sg_row0 + 16u, sg_col0, r1, lane);
      }
    }
    return;
  }

  // Fast path 2: R == 32 (single mode::multiply).
  if (R == 32u) {
    constexpr auto d32 = matmul2d_descriptor(
        16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<d32, execution_simdgroup> op32;
    auto tB = tensor(u_sg, extents<int, 32, 32>(), array<int, 2>{1, 32});
    auto a_proto = tensor(h_sg, extents<int, 32, 16>(), array<int, 2>{1, int(h_ld)});
    auto acc0 =
        op32.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tB), float>();
    auto acc1 =
        op32.template get_destination_cooperative_tensor<decltype(a_proto), decltype(tB), float>();

    if (rows == 32u) {
      auto a1 = tensor(
          h_sg + 16ul * ulong(h_ld), extents<int, 32, 16>(), array<int, 2>{1, int(h_ld)});
      op32.run(a_proto, tB, acc0);
      op32.run(a1, tB, acc1);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, 16u, lane);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(
          acc1, base, out, N, sg_row0 + 16u, sg_col0, 16u, lane);
    } else {
      const uint r0 = min(16u, rows);
      auto a0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          h_sg, dextents<int, 2>{32, int(r0)}, array<int, 2>{1, int(h_ld)});
      op32.run(a0, tB, acc0);
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, r0, lane);
      if (rows > 16u) {
        const uint r1 = rows - 16u;
        auto a1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            h_sg + 16ul * ulong(h_ld), dextents<int, 2>{32, int(r1)}, array<int, 2>{1, int(h_ld)});
        op32.run(a1, tB, acc1);
        qwen_image_lora_store_16x32_vec4<EPILOGUE>(
            acc1, base, out, N, sg_row0 + 16u, sg_col0, r1, lane);
      }
    }
    return;
  }

  // General path: R >= 16, R % 16 == 0 (BK = 16 loop).
  constexpr auto d16_set = matmul2d_descriptor(
      16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d16_acc = matmul2d_descriptor(
      16, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d16_set, execution_simdgroup> op_set;
  matmul2d<d16_acc, execution_simdgroup> op_acc;

  auto b_proto = tensor(u_sg, extents<int, 16, 32>(), array<int, 2>{1, int(R)});
  auto a_proto = tensor(h_sg, extents<int, 16, 16>(), array<int, 2>{1, int(h_ld)});
  auto acc0 =
      op_set.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc1 =
      op_set.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();

  if (rows == 32u) {
    device bfloat* h_sg1 = h_sg + 16ul * ulong(h_ld);
    for (uint k = 0u; k < R; k += 16u) {
      auto tB = tensor(u_sg + k, extents<int, 16, 32>(), array<int, 2>{1, int(R)});
      auto tA0 = tensor(h_sg + k, extents<int, 16, 16>(), array<int, 2>{1, int(h_ld)});
      auto tA1 = tensor(h_sg1 + k, extents<int, 16, 16>(), array<int, 2>{1, int(h_ld)});
      if (k == 0u) {
        op_set.run(tA0, tB, acc0);
        op_set.run(tA1, tB, acc1);
      } else {
        op_acc.run(tA0, tB, acc0);
        op_acc.run(tA1, tB, acc1);
      }
    }
    qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, 16u, lane);
    qwen_image_lora_store_16x32_vec4<EPILOGUE>(
        acc1, base, out, N, sg_row0 + 16u, sg_col0, 16u, lane);
  } else {
    const uint r0 = min(16u, rows);
    const bool has_hi = (rows > 16u);
    const uint r1 = has_hi ? (rows - 16u) : 0u;
    device bfloat* h_sg1 = h_sg + 16ul * ulong(h_ld);
    for (uint k = 0u; k < R; k += 16u) {
      auto tB = tensor(u_sg + k, extents<int, 16, 32>(), array<int, 2>{1, int(R)});
      auto tA0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          h_sg + k, dextents<int, 2>{16, int(r0)}, array<int, 2>{1, int(h_ld)});
      if (k == 0u) {
        op_set.run(tA0, tB, acc0);
      } else {
        op_acc.run(tA0, tB, acc0);
      }
      if (has_hi) {
        auto tA1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            h_sg1 + k, dextents<int, 2>{16, int(r1)}, array<int, 2>{1, int(h_ld)});
        if (k == 0u) {
          op_set.run(tA1, tB, acc1);
        } else {
          op_acc.run(tA1, tB, acc1);
        }
      }
    }
    qwen_image_lora_store_16x32_vec4<EPILOGUE>(acc0, base, out, N, sg_row0, sg_col0, r0, lane);
    if (has_hi) {
      qwen_image_lora_store_16x32_vec4<EPILOGUE>(
          acc1, base, out, N, sg_row0 + 16u, sg_col0, r1, lane);
    }
  }
}

template <uint BM, uint EPILOGUE>
__attribute__((always_inline)) inline void qwen_image_lora_addmm_nax_impl(
    const device bfloat* h,
    const device bfloat* up_scaled,
    const device bfloat* base,
    device bfloat* out,
    constant QwenImageLoraAddmmNaxParams& p,
    uint2 tgid,
    uint2 tpg,
    uint lane,
    uint sg) {
  if (p.M == 0u || p.N == 0u || p.R == 0u) {
    return;
  }
  const uint at = tgid.y * tpg.x + tgid.x;
  const uint2 tile = qwen_image_nax_walk_w<16u>(at, tpg);
  const uint h_ld = (p.h_stride != 0u) ? p.h_stride : p.R;

  uint sg_row0;
  uint sg_col0;
  if constexpr (BM == 64u) {
    sg_row0 = tile.y * 64u + (sg >> 1u) * 32u;
    sg_col0 = tile.x * 64u + (sg & 1u) * 32u;
  } else {
    // BM == 32, 2 SGs (64 threads): sg=0 owns cols 0..31, sg=1 owns cols 32..63.
    sg_row0 = tile.y * 32u;
    sg_col0 = tile.x * 64u + sg * 32u;
  }

  qwen_image_lora_sg_tile<EPILOGUE>(
      h, up_scaled, base, out, p.M, p.N, p.R, h_ld, sg_row0, sg_col0, lane);
}

} // namespace

// ============================================================================
// BM = 64, BN = 64 (4 SGs = 128 threads) — Main DiT Image/Joint LoRA Kernels
// Grid: (N / 64, ceil(M / 64), 1), TG: (128, 1, 1)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_lora_addmm_nax_bf16(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* up_scaled [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageLoraAddmmNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen_image_lora_addmm_nax_impl<64u, 0u>(h, up_scaled, base, out, p, tgid, tpg, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen_image_lora_addmm_gelu_nax_bf16(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* up_scaled [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageLoraAddmmNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen_image_lora_addmm_nax_impl<64u, 1u>(h, up_scaled, base, out, p, tgid, tpg, lane, sg);
}

// ============================================================================
// BM = 32, BN = 64 (2 SGs = 64 threads) — Small-M (M <= 32) Text LoRA Kernels
// Grid: (N / 64, ceil(M / 32), 1), TG: (64, 1, 1)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen_image_lora_addmm_m32_nax_bf16(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* up_scaled [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageLoraAddmmNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen_image_lora_addmm_nax_impl<32u, 0u>(h, up_scaled, base, out, p, tgid, tpg, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen_image_lora_addmm_m32_gelu_nax_bf16(
    const device bfloat* h [[buffer(0)]],
    const device bfloat* up_scaled [[buffer(1)]],
    const device bfloat* base [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageLoraAddmmNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen_image_lora_addmm_nax_impl<32u, 1u>(h, up_scaled, base, out, p, tgid, tpg, lane, sg);
}

// ============================================================================
// INT8-Activation LoRA Down-Projection: h[M, R] = (xq * x_sa) @ down_t
// BM = 16, BN = 64, BK = 64 (1 SG = 32t for R <= 32, 2 SGs = 64t for R > 32)
// Grid: (ceil(M / 16), ceil(R / 64), 1), TG: (R <= 32 ? 32 : 64, 1, 1)
//
// Zero threadgroup memory (0 B), zero barriers:
//   - Native Apple10 NAX `int8_t x bfloat -> float` matmul2d(16, 32, 64, NN)
//     consumes Splash Tiled64 `xq [M_pad, K]` int8 and `down_t [K, R]` bf16
//     directly (every int8 value -128..127 is exact in BF16/FP32).
//   - Because `x_sa[g64, m]` is constant across each 64-element K group `g64`,
//     per-group FP32 `fma(x_sa[g64, m], tmp, cf)` matches exact
//     `(float(xq) * x_sa) @ down_t` without intermediate BF16 dequant rounding.
//   - Both SGs in a TG share the same 16-row strip of `xq` (1 KiB L1 hit) while
//     covering 64 columns of `down_t`; `M_pad % 32 == 0` guarantees `sg_row0 + 16 <= M_pad`
//     so `xq` and `x_sa` loads are 100% in-bounds with zero branching in K.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen_image_int8_lora_down_nax_bf16(
    const device int8_t* xq [[buffer(0)]],
    const device float* x_sa [[buffer(1)]],
    const device bfloat* down_t [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageInt8LoraDownNaxParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sg_row0 = tgid.x * 16u;
  const uint sg_col0 = tgid.y * 64u + sg * 32u;
  if (p.M == 0u || p.K == 0u || p.R == 0u || sg_row0 >= p.M || sg_row0 + 16u > p.M_pad ||
      sg_col0 >= p.R) {
    return;
  }

  const uint n_rem = min(32u, p.R - sg_col0);
  const bool full_n = (n_rem == 32u);
  const uint groups64 = p.K >> 6u;
  const uint K = p.K;
  const uint R = p.R;
  const ulong sa_step = ulong(p.M_pad);
  const ulong b_kstep = 64ul * ulong(R);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 64, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;

  device int8_t* a_ptr = const_cast<device int8_t*>(xq) + ulong(sg_row0) * ulong(K);
  device bfloat* b_ptr = const_cast<device bfloat*>(down_t) + ulong(sg_col0);

  auto a_proto = tensor(a_ptr, extents<int, 64, 16>(), array<int, 2>{1, int(K)});
  auto b_proto = tensor(b_ptr, extents<int, 32, 64>(), array<int, 2>{1, int(R)});
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a_proto), decltype(b_proto), float>();

  float cf[16];
#pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    cf[i] = 0.0f;
  }

  const ushort2 sc = qwen_image_nax_sc16(ushort(lane));
  const uint m_a = sg_row0 + uint(sc.y);
  const uint m_b = m_a + 8u;
  const device float* sa_a = x_sa + ulong(m_a);
  const device float* sa_b = x_sa + ulong(m_b);

  if (full_n) {
    for (uint g64 = 0u; g64 < groups64; ++g64) {
      const float sa0 = *sa_a;
      const float sa1 = *sa_b;
      auto tA = tensor(a_ptr, extents<int, 64, 16>(), array<int, 2>{1, int(K)});
      auto tB = tensor(b_ptr, extents<int, 32, 64>(), array<int, 2>{1, int(R)});
      op.run(tA, tB, tmp);
      cf[0] = fma(sa0, tmp[0], cf[0]);
      cf[1] = fma(sa0, tmp[1], cf[1]);
      cf[2] = fma(sa0, tmp[2], cf[2]);
      cf[3] = fma(sa0, tmp[3], cf[3]);
      cf[4] = fma(sa1, tmp[4], cf[4]);
      cf[5] = fma(sa1, tmp[5], cf[5]);
      cf[6] = fma(sa1, tmp[6], cf[6]);
      cf[7] = fma(sa1, tmp[7], cf[7]);
      cf[8] = fma(sa0, tmp[8], cf[8]);
      cf[9] = fma(sa0, tmp[9], cf[9]);
      cf[10] = fma(sa0, tmp[10], cf[10]);
      cf[11] = fma(sa0, tmp[11], cf[11]);
      cf[12] = fma(sa1, tmp[12], cf[12]);
      cf[13] = fma(sa1, tmp[13], cf[13]);
      cf[14] = fma(sa1, tmp[14], cf[14]);
      cf[15] = fma(sa1, tmp[15], cf[15]);
      a_ptr += 64ul;
      b_ptr += b_kstep;
      sa_a += sa_step;
      sa_b += sa_step;
    }
  } else {
    const int n_rem_i = int(n_rem);
    for (uint g64 = 0u; g64 < groups64; ++g64) {
      const float sa0 = *sa_a;
      const float sa1 = *sa_b;
      auto tA = tensor(a_ptr, extents<int, 64, 16>(), array<int, 2>{1, int(K)});
      auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          b_ptr, dextents<int, 2>{n_rem_i, 64}, array<int, 2>{1, int(R)});
      op.run(tA, tB, tmp);
      cf[0] = fma(sa0, tmp[0], cf[0]);
      cf[1] = fma(sa0, tmp[1], cf[1]);
      cf[2] = fma(sa0, tmp[2], cf[2]);
      cf[3] = fma(sa0, tmp[3], cf[3]);
      cf[4] = fma(sa1, tmp[4], cf[4]);
      cf[5] = fma(sa1, tmp[5], cf[5]);
      cf[6] = fma(sa1, tmp[6], cf[6]);
      cf[7] = fma(sa1, tmp[7], cf[7]);
      cf[8] = fma(sa0, tmp[8], cf[8]);
      cf[9] = fma(sa0, tmp[9], cf[9]);
      cf[10] = fma(sa0, tmp[10], cf[10]);
      cf[11] = fma(sa0, tmp[11], cf[11]);
      cf[12] = fma(sa1, tmp[12], cf[12]);
      cf[13] = fma(sa1, tmp[13], cf[13]);
      cf[14] = fma(sa1, tmp[14], cf[14]);
      cf[15] = fma(sa1, tmp[15], cf[15]);
      a_ptr += 64ul;
      b_ptr += b_kstep;
      sa_a += sa_step;
      sa_b += sa_step;
    }
  }

  // Register-direct coalesced bfloat4 epilogue (R % 16 == 0 guarantees aligned 4-wide stores).
  const uint c0 = sg_col0 + uint(sc.x);
  const uint c1 = c0 + 16u;
  const bool has_c0 = (c0 < R);
  const bool has_c1 = (c1 < R);
  if (m_a < p.M) {
    const ulong off_a = ulong(m_a) * ulong(R);
    if (has_c0) {
      *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c0)) =
          bfloat4(bfloat(cf[0]), bfloat(cf[1]), bfloat(cf[2]), bfloat(cf[3]));
    }
    if (has_c1) {
      *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c1)) =
          bfloat4(bfloat(cf[8]), bfloat(cf[9]), bfloat(cf[10]), bfloat(cf[11]));
    }
  }
  if (m_b < p.M) {
    const ulong off_b = ulong(m_b) * ulong(R);
    if (has_c0) {
      *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c0)) =
          bfloat4(bfloat(cf[4]), bfloat(cf[5]), bfloat(cf[6]), bfloat(cf[7]));
    }
    if (has_c1) {
      *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c1)) =
          bfloat4(bfloat(cf[12]), bfloat(cf[13]), bfloat(cf[14]), bfloat(cf[15]));
    }
  }
}
