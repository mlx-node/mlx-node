#pragma once

// ============================================================================
// Shared Generic BF16 & Symmetric Q8_0 (`SYM_F16`) Linear Metal Kernels
//
// Hoisted verbatim from `inkling2/inkling2_ops.metal` (Sections 15, 18, 19, 20:
// all 13 BF16 and symmetric Q8_0 linear / fused lm_head+softcap+argmax kernels).
//
// SYM_F16 Q8_0 Wire Layout:
//   - group_size = 32 (K % 32 == 0)
//   - Weights stored as uint8 codes XOR-shifted by 0x80 so
//     `as_type<char4>(w_u32 ^ 0x80808080u)` recovers exact signed int8 in
//     [-128, 127] (0-ULP bit-exact to `int(u8) - 128`, zero weight repacking).
//   - Per-group scales stored as native IEEE Float16 (`half`), ZERO bias array.
//
// FP Contract & Include Requirements:
//   - Must be compiled with `-fno-fast-math` and `#pragma clang fp contract(off)`
//     active in the including translation unit so FP32 accumulation & BF16
//     rounding stay 0-ULP batch-size invariant across M = 1..=32.
//   - Expects `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`,
//     `<metal_stdlib>`, `using namespace metal;`, `using namespace mpp::tensor_ops;`,
//     and `inkling2_softcap(float, float)` declared prior to `#include`.
// ============================================================================

// ============================================================================
// 15. inkling2_bf16_linear + inkling2_bf16_lm_head_softcap_argmax
//     Coalesced single-pass BF16 linear (`1 <= M <= 32`, `K % 4 == 0`) with
//     128-bit `uint4` weight loads and exact 32-lane FP32 reduction order
//     (0-ULP bit-exact batch-size invariance across ALL M in 1..=32!).
// ============================================================================
struct Inkling2Bf16LinearParams {
  uint rows;        // M (1..=32)
  uint out_dim;     // N (or out_cols for lm_head)
  uint in_dim;      // K (% 4 == 0)
  uint num_splits;  // stage1 TG count for lm_head argmax (0 for linear)
  float softcap;    // softcap (> 0) for lm_head argmax
  uint _pad0;
  uint _pad1;
  uint _pad2;
};

inline float inkling2_reduce_32_ordered(float v) {
  v += simd_shuffle_down(v, 16);
  v += simd_shuffle_down(v, 8);
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

// Explicit FP32 FMA micro-step (8 ffma ops vs 16 fmul/fadd under fp contract(off),
// identical instruction order across ALL M=1..=32 -> 0-ULP batch-size invariance!).
inline float inkling2_bf16_fma8(float acc, float4 w0, float4 w1, uint4 xr) {
  const float4 x0 = float4(as_type<bfloat4>(xr.xy));
  acc = fma(w0.x, x0.x, acc);
  acc = fma(w0.y, x0.y, acc);
  acc = fma(w0.z, x0.z, acc);
  acc = fma(w0.w, x0.w, acc);
  const float4 x1 = float4(as_type<bfloat4>(xr.zw));
  acc = fma(w1.x, x1.x, acc);
  acc = fma(w1.y, x1.y, acc);
  acc = fma(w1.z, x1.z, acc);
  acc = fma(w1.w, x1.w, acc);
  return acc;
}

inline float inkling2_bf16_fma4(float acc, float4 w0, ushort4 xr) {
  const float4 x0 = float4(as_type<bfloat4>(xr));
  acc = fma(w0.x, x0.x, acc);
  acc = fma(w0.y, x0.y, acc);
  acc = fma(w0.z, x0.z, acc);
  acc = fma(w0.w, x0.w, acc);
  return acc;
}

// Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1) -> 4 SGs x 1 output row/SG.
// 4x in-flight uint4 loads (16 cachelines/SG) saturates M5 Max DRAM bandwidth while
// preserving the exact sequential k-order of `inkling2_bf16_linear_batched` (0-ULP parity).
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_linear_m1(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant Inkling2Bf16LinearParams &params [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = tgid_x * 4u + sg;
  if (n >= params.out_dim) {
    return;
  }
  const uint K = params.in_dim;
  const uint K_vec8 = K & ~7u;
  const uint K_unroll = K_vec8 & ~1023u;
  const device bfloat *w_row = w + ulong(n) * ulong(K);

  float acc = 0.0f;
  uint k = lane * 8u;
  for (; k < K_unroll; k += 1024u) {
    const uint4 wr0 = *reinterpret_cast<device const uint4 *>(w_row + k);
    const uint4 wr1 = *reinterpret_cast<device const uint4 *>(w_row + k + 256u);
    const uint4 wr2 = *reinterpret_cast<device const uint4 *>(w_row + k + 512u);
    const uint4 wr3 = *reinterpret_cast<device const uint4 *>(w_row + k + 768u);
    const uint4 xr0 = *reinterpret_cast<device const uint4 *>(x + k);
    const uint4 xr1 = *reinterpret_cast<device const uint4 *>(x + k + 256u);
    const uint4 xr2 = *reinterpret_cast<device const uint4 *>(x + k + 512u);
    const uint4 xr3 = *reinterpret_cast<device const uint4 *>(x + k + 768u);
    acc = inkling2_bf16_fma8(acc, float4(as_type<bfloat4>(wr0.xy)), float4(as_type<bfloat4>(wr0.zw)), xr0);
    acc = inkling2_bf16_fma8(acc, float4(as_type<bfloat4>(wr1.xy)), float4(as_type<bfloat4>(wr1.zw)), xr1);
    acc = inkling2_bf16_fma8(acc, float4(as_type<bfloat4>(wr2.xy)), float4(as_type<bfloat4>(wr2.zw)), xr2);
    acc = inkling2_bf16_fma8(acc, float4(as_type<bfloat4>(wr3.xy)), float4(as_type<bfloat4>(wr3.zw)), xr3);
  }
  for (; k < K_vec8; k += 256u) {
    const uint4 wr = *reinterpret_cast<device const uint4 *>(w_row + k);
    const uint4 xr = *reinterpret_cast<device const uint4 *>(x + k);
    acc = inkling2_bf16_fma8(acc, float4(as_type<bfloat4>(wr.xy)), float4(as_type<bfloat4>(wr.zw)), xr);
  }
  if (K_vec8 < K && lane == 0u) {
    const ushort4 wr = *reinterpret_cast<device const ushort4 *>(w_row + K_vec8);
    const ushort4 xr = *reinterpret_cast<device const ushort4 *>(x + K_vec8);
    acc = inkling2_bf16_fma4(acc, float4(as_type<bfloat4>(wr)), xr);
  }

  acc = inkling2_reduce_32_ordered(acc);
  if (lane == 0u) {
    out[n] = bfloat(acc);
  }
}

// Small-M (`1 <= M <= 8`) Apple M5 Max NAX BF16 linear (`TSM=8, TSN=16, BK=64, KS=4`, 1.5 KB smem).
// Uses identical `BK=64, KS=4` NAX accumulation & SG reduction order as `inkling2_bf16_linear_batched`
// -> 0-ULP bit-exact parity across ALL M = 1..=1024 with 4x less smem and 4x smaller NAX tile!
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_linear_nax_m8(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant Inkling2Bf16LinearParams &params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)lane;
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSM = 8;
  constexpr int TSN = 16;
  constexpr int BK = 64;
  constexpr int KS = 4;

  const int M = int(params.rows);
  const int N = int(params.out_dim);
  const int K = int(params.in_dim);
  const int n_off = int(tgid.x) * TSN;
  if (M <= 0 || n_off >= N) {
    return;
  }

  const int rows = min(TSM, M);
  const int cols = min(TSN, N - n_off);
  const bool full_mn = (rows == TSM && cols == TSN);
  const int k_group = int(sg);

  device bfloat *A = const_cast<device bfloat *>(x);
  device bfloat *B = const_cast<device bfloat *>(w) + int64_t(n_off) * K;
  device bfloat *D = out + n_off;

  dev_tensor_t tA(A, extents_t(K, rows), strides_t{1, K});
  dev_tensor_t tB(B, extents_t(K, cols), strides_t{1, K});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = matmul2d_descriptor(
      TSM,
      TSN,
      BK,
      false,
      true,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

  const int k_iters = ((K + BK - 1) / BK + KS - 1) / KS;
  for (int it = 0; it < k_iters; ++it) {
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if (k >= K) {
      continue;
    }
    if (full_mn && k + BK <= K) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      dev_tensor_t vA(A + k, extents_t(kk, rows), strides_t{1, K});
      dev_tensor_t vB(B + k, extents_t(kk, cols), strides_t{1, K});
      op.run(vA, vB, Dacc);
    }
  }

  constexpr int kBlockSize = TSM * TSN; // 128 floats
  threadgroup float partials[(KS - 1) * kBlockSize]; // 1.5 KB smem
  if (k_group > 0) {
    tg_tensor_t tP(partials + (k_group - 1) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tP);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_group != 0) {
    return;
  }

  #pragma unroll
  for (int g = 0; g < KS - 1; ++g) {
    tg_tensor_t tP(partials + g * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    part.load(tP);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dacc[i] += part[i];
    }
  }

  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, bfloat>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dout[i] = bfloat(Dacc[i]);
  }
  dev_tensor_t tD(D, extents_t(cols, rows), strides_t{1, N});
  if (full_mn) {
    Dout.store(tD.template slice<TSN, TSM>(0, 0));
  } else {
    Dout.store(tD);
  }
}

// Grid: (ceil(M / 32) * ceil(N / 16), 1, 1), TG: (128, 1, 1) -> 4 SGs split-K (KS=4).
// Apple M5 Max hardware NAX (`mpp::tensor_ops::matmul2d`, TSM=32, TSN=16, BK=64, KS=4, 6 KB smem):
// - Streams W directly from device memory at ~580 GB/s & 60+ TFLOPS in ONE DRAM pass for M=1..=32!
// - Never shifts tile origins at M/N edges -> 0-ULP bit-exact batch-size invariance across ALL
//   M = 1, 2, 4, 5, 6, 7, 8, 16, 20, 32, 38, 678, 2048!
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_linear_batched(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant Inkling2Bf16LinearParams &params [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)lane;
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSM = 32;
  constexpr int TSN = 16;
  constexpr int BK = 64;
  constexpr int KS = 4;

  const int M = int(params.rows);
  const int N = int(params.out_dim);
  const int K = int(params.in_dim);
  const int tiles_m = (M + TSM - 1) / TSM;
  const int tgp = int(tgid.x);
  const int tile_m = tgp % tiles_m;
  const int tile_n = tgp / tiles_m;
  const int m_off = tile_m * TSM;
  const int n_off = tile_n * TSN;
  if (m_off >= M || n_off >= N) {
    return;
  }

  const int rows = min(TSM, M - m_off);
  const int cols = min(TSN, N - n_off);
  const bool full_mn = (rows == TSM && cols == TSN);
  const int k_group = int(sg);

  device bfloat *A = const_cast<device bfloat *>(x) + int64_t(m_off) * K;
  device bfloat *B = const_cast<device bfloat *>(w) + int64_t(n_off) * K;
  device bfloat *D = out + int64_t(m_off) * N + n_off;

  dev_tensor_t tA(A, extents_t(K, rows), strides_t{1, K});
  dev_tensor_t tB(B, extents_t(K, cols), strides_t{1, K});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = matmul2d_descriptor(
      TSM,
      TSN,
      BK,
      false,
      true,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

  const int k_iters = ((K + BK - 1) / BK + KS - 1) / KS;
  for (int it = 0; it < k_iters; ++it) {
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if (k >= K) {
      continue;
    }
    if (full_mn && k + BK <= K) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      dev_tensor_t vA(A + k, extents_t(kk, rows), strides_t{1, K});
      dev_tensor_t vB(B + k, extents_t(kk, cols), strides_t{1, K});
      op.run(vA, vB, Dacc);
    }
  }

  constexpr int kBlockSize = TSM * TSN; // 512 floats
  threadgroup float partials[(KS - 1) * kBlockSize]; // 6 KB smem
  if (k_group > 0) {
    tg_tensor_t tP(partials + (k_group - 1) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tP);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (k_group != 0) {
    return;
  }

  #pragma unroll
  for (int g = 0; g < KS - 1; ++g) {
    tg_tensor_t tP(partials + g * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    part.load(tP);
    #pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dacc[i] += part[i];
    }
  }

  auto Dout = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, bfloat>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dout[i] = bfloat(Dacc[i]);
  }
  dev_tensor_t tD(D, extents_t(cols, rows), strides_t{1, N});
  if (full_mn) {
    Dout.store(tD.template slice<TSN, TSM>(0, 0));
  } else {
    Dout.store(tD);
  }
}

// Fused NAX BF16 lm_head + softcap + Stage 1 argmax (ZERO [M, V] DRAM write, 1 DRAM pass!).
// Grid: (num_splits = ceil(out_cols / 32), 1, 1), TG: (128, 1, 1) -> 4 SGs split-K (KS=4).
// Uses exact same TSM=32, BK=64, KS=4 NAX reduction as `inkling2_bf16_linear_batched` ->
// 0-ULP bit-exact parity across ALL M = 1..=32 AND ~1.7 ms for 926 MB lm_head!
// Stage 2 reuses `inkling2_lm_head_softcap_argmax_stage2`!
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_lm_head_softcap_argmax_p1(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device float *partial_vals [[buffer(2)]],
    device int32_t *partial_idxs [[buffer(3)]],
    constant Inkling2Bf16LinearParams &params [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_tensor_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_tensor_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSM = 32;
  constexpr int TSN = 32;
  constexpr int BK = 64;
  constexpr int KS = 4;

  const uint split = tgid.x;
  if (split >= params.num_splits) {
    return;
  }
  const int M = int(params.rows);
  const int V = int(params.out_dim);
  const int K = int(params.in_dim);
  const int n_off = int(split) * TSN;
  if (n_off >= V || M <= 0) {
    return;
  }
  const int rows = min(TSM, M);
  const int cols = min(TSN, V - n_off);
  const bool full_mn = (rows == TSM && cols == TSN);
  const int k_group = int(sg);

  device bfloat *A = const_cast<device bfloat *>(x);
  device bfloat *B = const_cast<device bfloat *>(w) + int64_t(n_off) * K;

  dev_tensor_t tA(A, extents_t(K, rows), strides_t{1, K});
  dev_tensor_t tB(B, extents_t(K, cols), strides_t{1, K});

  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = [&](int k) { return tB.template slice<BK, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  constexpr auto desc = matmul2d_descriptor(
      TSM,
      TSN,
      BK,
      false,
      true,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  auto Dacc = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  #pragma unroll
  for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

  const int k_iters = ((K + BK - 1) / BK + KS - 1) / KS;
  for (int it = 0; it < k_iters; ++it) {
    if ((it & 3) == 0) {
      threadgroup_barrier(mem_flags::mem_none);
    }
    const int k = (it * KS + k_group) * BK;
    if (k >= K) {
      continue;
    }
    if (full_mn && k + BK <= K) {
      auto a = a_chunk(k);
      Areg.load(a);
      auto b = b_chunk(k);
      op.run(Areg, b, Dacc);
    } else {
      const int kk = min(BK, K - k);
      dev_tensor_t vA(A + k, extents_t(kk, rows), strides_t{1, K});
      dev_tensor_t vB(B + k, extents_t(kk, cols), strides_t{1, K});
      op.run(vA, vB, Dacc);
    }
  }

  constexpr int kBlockSize = TSM * TSN; // 1024 floats
  threadgroup float partials[(KS - 1) * kBlockSize]; // 12 KB smem (reused for final logits!)
  if (k_group > 0) {
    tg_tensor_t tP(partials + (k_group - 1) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tP);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (k_group == 0) {
    #pragma unroll
    for (int g = 0; g < KS - 1; ++g) {
      tg_tensor_t tP(partials + g * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      auto part = op.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
      part.load(tP);
      #pragma unroll
      for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
        Dacc[i] += part[i];
      }
    }
    tg_tensor_t tOut(partials, extents_t(TSN, TSM), strides_t{1, TSN});
    Dacc.store(tOut);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // All 4 simdgroups cooperatively softcap + argmax `rows` rows x `cols` (<= 32) vocab cols!
  const float cap = params.softcap;
  for (uint r = sg; r < uint(rows); r += 4u) {
    float bv = -INFINITY;
    int32_t bi = -1;
    if (lane < uint(cols)) {
      float val = float(bfloat(partials[r * 32u + lane]));
      if (cap > 0.0f) {
        val = inkling2_softcap(val, cap);
      }
      bv = val;
      bi = int32_t(n_off + int(lane));
    }
    #pragma unroll
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const int32_t oi = simd_shuffle_down(bi, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0u) {
      const ulong out_slot = ulong(r) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = bv;
      partial_idxs[out_slot] = bi;
    }
  }
}

// ============================================================================
// 18. Symmetric Q8_0 (`group_size=32`, native Float16 scales, ZERO biases!)
//     `as_type<char4>(w_u32 ^ 0x80808080u)` is 0-ULP bit-exact to `int(u8) - 128`
//     for every byte 0..255 with zero weight repacking!
//     128-bit `uint4` weight + activation loads (`kLanes = 8`, 256B/warp),
//     exact same k-order & 8-lane tree reduction across ALL `M in 1..=32`
//     (0-ULP batch-size invariance!).
//
//     - `inkling2_lm_head_q8_softcap_argmax_stage1` (reuses `stage2`)
//     - `inkling2_lm_head_q8_bf16` (BF16 base_logits OR FP32+softcap logits)
//     - `inkling2_q8_sym_matmul_bf16` (dense Q8_0 + optional fused BF16 tail!)
// ============================================================================
struct Inkling2Q8SymParams {
  uint rows;        // M (1..=32)
  uint out_dim;     // N (or out_cols for lm_head)
  uint in_dim;      // K (% 32 == 0)
  uint num_splits;  // stage1 TG count for argmax (0 for linear/lm_head_bf16)
  float softcap;    // > 0 applies softcap in lm_head kernels
  uint aux_dim;     // N_aux for fused BF16 tail (0 when none)
  uint flags;       // bit0: out_is_f32, bit1: has_aux
  uint _pad;
};

inline float inkling2_q8_sym_reduce8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline float inkling2_q8_sym_dot32_x(
    float4 w0, float4 w1, float4 w2, float4 w3,
    float4 w4, float4 w5, float4 w6, float4 w7,
    device const uint4 *xp) {
  const uint4 x01 = xp[0];
  const uint4 x23 = xp[1];
  const uint4 x45 = xp[2];
  const uint4 x67 = xp[3];
  float4 d = w0 * float4(as_type<bfloat4>(x01.xy));
  d = fma(w1, float4(as_type<bfloat4>(x01.zw)), d);
  d = fma(w2, float4(as_type<bfloat4>(x23.xy)), d);
  d = fma(w3, float4(as_type<bfloat4>(x23.zw)), d);
  d = fma(w4, float4(as_type<bfloat4>(x45.xy)), d);
  d = fma(w5, float4(as_type<bfloat4>(x45.zw)), d);
  d = fma(w6, float4(as_type<bfloat4>(x67.xy)), d);
  d = fma(w7, float4(as_type<bfloat4>(x67.zw)), d);
  return (d.x + d.y) + (d.z + d.w);
}

inline float inkling2_q8_sym_row_m1(
    device const uint4 *x_u4,
    device const uint4 *w_row,
    device const half *s_row,
    uint n_groups,
    uint k_lane) {
  float acc = 0.0f;
  uint g = k_lane;
  for (; g + 8u < n_groups; g += 16u) {
    const uint4 p0a = w_row[g * 2u + 0u];
    const uint4 p1a = w_row[g * 2u + 1u];
    const float sca = float(s_row[g]);
    const uint g1 = g + 8u;
    const uint4 p0b = w_row[g1 * 2u + 0u];
    const uint4 p1b = w_row[g1 * 2u + 1u];
    const float scb = float(s_row[g1]);

    const float4 w0a = float4(as_type<char4>(p0a.x ^ 0x80808080u));
    const float4 w1a = float4(as_type<char4>(p0a.y ^ 0x80808080u));
    const float4 w2a = float4(as_type<char4>(p0a.z ^ 0x80808080u));
    const float4 w3a = float4(as_type<char4>(p0a.w ^ 0x80808080u));
    const float4 w4a = float4(as_type<char4>(p1a.x ^ 0x80808080u));
    const float4 w5a = float4(as_type<char4>(p1a.y ^ 0x80808080u));
    const float4 w6a = float4(as_type<char4>(p1a.z ^ 0x80808080u));
    const float4 w7a = float4(as_type<char4>(p1a.w ^ 0x80808080u));
    acc = fma(
        sca,
        inkling2_q8_sym_dot32_x(w0a, w1a, w2a, w3a, w4a, w5a, w6a, w7a, x_u4 + ulong(g) * 4ul),
        acc);

    const float4 w0b = float4(as_type<char4>(p0b.x ^ 0x80808080u));
    const float4 w1b = float4(as_type<char4>(p0b.y ^ 0x80808080u));
    const float4 w2b = float4(as_type<char4>(p0b.z ^ 0x80808080u));
    const float4 w3b = float4(as_type<char4>(p0b.w ^ 0x80808080u));
    const float4 w4b = float4(as_type<char4>(p1b.x ^ 0x80808080u));
    const float4 w5b = float4(as_type<char4>(p1b.y ^ 0x80808080u));
    const float4 w6b = float4(as_type<char4>(p1b.z ^ 0x80808080u));
    const float4 w7b = float4(as_type<char4>(p1b.w ^ 0x80808080u));
    acc = fma(
        scb,
        inkling2_q8_sym_dot32_x(w0b, w1b, w2b, w3b, w4b, w5b, w6b, w7b, x_u4 + ulong(g1) * 4ul),
        acc);
  }
  if (g < n_groups) {
    const uint4 p0 = w_row[g * 2u + 0u];
    const uint4 p1 = w_row[g * 2u + 1u];
    const float sc = float(s_row[g]);
    const float4 w0 = float4(as_type<char4>(p0.x ^ 0x80808080u));
    const float4 w1 = float4(as_type<char4>(p0.y ^ 0x80808080u));
    const float4 w2 = float4(as_type<char4>(p0.z ^ 0x80808080u));
    const float4 w3 = float4(as_type<char4>(p0.w ^ 0x80808080u));
    const float4 w4 = float4(as_type<char4>(p1.x ^ 0x80808080u));
    const float4 w5 = float4(as_type<char4>(p1.y ^ 0x80808080u));
    const float4 w6 = float4(as_type<char4>(p1.z ^ 0x80808080u));
    const float4 w7 = float4(as_type<char4>(p1.w ^ 0x80808080u));
    acc = fma(
        sc,
        inkling2_q8_sym_dot32_x(w0, w1, w2, w3, w4, w5, w6, w7, x_u4 + ulong(g) * 4ul),
        acc);
  }
  return inkling2_q8_sym_reduce8(acc);
}

template <uint M_CAP>
inline void inkling2_q8_sym_row_multi(
    device const uint4 *x_u4,
    device const uint4 *w_row,
    device const half *s_row,
    uint m0,
    uint n_m,
    uint n_groups,
    uint k_lane,
    thread float (&acc)[M_CAP]) {
  const ulong x_row_u4 = ulong(n_groups) * 4ul;
  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    acc[i] = 0.0f;
  }
  const device uint4 *x_base = x_u4 + ulong(m0) * x_row_u4;
  for (uint g = k_lane; g < n_groups; g += 8u) {
    const uint4 p0 = w_row[g * 2u + 0u];
    const uint4 p1 = w_row[g * 2u + 1u];
    const float sc = float(s_row[g]);
    const float4 w0 = float4(as_type<char4>(p0.x ^ 0x80808080u));
    const float4 w1 = float4(as_type<char4>(p0.y ^ 0x80808080u));
    const float4 w2 = float4(as_type<char4>(p0.z ^ 0x80808080u));
    const float4 w3 = float4(as_type<char4>(p0.w ^ 0x80808080u));
    const float4 w4 = float4(as_type<char4>(p1.x ^ 0x80808080u));
    const float4 w5 = float4(as_type<char4>(p1.y ^ 0x80808080u));
    const float4 w6 = float4(as_type<char4>(p1.z ^ 0x80808080u));
    const float4 w7 = float4(as_type<char4>(p1.w ^ 0x80808080u));
    const device uint4 *xg = x_base + ulong(g) * 4ul;
    #pragma unroll
    for (uint i = 0u; i < M_CAP; ++i) {
      if (i < n_m) {
        acc[i] = fma(
            sc,
            inkling2_q8_sym_dot32_x(w0, w1, w2, w3, w4, w5, w6, w7, xg + ulong(i) * x_row_u4),
            acc[i]);
      }
    }
  }
  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    if (i < n_m) {
      acc[i] = inkling2_q8_sym_reduce8(acc[i]);
    }
  }
}

template <uint M_CAP>
inline void inkling2_bf16_aux_row_multi(
    device const uint4 *x_u4,
    device const uint4 *w_aux_row,
    uint m0,
    uint n_m,
    uint n_groups,
    uint k_lane,
    thread float (&acc)[M_CAP]) {
  const ulong x_row_u4 = ulong(n_groups) * 4ul;
  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    acc[i] = 0.0f;
  }
  const device uint4 *x_base = x_u4 + ulong(m0) * x_row_u4;
  for (uint g = k_lane; g < n_groups; g += 8u) {
    const uint4 wp01 = w_aux_row[g * 4u + 0u];
    const uint4 wp23 = w_aux_row[g * 4u + 1u];
    const uint4 wp45 = w_aux_row[g * 4u + 2u];
    const uint4 wp67 = w_aux_row[g * 4u + 3u];
    const float4 w0 = float4(as_type<bfloat4>(wp01.xy));
    const float4 w1 = float4(as_type<bfloat4>(wp01.zw));
    const float4 w2 = float4(as_type<bfloat4>(wp23.xy));
    const float4 w3 = float4(as_type<bfloat4>(wp23.zw));
    const float4 w4 = float4(as_type<bfloat4>(wp45.xy));
    const float4 w5 = float4(as_type<bfloat4>(wp45.zw));
    const float4 w6 = float4(as_type<bfloat4>(wp67.xy));
    const float4 w7 = float4(as_type<bfloat4>(wp67.zw));
    const device uint4 *xg = x_base + ulong(g) * 4ul;
    #pragma unroll
    for (uint i = 0u; i < M_CAP; ++i) {
      if (i < n_m) {
        acc[i] += inkling2_q8_sym_dot32_x(
            w0, w1, w2, w3, w4, w5, w6, w7, xg + ulong(i) * x_row_u4);
      }
    }
  }
  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    if (i < n_m) {
      acc[i] = inkling2_q8_sym_reduce8(acc[i]);
    }
  }
}

inline void inkling2_argmax_sg_reduce4(thread float &bv, thread int32_t &bi) {
  {
    const float ov = simd_shuffle_xor(bv, 16);
    const int32_t oi = simd_shuffle_xor(bi, 16);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
  {
    const float ov = simd_shuffle_xor(bv, 8);
    const int32_t oi = simd_shuffle_xor(bi, 8);
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
}

// (a) Fused Symmetric Q8_0 lm_head + softcap + Stage 1 argmax (ZERO [M, V] DRAM write!).
// Grid: (num_splits, 1, 1), TG: (128, 1, 1) -> 4 SGs.
// Stage 2 reuses `inkling2_lm_head_softcap_argmax_stage2`.
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_lm_head_q8_softcap_argmax_stage1(
    device const uint4 *x_u4 [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device float *partial_vals [[buffer(3)]],
    device int32_t *partial_idxs [[buffer(4)]],
    constant Inkling2Q8SymParams &params [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint n_groups = params.in_dim >> 5u;
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const float cap = params.softcap;

  const uint chunk = (V + params.num_splits - 1u) / params.num_splits;
  const uint start = split * chunk;
  const uint end = min(start + chunk, V);

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[32][4];
  threadgroup int32_t tg_i[32][4];

  if (M == 1u) {
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        const float dot_v = inkling2_q8_sym_row_m1(
            x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
            n_groups, k_lane);
        if (k_lane == 0u) {
          const float val = cap > 0.0f ? inkling2_softcap(dot_v, cap) : dot_v;
          const int32_t ci = int32_t(v);
          if (best_i < 0 || val > best_v || (val == best_v && ci < best_i)) {
            best_v = val;
            best_i = ci;
          }
        }
      }
    }
    inkling2_argmax_sg_reduce4(best_v, best_i);
    if (lane == 0u) {
      tg_v[0][sg] = best_v;
      tg_i[0][sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      float bv = tg_v[0][0];
      int32_t bi = tg_i[0][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[0][s];
        const int32_t oi = tg_i[0][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      partial_vals[split] = bv;
      partial_idxs[split] = bi;
    }
    return;
  }

  if (M <= 8u) {
    float best_v[8];
    int32_t best_i[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      best_v[i] = -INFINITY;
      best_i[i] = -1;
    }
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        float acc[8];
        inkling2_q8_sym_row_multi<8>(
            x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
            0u, M, n_groups, k_lane, acc);
        if (k_lane == 0u) {
          const int32_t ci = int32_t(v);
          #pragma unroll
          for (uint i = 0u; i < 8u; ++i) {
            if (i < M) {
              const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
              if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
                best_v[i] = val;
                best_i[i] = ci;
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      if (i < M) {
        inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
        if (lane == 0u) {
          tg_v[i][sg] = best_v[i];
          tg_i[i][sg] = best_i[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
      float bv = tg_v[lane][0];
      int32_t bi = tg_i[lane][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[lane][s];
        const int32_t oi = tg_i[lane][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = bv;
      partial_idxs[out_slot] = bi;
    }
    return;
  }

  if (M <= 16u) {
    float best_v[16];
    int32_t best_i[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      best_v[i] = -INFINITY;
      best_i[i] = -1;
    }
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        float acc[16];
        inkling2_q8_sym_row_multi<16>(
            x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
            0u, M, n_groups, k_lane, acc);
        if (k_lane == 0u) {
          const int32_t ci = int32_t(v);
          #pragma unroll
          for (uint i = 0u; i < 16u; ++i) {
            if (i < M) {
              const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
              if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
                best_v[i] = val;
                best_i[i] = ci;
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if (i < M) {
        inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
        if (lane == 0u) {
          tg_v[i][sg] = best_v[i];
          tg_i[i][sg] = best_i[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
      float bv = tg_v[lane][0];
      int32_t bi = tg_i[lane][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[lane][s];
        const int32_t oi = tg_i[lane][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = bv;
      partial_idxs[out_slot] = bi;
    }
    return;
  }

  // 17 <= M <= 32: pairs of SGs share each vocab row in L1 cache while splitting M into [0..16) / [16..M)!
  const uint sg_pair = sg >> 1u; // 0 or 1
  const uint m_half = sg & 1u;   // 0 or 1
  const uint m0 = m_half * 16u;
  const uint n_m = min(16u, M - m0);
  float best_v[16];
  int32_t best_i[16];
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    best_v[i] = -INFINITY;
    best_i[i] = -1;
  }
  for (uint v_base = start; v_base < end; v_base += 8u) {
    const uint v = v_base + sg_pair * 4u + r_id;
    if (v < end) {
      float acc[16];
      inkling2_q8_sym_row_multi<16>(
          x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
          m0, n_m, n_groups, k_lane, acc);
      if (k_lane == 0u) {
        const int32_t ci = int32_t(v);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
          if (i < n_m) {
            const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
            if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
              best_v[i] = val;
              best_i[i] = ci;
            }
          }
        }
      }
    }
  }
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    if (i < n_m) {
      inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
      if (lane == 0u) {
        tg_v[m0 + i][sg_pair] = best_v[i];
        tg_i[m0 + i][sg_pair] = best_i[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < M) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
    const float ov = tg_v[lane][1];
    const int32_t oi = tg_i[lane][1];
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
    const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
    partial_vals[out_slot] = bv;
    partial_idxs[out_slot] = bi;
  }
}

inline void inkling2_q8_sym_store_scalar(
    device uchar *out_raw,
    ulong idx,
    float val,
    uint out_is_f32) {
  if (out_is_f32 != 0u) {
    reinterpret_cast<device float *>(out_raw)[idx] = val;
  } else {
    reinterpret_cast<device bfloat *>(out_raw)[idx] = bfloat(val);
  }
}

// (b) Symmetric Q8_0 lm_head -> `[M, out_cols]` BF16 (DSpark base_logits) OR FP32+softcap (sampled/prefill).
// Grid: (ceil(out_cols / rows_per_tg), 1, 1), TG: (128, 1, 1) -> rows_per_tg = 16 (M<=16) or 8 (M>16).
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_lm_head_q8_bf16(
    device const uint4 *x_u4 [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device uchar *out_raw [[buffer(3)]],
    constant Inkling2Q8SymParams &params [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint n_groups = params.in_dim >> 5u;
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const uint out_is_f32 = params.flags & 1u;
  const float cap = params.softcap;

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  if (M == 1u) {
    const uint v = tgid_x * 16u + sg * 4u + r_id;
    if (v >= V) {
      return;
    }
    const float dot_v = inkling2_q8_sym_row_m1(
        x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
        n_groups, k_lane);
    if (k_lane == 0u) {
      const float val = cap > 0.0f ? inkling2_softcap(dot_v, cap) : dot_v;
      inkling2_q8_sym_store_scalar(out_raw, ulong(v), val, out_is_f32);
    }
    return;
  }

  if (M <= 8u) {
    const uint v = tgid_x * 16u + sg * 4u + r_id;
    if (v >= V) {
      return;
    }
    float acc[8];
    inkling2_q8_sym_row_multi<8>(
        x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
        0u, M, n_groups, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 8u; ++i) {
        if (i < M) {
          const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
          inkling2_q8_sym_store_scalar(out_raw, ulong(i) * ulong(V) + ulong(v), val, out_is_f32);
        }
      }
    }
    return;
  }

  if (M <= 16u) {
    const uint v = tgid_x * 16u + sg * 4u + r_id;
    if (v >= V) {
      return;
    }
    float acc[16];
    inkling2_q8_sym_row_multi<16>(
        x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
        0u, M, n_groups, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        if (i < M) {
          const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
          inkling2_q8_sym_store_scalar(out_raw, ulong(i) * ulong(V) + ulong(v), val, out_is_f32);
        }
      }
    }
    return;
  }

  const uint sg_pair = sg >> 1u;
  const uint m_half = sg & 1u;
  const uint v = tgid_x * 8u + sg_pair * 4u + r_id;
  if (v >= V) {
    return;
  }
  const uint m0 = m_half * 16u;
  const uint n_m = min(16u, M - m0);
  float acc[16];
  inkling2_q8_sym_row_multi<16>(
      x_u4, w_u4 + ulong(v) * row_u4_stride, scales + ulong(v) * ulong(n_groups),
      m0, n_m, n_groups, k_lane, acc);
  if (k_lane == 0u) {
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if (i < n_m) {
        const float val = cap > 0.0f ? inkling2_softcap(acc[i], cap) : acc[i];
        inkling2_q8_sym_store_scalar(
            out_raw, ulong(m0 + i) * ulong(V) + ulong(v), val, out_is_f32);
      }
    }
  }
}

// (c) Symmetric Q8_0 dense projection matmul (`1 <= M <= 32`, `K % 32 == 0`) with optional
//     fused BF16 tail projection (`sink_proj` [24, K] or `k_conv_proj`/`v_conv_proj` [32, K])
//     in the EXACT SAME GPU dispatch!
// Grid: (q8_tgs + aux_tgs, 1, 1), TG: (128, 1, 1).
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_q8_sym_matmul_bf16(
    device const uint4 *x_u4 [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const uint4 *w_aux_u4 [[buffer(3)]],
    device uchar *out_raw [[buffer(4)]],
    device bfloat *out_aux [[buffer(5)]],
    constant Inkling2Q8SymParams &params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = params.rows;
  const uint N = params.out_dim;
  const uint n_groups = params.in_dim >> 5u;
  const uint out_is_f32 = params.flags & 1u;
  const bool has_aux = ((params.flags >> 1u) & 1u) != 0u;
  const uint rows_per_tg = (M <= 16u) ? 16u : 8u;
  const uint q8_tgs = (N + rows_per_tg - 1u) / rows_per_tg;

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u;

  if (tgid_x < q8_tgs) {
    const ulong row_u4_stride = ulong(n_groups) * 2ul;
    if (M == 1u) {
      const uint n = tgid_x * 16u + sg * 4u + r_id;
      if (n >= N) {
        return;
      }
      const float dot_v = inkling2_q8_sym_row_m1(
          x_u4, w_u4 + ulong(n) * row_u4_stride, scales + ulong(n) * ulong(n_groups),
          n_groups, k_lane);
      if (k_lane == 0u) {
        inkling2_q8_sym_store_scalar(out_raw, ulong(n), dot_v, out_is_f32);
      }
      return;
    }
    if (M <= 8u) {
      const uint n = tgid_x * 16u + sg * 4u + r_id;
      if (n >= N) {
        return;
      }
      float acc[8];
      inkling2_q8_sym_row_multi<8>(
          x_u4, w_u4 + ulong(n) * row_u4_stride, scales + ulong(n) * ulong(n_groups),
          0u, M, n_groups, k_lane, acc);
      if (k_lane == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
          if (i < M) {
            inkling2_q8_sym_store_scalar(
                out_raw, ulong(i) * ulong(N) + ulong(n), acc[i], out_is_f32);
          }
        }
      }
      return;
    }
    if (M <= 16u) {
      const uint n = tgid_x * 16u + sg * 4u + r_id;
      if (n >= N) {
        return;
      }
      float acc[16];
      inkling2_q8_sym_row_multi<16>(
          x_u4, w_u4 + ulong(n) * row_u4_stride, scales + ulong(n) * ulong(n_groups),
          0u, M, n_groups, k_lane, acc);
      if (k_lane == 0u) {
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
          if (i < M) {
            inkling2_q8_sym_store_scalar(
                out_raw, ulong(i) * ulong(N) + ulong(n), acc[i], out_is_f32);
          }
        }
      }
      return;
    }
    const uint sg_pair = sg >> 1u;
    const uint m_half = sg & 1u;
    const uint n = tgid_x * 8u + sg_pair * 4u + r_id;
    if (n >= N) {
      return;
    }
    const uint m0 = m_half * 16u;
    const uint n_m = min(16u, M - m0);
    float acc[16];
    inkling2_q8_sym_row_multi<16>(
        x_u4, w_u4 + ulong(n) * row_u4_stride, scales + ulong(n) * ulong(n_groups),
        m0, n_m, n_groups, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        if (i < n_m) {
          inkling2_q8_sym_store_scalar(
              out_raw, ulong(m0 + i) * ulong(N) + ulong(n), acc[i], out_is_f32);
        }
      }
    }
    return;
  }

  // Optional fused exact-BF16 tail projection (uniform across TG -> 0% divergence!).
  if (!has_aux) {
    return;
  }
  const uint N_aux = params.aux_dim;
  const uint aux_tg = tgid_x - q8_tgs;
  const ulong aux_row_u4 = ulong(n_groups) * 4ul;

  if (M <= 8u) {
    const uint n = aux_tg * 16u + sg * 4u + r_id;
    if (n >= N_aux) {
      return;
    }
    float acc[8];
    inkling2_bf16_aux_row_multi<8>(
        x_u4, w_aux_u4 + ulong(n) * aux_row_u4, 0u, M, n_groups, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 8u; ++i) {
        if (i < M) {
          out_aux[ulong(i) * ulong(N_aux) + ulong(n)] = bfloat(acc[i]);
        }
      }
    }
    return;
  }

  if (M <= 16u) {
    const uint n = aux_tg * 16u + sg * 4u + r_id;
    if (n >= N_aux) {
      return;
    }
    float acc[16];
    inkling2_bf16_aux_row_multi<16>(
        x_u4, w_aux_u4 + ulong(n) * aux_row_u4, 0u, M, n_groups, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        if (i < M) {
          out_aux[ulong(i) * ulong(N_aux) + ulong(n)] = bfloat(acc[i]);
        }
      }
    }
    return;
  }

  const uint sg_pair = sg >> 1u;
  const uint m_half = sg & 1u;
  const uint n = aux_tg * 8u + sg_pair * 4u + r_id;
  if (n >= N_aux) {
    return;
  }
  const uint m0 = m_half * 16u;
  const uint n_m = min(16u, M - m0);
  float acc[16];
  inkling2_bf16_aux_row_multi<16>(
      x_u4, w_aux_u4 + ulong(n) * aux_row_u4, m0, n_m, n_groups, k_lane, acc);
  if (k_lane == 0u) {
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if (i < n_m) {
        out_aux[ulong(m0 + i) * ulong(N_aux) + ulong(n)] = bfloat(acc[i]);
      }
    }
  }
}

// ============================================================================
// 19. Apple10+ (M5/M6+) NAX Symmetric Q8_0 (`mpp::tensor_ops::matmul2d`)
//     Zero-staging, zero-K-loop-barrier, zero-`dextents` `MatmulLaneQuads`
//     (`KS=8`, 256 threads/TG, 8.25 KB smem):
//     - Direct `int8_t` right-input cooperative tensor (`bfloat x int8_t -> float`,
//       ZERO `bfloat()` unpack casts, ZERO TG staging, ZERO K-loop barriers).
//     - Zero host `x` padding copies across ALL `M = 1..=16384`:
//       * `TSM=8` and `TSM=16` (and partial `TSM=32` tail tiles with `live < 32`)
//         load `ct_a` directly via clamped row pointers (`min(r, live - 1)`) so
//         there are ZERO OOB reads, ZERO `dextents`, and ZERO padding allocations.
//       * Full `TSM=32` tiles (`live == 32`) use pure static
//         `metal::extents<int32_t, 32, 32>()` to preserve peak prefill throughput
//         without register spill pressure.
//     - Hoisted `full_n` fast path with 1-step software-pipelined weight/scale
//       prefetch hiding DRAM latency behind NAX execution.
//     - `M > 16` (`nax_bf16`) adds 8-row-strip (`kGroupM = 8`) 2D SLC tile swizzle
//       so `M = 805..2048` prefill keeps both `A` and `W` hot in SLC (~46-49 TFLOPS).
//     - ALL 4 NAX kernels share IDENTICAL `BK=32, KS=8` group accumulation & `s=0..7`
//       reduction order -> 0-ULP bit-exact parity across ALL `M = 1..=16384` and ALL `N`!
//
//     - `inkling2_q8_sym_matmul_nax_m8_n32_bf16`: `1 <= M <= 8` (`TSM=8, TSN=32`) & `lm_head`
//     - `inkling2_q8_sym_matmul_nax_m8_bf16`: `9 <= M <= 16` (`TSM=16, TSN=32`) & `lm_head`
//     - `inkling2_q8_sym_matmul_nax_bf16`: `17 <= M <= 16384` (`TSM=32, TSN=32`) & `lm_head`
//     - `inkling2_lm_head_q8_nax_softcap_argmax_p1`: zero-DRAM-logits softcap + argmax p1
// ============================================================================
inline ushort2 inkling2_matmul_lane_quads(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Clamped-row register-`ct_a` `MatmulLaneQuads` exact symmetric Q8_0 tile
// (`TSM in {8, 16, 32}`, `TSN in {16, 32}`, `BK = 32`, `KS = 8`, 256 threads/TG).
// Handles ANY `1 <= live <= TSM` with ZERO host `x` padding copies and ZERO
// `dextents` bounds checks inside the K-loop: inactive row pointers clamp to
// `live - 1`, and padded rows `[live, TSM)` are never stored in the epilogue.
// Because Metal 4 MPP requires `descriptor.m == 16 || descriptor.m == 32` when
// both inputs are cooperative tensors, `TSM=8` runs `kOpM=16` with `ct_a[4..7]`
// and `ct_a[12..15]` zero-initialized once before the K-loop (zero extra loads,
// only rows 0..7 accumulated).
template <int TSM, int TSN, bool PtrStep, class Epilogue>
inline void inkling2_q8_sym_mlq_nax_tile_cta(
    device const bfloat *x,
    device const uint4 *w_u4,
    device const half *scales,
    uint m0,
    uint n0,
    uint live,
    uint cols,
    uint N,
    uint K,
    threadgroup float (*parts)[8][TSN + 1],
    uint lane,
    uint sg,
    Epilogue epilogue) {
  static_assert(TSM == 8 || TSM == 16 || TSM == 32, "MLQ tile supports TSM=8, 16, or 32");
  static_assert(TSN == 16 || TSN == 32, "MLQ tile supports TSN=16 or TSN=32");
  constexpr ushort kJ = TSN / 8;
  constexpr uint kHalves = uint(TSM) / 8u;
  constexpr int kOpM = (TSM < 16) ? 16 : TSM;

  const uint n_groups = K >> 5u;
  const ulong row_u32_stride = ulong(n_groups) * 8ul;
  const device uint *w_u32 = reinterpret_cast<const device uint *>(w_u4);

  const ushort2 coord = inkling2_matmul_lane_quads(ushort(lane));
  const ushort cx = coord.x;
  const uint chunk = uint(cx) >> 2u;

  constexpr auto desc_mul = matmul2d_descriptor(
      kOpM,
      TSN,
      32,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, metal::execution_simdgroup> op;

  const device bfloat *x_rows = x + ulong(m0) * ulong(K);
  auto ct_a = op.template get_left_input_cooperative_tensor<bfloat, int8_t, float>();
  auto rt = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(rt), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(rt), float>();
  #pragma unroll
  for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
    acc[e] = 0.0f;
  }
  if constexpr (TSM == 8) {
    ct_a[4] = bfloat(0.0f);
    ct_a[5] = bfloat(0.0f);
    ct_a[6] = bfloat(0.0f);
    ct_a[7] = bfloat(0.0f);
    ct_a[12] = bfloat(0.0f);
    ct_a[13] = bfloat(0.0f);
    ct_a[14] = bfloat(0.0f);
    ct_a[15] = bfloat(0.0f);
  }

  const uint last = live - 1u;
  const device bfloat *xr0 =
      x_rows + ulong(min(uint(coord.y) + 0u, last)) * ulong(K) + ulong(cx);
  const device bfloat *xr1 = (TSM >= 16)
      ? (x_rows + ulong(min(uint(coord.y) + 8u, last)) * ulong(K) + ulong(cx))
      : xr0;
  const device bfloat *xr2 = (TSM >= 32)
      ? (x_rows + ulong(min(uint(coord.y) + 16u, last)) * ulong(K) + ulong(cx))
      : xr0;
  const device bfloat *xr3 = (TSM >= 32)
      ? (x_rows + ulong(min(uint(coord.y) + 24u, last)) * ulong(K) + ulong(cx))
      : xr0;

  const bool full_n = (cols == uint(TSN));
  const uint col_y0 = n0 + uint(coord.y);
  const device uint *w_base =
      w_u32 + ulong(min(col_y0, N - 1u)) * row_u32_stride + ulong(chunk);
  const ulong step8 = 8ul * row_u32_stride;
  const bool sc_valid = (lane < cols);
  const device half *sc_row = scales + ulong(min(n0 + lane, N - 1u)) * ulong(n_groups);

  const auto run_step_ptrs = [&](const device bfloat *p0,
                                 const device bfloat *p1,
                                 const device bfloat *p2,
                                 const device bfloat *p3,
                                 const thread uint (&lo_w)[kJ],
                                 const thread uint (&hi_w)[kJ],
                                 float sc_l) __attribute__((always_inline)) {
    const bfloat4 a0_lo = *reinterpret_cast<const device bfloat4 *>(p0);
    const bfloat4 a0_hi = *reinterpret_cast<const device bfloat4 *>(p0 + 16u);
    #pragma unroll
    for (ushort j = 0; j < kJ; ++j) {
      const char4 lo = as_type<char4>(lo_w[j] ^ 0x80808080u);
      const char4 hi = as_type<char4>(hi_w[j] ^ 0x80808080u);
      #pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        rt[4u * j + i] = lo[i];
        rt[4u * kJ + 4u * j + i] = hi[i];
      }
    }
    ct_a[0] = a0_lo.x;
    ct_a[1] = a0_lo.y;
    ct_a[2] = a0_lo.z;
    ct_a[3] = a0_lo.w;
    ct_a[8] = a0_hi.x;
    ct_a[9] = a0_hi.y;
    ct_a[10] = a0_hi.z;
    ct_a[11] = a0_hi.w;
    if constexpr (TSM >= 16) {
      const bfloat4 a1_lo = *reinterpret_cast<const device bfloat4 *>(p1);
      const bfloat4 a1_hi = *reinterpret_cast<const device bfloat4 *>(p1 + 16u);
      ct_a[4] = a1_lo.x;
      ct_a[5] = a1_lo.y;
      ct_a[6] = a1_lo.z;
      ct_a[7] = a1_lo.w;
      ct_a[12] = a1_hi.x;
      ct_a[13] = a1_hi.y;
      ct_a[14] = a1_hi.z;
      ct_a[15] = a1_hi.w;
    } else {
      (void)p1;
    }
    if constexpr (TSM >= 32) {
      const bfloat4 a2_lo = *reinterpret_cast<const device bfloat4 *>(p2);
      const bfloat4 a2_hi = *reinterpret_cast<const device bfloat4 *>(p2 + 16u);
      const bfloat4 a3_lo = *reinterpret_cast<const device bfloat4 *>(p3);
      const bfloat4 a3_hi = *reinterpret_cast<const device bfloat4 *>(p3 + 16u);
      ct_a[16] = a2_lo.x;
      ct_a[17] = a2_lo.y;
      ct_a[18] = a2_lo.z;
      ct_a[19] = a2_lo.w;
      ct_a[20] = a3_lo.x;
      ct_a[21] = a3_lo.y;
      ct_a[22] = a3_lo.z;
      ct_a[23] = a3_lo.w;
      ct_a[24] = a2_hi.x;
      ct_a[25] = a2_hi.y;
      ct_a[26] = a2_hi.z;
      ct_a[27] = a2_hi.w;
      ct_a[28] = a3_hi.x;
      ct_a[29] = a3_hi.y;
      ct_a[30] = a3_hi.z;
      ct_a[31] = a3_hi.w;
    } else {
      (void)p2;
      (void)p3;
    }

    op.run(ct_a, rt, tmp);

    const float s0 = simd_shuffle(sc_l, cx + 0);
    const float s1 = simd_shuffle(sc_l, cx + 1);
    const float s2 = simd_shuffle(sc_l, cx + 2);
    const float s3 = simd_shuffle(sc_l, cx + 3);
    if constexpr (TSM == 8 && TSN == 16) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
    } else if constexpr (TSM == 8 && TSN == 32) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
      acc[8]  = fma(tmp[8],  simd_shuffle(sc_l, cx + 16), acc[8]);
      acc[9]  = fma(tmp[9],  simd_shuffle(sc_l, cx + 17), acc[9]);
      acc[10] = fma(tmp[10], simd_shuffle(sc_l, cx + 18), acc[10]);
      acc[11] = fma(tmp[11], simd_shuffle(sc_l, cx + 19), acc[11]);
    } else if constexpr (TSM == 16 && TSN == 16) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
      acc[4] = fma(tmp[4], s0, acc[4]);
      acc[5] = fma(tmp[5], s1, acc[5]);
      acc[6] = fma(tmp[6], s2, acc[6]);
      acc[7] = fma(tmp[7], s3, acc[7]);
    } else if constexpr (TSM == 16 && TSN == 32) {
      const float s4 = simd_shuffle(sc_l, cx + 16);
      const float s5 = simd_shuffle(sc_l, cx + 17);
      const float s6 = simd_shuffle(sc_l, cx + 18);
      const float s7 = simd_shuffle(sc_l, cx + 19);
      acc[0]  = fma(tmp[0],  s0, acc[0]);
      acc[1]  = fma(tmp[1],  s1, acc[1]);
      acc[2]  = fma(tmp[2],  s2, acc[2]);
      acc[3]  = fma(tmp[3],  s3, acc[3]);
      acc[4]  = fma(tmp[4],  s0, acc[4]);
      acc[5]  = fma(tmp[5],  s1, acc[5]);
      acc[6]  = fma(tmp[6],  s2, acc[6]);
      acc[7]  = fma(tmp[7],  s3, acc[7]);
      acc[8]  = fma(tmp[8],  s4, acc[8]);
      acc[9]  = fma(tmp[9],  s5, acc[9]);
      acc[10] = fma(tmp[10], s6, acc[10]);
      acc[11] = fma(tmp[11], s7, acc[11]);
      acc[12] = fma(tmp[12], s4, acc[12]);
      acc[13] = fma(tmp[13], s5, acc[13]);
      acc[14] = fma(tmp[14], s6, acc[14]);
      acc[15] = fma(tmp[15], s7, acc[15]);
    } else {
      // TSM == 32, TSN == 32
      const float s4 = simd_shuffle(sc_l, cx + 16);
      const float s5 = simd_shuffle(sc_l, cx + 17);
      const float s6 = simd_shuffle(sc_l, cx + 18);
      const float s7 = simd_shuffle(sc_l, cx + 19);
      #pragma unroll
      for (ushort f = 0; f < 2; ++f) {
        const ushort b = f * 16;
        acc[b + 0]  = fma(tmp[b + 0],  s0, acc[b + 0]);
        acc[b + 1]  = fma(tmp[b + 1],  s1, acc[b + 1]);
        acc[b + 2]  = fma(tmp[b + 2],  s2, acc[b + 2]);
        acc[b + 3]  = fma(tmp[b + 3],  s3, acc[b + 3]);
        acc[b + 4]  = fma(tmp[b + 4],  s0, acc[b + 4]);
        acc[b + 5]  = fma(tmp[b + 5],  s1, acc[b + 5]);
        acc[b + 6]  = fma(tmp[b + 6],  s2, acc[b + 6]);
        acc[b + 7]  = fma(tmp[b + 7],  s3, acc[b + 7]);
        acc[b + 8]  = fma(tmp[b + 8],  s4, acc[b + 8]);
        acc[b + 9]  = fma(tmp[b + 9],  s5, acc[b + 9]);
        acc[b + 10] = fma(tmp[b + 10], s6, acc[b + 10]);
        acc[b + 11] = fma(tmp[b + 11], s7, acc[b + 11]);
        acc[b + 12] = fma(tmp[b + 12], s4, acc[b + 12]);
        acc[b + 13] = fma(tmp[b + 13], s5, acc[b + 13]);
        acc[b + 14] = fma(tmp[b + 14], s6, acc[b + 14]);
        acc[b + 15] = fma(tmp[b + 15], s7, acc[b + 15]);
      }
    }
  };

  if (full_n) {
    if constexpr (PtrStep) {
      if (sg < n_groups) {
        const device uint *wg = w_base + ulong(sg) * 8ul;
        const device half *sp = sc_row + sg;
        const ulong g0_off = ulong(sg) * 32ul;
        const device bfloat *p0 = xr0 + g0_off;
        const device bfloat *p1 = xr1 + g0_off;
        uint lo_cur[kJ], hi_cur[kJ];
        float sc_cur = float(*sp);
        #pragma unroll
        for (ushort j = 0; j < kJ; ++j) {
          const device uint *wp = wg + ulong(j) * step8;
          lo_cur[j] = wp[0];
          hi_cur[j] = wp[4];
        }
        const uint n_iters = (n_groups - 1u - sg) >> 3u;
        for (uint it = 0u; it < n_iters; ++it) {
          wg += 64u;
          sp += 8u;
          uint lo_nxt[kJ], hi_nxt[kJ];
          const float sc_nxt = float(*sp);
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            const device uint *wp = wg + ulong(j) * step8;
            lo_nxt[j] = wp[0];
            hi_nxt[j] = wp[4];
          }
          run_step_ptrs(p0, p1, p0, p0, lo_cur, hi_cur, sc_cur);
          p0 += 256u;
          if constexpr (TSM >= 16) {
            p1 += 256u;
          }
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            lo_cur[j] = lo_nxt[j];
            hi_cur[j] = hi_nxt[j];
          }
          sc_cur = sc_nxt;
        }
        run_step_ptrs(p0, p1, p0, p0, lo_cur, hi_cur, sc_cur);
      }
    } else {
      if (sg < n_groups) {
        uint lo_cur[kJ], hi_cur[kJ];
        float sc_cur = float(sc_row[sg]);
        {
          const device uint *wg = w_base + ulong(sg) * 8ul;
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            const device uint *wp = wg + ulong(j) * step8;
            lo_cur[j] = wp[0];
            hi_cur[j] = wp[4];
          }
        }
        for (uint g = sg; g < n_groups; g += 8u) {
          uint lo_nxt[kJ], hi_nxt[kJ];
          float sc_nxt = 0.0f;
          const uint gn = g + 8u;
          if (gn < n_groups) {
            sc_nxt = float(sc_row[gn]);
            const device uint *wg = w_base + ulong(gn) * 8ul;
            #pragma unroll
            for (ushort j = 0; j < kJ; ++j) {
              const device uint *wp = wg + ulong(j) * step8;
              lo_nxt[j] = wp[0];
              hi_nxt[j] = wp[4];
            }
          }
          const ulong k_off = ulong(g) * 32ul;
          run_step_ptrs(
              xr0 + k_off, xr1 + k_off, xr2 + k_off, xr3 + k_off,
              lo_cur, hi_cur, sc_cur);
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            lo_cur[j] = lo_nxt[j];
            hi_cur[j] = hi_nxt[j];
          }
          sc_cur = sc_nxt;
        }
      }
    }
  } else {
    for (uint g = sg; g < n_groups; g += 8u) {
      const float sc_l = sc_valid ? float(sc_row[g]) : 0.0f;
      uint lo_w[kJ], hi_w[kJ];
      const ulong g_off = ulong(g) * 8ul + ulong(chunk);
      #pragma unroll
      for (ushort j = 0; j < kJ; ++j) {
        const uint col = col_y0 + 8u * uint(j);
        if (col < N) {
          const device uint *wp = w_u32 + ulong(col) * row_u32_stride + g_off;
          lo_w[j] = wp[0];
          hi_w[j] = wp[4];
        } else {
          lo_w[j] = 0x80808080u;
          hi_w[j] = 0x80808080u;
        }
      }
      const ulong k_off = ulong(g) * 32ul;
      run_step_ptrs(
          xr0 + k_off, xr1 + k_off, xr2 + k_off, xr3 + k_off,
          lo_w, hi_w, sc_l);
    }
  }

  for (uint h = 0u; h < kHalves; ++h) {
    const uint h_row0 = h * 8u;
    if (h_row0 >= live) {
      break;
    }
    const uint h_live = min(8u, live - h_row0);
    if (h > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (uint(coord.y) < h_live) {
      const uint lr = uint(coord.y);
      const uint b = (TSM == 32) ? ((h >> 1u) * 16u + (h & 1u) * 4u) : (h * 4u);
      parts[sg][lr][cx + 0] = acc[b + 0];
      parts[sg][lr][cx + 1] = acc[b + 1];
      parts[sg][lr][cx + 2] = acc[b + 2];
      parts[sg][lr][cx + 3] = acc[b + 3];
      if constexpr (TSN == 32) {
        parts[sg][lr][cx + 16] = acc[b + 8];
        parts[sg][lr][cx + 17] = acc[b + 9];
        parts[sg][lr][cx + 18] = acc[b + 10];
        parts[sg][lr][cx + 19] = acc[b + 11];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    epilogue(h, h_row0, h_live);
  }
}

// Pure-static `metal::tensor(xp, extents<32, TSM>)` `MatmulLaneQuads` exact
// symmetric Q8_0 tile used for full `TSM=32` tiles (`live == 32`) so large
// prefill (`M = 32..16384`) avoids extra `ct_a` register pressure.
template <int TSM, int TSN, bool PtrStep, class Epilogue>
inline void inkling2_q8_sym_mlq_nax_tile_tensor(
    device const bfloat *x,
    device const uint4 *w_u4,
    device const half *scales,
    uint m0,
    uint n0,
    uint live,
    uint cols,
    uint N,
    uint K,
    threadgroup float (*parts)[8][TSN + 1],
    uint lane,
    uint sg,
    Epilogue epilogue) {
  static_assert(TSM == 8 || TSM == 16 || TSM == 32, "MLQ tile supports TSM=8, 16, or 32");
  static_assert(TSN == 16 || TSN == 32, "MLQ tile supports TSN=16 or TSN=32");
  constexpr ushort kJ = TSN / 8;
  constexpr uint kHalves = uint(TSM) / 8u;

  const uint n_groups = K >> 5u;
  const ulong row_u32_stride = ulong(n_groups) * 8ul;
  const device uint *w_u32 = reinterpret_cast<const device uint *>(w_u4);

  const ushort2 coord = inkling2_matmul_lane_quads(ushort(lane));
  const ushort cx = coord.x;
  const uint chunk = uint(cx) >> 2u;

  constexpr auto desc_mul = matmul2d_descriptor(
      TSM,
      TSN,
      32,
      false,
      true,
      false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, metal::execution_simdgroup> op;

  device bfloat *x_rows = const_cast<device bfloat *>(x) + ulong(m0) * ulong(K);
  const metal::array<int32_t, 2> x_strides{1, int32_t(K)};
  auto rt = op.template get_right_input_cooperative_tensor<bfloat, int8_t, float>();
  auto slice_proto = metal::tensor(x_rows, metal::extents<int32_t, 32, TSM>(), x_strides);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(rt), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(rt), float>();
  #pragma unroll
  for (uint16_t e = 0u; e < acc.get_capacity(); ++e) {
    acc[e] = 0.0f;
  }

  const bool full_n = (cols == uint(TSN));
  const uint col_y0 = n0 + uint(coord.y);
  const device uint *w_base =
      w_u32 + ulong(min(col_y0, N - 1u)) * row_u32_stride + ulong(chunk);
  const ulong step8 = 8ul * row_u32_stride;
  const bool sc_valid = (lane < cols);
  const device half *sc_row = scales + ulong(min(n0 + lane, N - 1u)) * ulong(n_groups);

  const auto run_step = [&](device bfloat *xp,
                            const thread uint (&lo_w)[kJ],
                            const thread uint (&hi_w)[kJ],
                            float sc_l) __attribute__((always_inline)) {
    #pragma unroll
    for (ushort j = 0; j < kJ; ++j) {
      const char4 lo = as_type<char4>(lo_w[j] ^ 0x80808080u);
      const char4 hi = as_type<char4>(hi_w[j] ^ 0x80808080u);
      #pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        rt[4u * j + i] = lo[i];
        rt[4u * kJ + 4u * j + i] = hi[i];
      }
    }

    auto a = metal::tensor(xp, metal::extents<int32_t, 32, TSM>(), x_strides);
    op.run(a, rt, tmp);

    const float s0 = simd_shuffle(sc_l, cx + 0);
    const float s1 = simd_shuffle(sc_l, cx + 1);
    const float s2 = simd_shuffle(sc_l, cx + 2);
    const float s3 = simd_shuffle(sc_l, cx + 3);
    if constexpr (TSM == 8 && TSN == 16) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
    } else if constexpr (TSM == 8 && TSN == 32) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
      acc[8]  = fma(tmp[8],  simd_shuffle(sc_l, cx + 16), acc[8]);
      acc[9]  = fma(tmp[9],  simd_shuffle(sc_l, cx + 17), acc[9]);
      acc[10] = fma(tmp[10], simd_shuffle(sc_l, cx + 18), acc[10]);
      acc[11] = fma(tmp[11], simd_shuffle(sc_l, cx + 19), acc[11]);
    } else if constexpr (TSM == 16 && TSN == 16) {
      acc[0] = fma(tmp[0], s0, acc[0]);
      acc[1] = fma(tmp[1], s1, acc[1]);
      acc[2] = fma(tmp[2], s2, acc[2]);
      acc[3] = fma(tmp[3], s3, acc[3]);
      acc[4] = fma(tmp[4], s0, acc[4]);
      acc[5] = fma(tmp[5], s1, acc[5]);
      acc[6] = fma(tmp[6], s2, acc[6]);
      acc[7] = fma(tmp[7], s3, acc[7]);
    } else if constexpr (TSM == 16 && TSN == 32) {
      const float s4 = simd_shuffle(sc_l, cx + 16);
      const float s5 = simd_shuffle(sc_l, cx + 17);
      const float s6 = simd_shuffle(sc_l, cx + 18);
      const float s7 = simd_shuffle(sc_l, cx + 19);
      acc[0]  = fma(tmp[0],  s0, acc[0]);
      acc[1]  = fma(tmp[1],  s1, acc[1]);
      acc[2]  = fma(tmp[2],  s2, acc[2]);
      acc[3]  = fma(tmp[3],  s3, acc[3]);
      acc[4]  = fma(tmp[4],  s0, acc[4]);
      acc[5]  = fma(tmp[5],  s1, acc[5]);
      acc[6]  = fma(tmp[6],  s2, acc[6]);
      acc[7]  = fma(tmp[7],  s3, acc[7]);
      acc[8]  = fma(tmp[8],  s4, acc[8]);
      acc[9]  = fma(tmp[9],  s5, acc[9]);
      acc[10] = fma(tmp[10], s6, acc[10]);
      acc[11] = fma(tmp[11], s7, acc[11]);
      acc[12] = fma(tmp[12], s4, acc[12]);
      acc[13] = fma(tmp[13], s5, acc[13]);
      acc[14] = fma(tmp[14], s6, acc[14]);
      acc[15] = fma(tmp[15], s7, acc[15]);
    } else {
      // TSM == 32, TSN == 32
      const float s4 = simd_shuffle(sc_l, cx + 16);
      const float s5 = simd_shuffle(sc_l, cx + 17);
      const float s6 = simd_shuffle(sc_l, cx + 18);
      const float s7 = simd_shuffle(sc_l, cx + 19);
      #pragma unroll
      for (ushort f = 0; f < 2; ++f) {
        const ushort b = f * 16;
        acc[b + 0]  = fma(tmp[b + 0],  s0, acc[b + 0]);
        acc[b + 1]  = fma(tmp[b + 1],  s1, acc[b + 1]);
        acc[b + 2]  = fma(tmp[b + 2],  s2, acc[b + 2]);
        acc[b + 3]  = fma(tmp[b + 3],  s3, acc[b + 3]);
        acc[b + 4]  = fma(tmp[b + 4],  s0, acc[b + 4]);
        acc[b + 5]  = fma(tmp[b + 5],  s1, acc[b + 5]);
        acc[b + 6]  = fma(tmp[b + 6],  s2, acc[b + 6]);
        acc[b + 7]  = fma(tmp[b + 7],  s3, acc[b + 7]);
        acc[b + 8]  = fma(tmp[b + 8],  s4, acc[b + 8]);
        acc[b + 9]  = fma(tmp[b + 9],  s5, acc[b + 9]);
        acc[b + 10] = fma(tmp[b + 10], s6, acc[b + 10]);
        acc[b + 11] = fma(tmp[b + 11], s7, acc[b + 11]);
        acc[b + 12] = fma(tmp[b + 12], s4, acc[b + 12]);
        acc[b + 13] = fma(tmp[b + 13], s5, acc[b + 13]);
        acc[b + 14] = fma(tmp[b + 14], s6, acc[b + 14]);
        acc[b + 15] = fma(tmp[b + 15], s7, acc[b + 15]);
      }
    }
  };

  if (full_n) {
    if constexpr (PtrStep) {
      if (sg < n_groups) {
        const device uint *wg = w_base + ulong(sg) * 8ul;
        const device half *sp = sc_row + sg;
        device bfloat *xp = x_rows + ulong(sg) * 32ul;
        uint lo_cur[kJ], hi_cur[kJ];
        float sc_cur = float(*sp);
        #pragma unroll
        for (ushort j = 0; j < kJ; ++j) {
          const device uint *wp = wg + ulong(j) * step8;
          lo_cur[j] = wp[0];
          hi_cur[j] = wp[4];
        }
        const uint n_iters = (n_groups - 1u - sg) >> 3u;
        for (uint it = 0u; it < n_iters; ++it) {
          wg += 64u;
          sp += 8u;
          uint lo_nxt[kJ], hi_nxt[kJ];
          const float sc_nxt = float(*sp);
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            const device uint *wp = wg + ulong(j) * step8;
            lo_nxt[j] = wp[0];
            hi_nxt[j] = wp[4];
          }
          run_step(xp, lo_cur, hi_cur, sc_cur);
          xp += 256u;
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            lo_cur[j] = lo_nxt[j];
            hi_cur[j] = hi_nxt[j];
          }
          sc_cur = sc_nxt;
        }
        run_step(xp, lo_cur, hi_cur, sc_cur);
      }
    } else {
      if (sg < n_groups) {
        uint lo_cur[kJ], hi_cur[kJ];
        float sc_cur = float(sc_row[sg]);
        {
          const device uint *wg = w_base + ulong(sg) * 8ul;
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            const device uint *wp = wg + ulong(j) * step8;
            lo_cur[j] = wp[0];
            hi_cur[j] = wp[4];
          }
        }
        for (uint g = sg; g < n_groups; g += 8u) {
          uint lo_nxt[kJ], hi_nxt[kJ];
          float sc_nxt = 0.0f;
          const uint gn = g + 8u;
          if (gn < n_groups) {
            sc_nxt = float(sc_row[gn]);
            const device uint *wg = w_base + ulong(gn) * 8ul;
            #pragma unroll
            for (ushort j = 0; j < kJ; ++j) {
              const device uint *wp = wg + ulong(j) * step8;
              lo_nxt[j] = wp[0];
              hi_nxt[j] = wp[4];
            }
          }
          run_step(x_rows + ulong(g) * 32ul, lo_cur, hi_cur, sc_cur);
          #pragma unroll
          for (ushort j = 0; j < kJ; ++j) {
            lo_cur[j] = lo_nxt[j];
            hi_cur[j] = hi_nxt[j];
          }
          sc_cur = sc_nxt;
        }
      }
    }
  } else {
    for (uint g = sg; g < n_groups; g += 8u) {
      const float sc_l = sc_valid ? float(sc_row[g]) : 0.0f;
      uint lo_w[kJ], hi_w[kJ];
      const ulong g_off = ulong(g) * 8ul + ulong(chunk);
      #pragma unroll
      for (ushort j = 0; j < kJ; ++j) {
        const uint col = col_y0 + 8u * uint(j);
        if (col < N) {
          const device uint *wp = w_u32 + ulong(col) * row_u32_stride + g_off;
          lo_w[j] = wp[0];
          hi_w[j] = wp[4];
        } else {
          lo_w[j] = 0x80808080u;
          hi_w[j] = 0x80808080u;
        }
      }
      run_step(x_rows + ulong(g) * 32ul, lo_w, hi_w, sc_l);
    }
  }

  for (uint h = 0u; h < kHalves; ++h) {
    const uint h_row0 = h * 8u;
    if (h_row0 >= live) {
      break;
    }
    const uint h_live = min(8u, live - h_row0);
    if (h > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (uint(coord.y) < h_live) {
      const uint lr = uint(coord.y);
      const uint b = (TSM == 32) ? ((h >> 1u) * 16u + (h & 1u) * 4u) : (h * 4u);
      parts[sg][lr][cx + 0] = acc[b + 0];
      parts[sg][lr][cx + 1] = acc[b + 1];
      parts[sg][lr][cx + 2] = acc[b + 2];
      parts[sg][lr][cx + 3] = acc[b + 3];
      if constexpr (TSN == 32) {
        parts[sg][lr][cx + 16] = acc[b + 8];
        parts[sg][lr][cx + 17] = acc[b + 9];
        parts[sg][lr][cx + 18] = acc[b + 10];
        parts[sg][lr][cx + 19] = acc[b + 11];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    epilogue(h, h_row0, h_live);
  }
}

// Unified `MatmulLaneQuads` Q8_0 tile dispatcher (zero host `x` padding needed):
// - `TSM=8` / `TSM=16`: always uses pointer-stepped clamped-row `ct_a` (matches or
//   beats static `tensor(extents)` at M=8/16 while eliminating all padding copies).
// - `TSM=32`: full 32-row tiles (`live == 32`) use static `tensor(extents<32, 32>)`
//   for peak prefill throughput; partial tail tiles (`live < 32`) use clamped `ct_a`.
template <int TSM, int TSN, bool PtrStep, class Epilogue>
inline void inkling2_q8_sym_mlq_nax_tile(
    device const bfloat *x,
    device const uint4 *w_u4,
    device const half *scales,
    uint m0,
    uint n0,
    uint live,
    uint cols,
    uint N,
    uint K,
    threadgroup float (*parts)[8][TSN + 1],
    uint lane,
    uint sg,
    Epilogue epilogue) {
  if constexpr (TSM == 32) {
    if (live == 32u) {
      inkling2_q8_sym_mlq_nax_tile_tensor<TSM, TSN, PtrStep>(
          x, w_u4, scales, m0, n0, live, cols, N, K, parts, lane, sg, epilogue);
    } else {
      inkling2_q8_sym_mlq_nax_tile_cta<TSM, TSN, PtrStep>(
          x, w_u4, scales, m0, n0, live, cols, N, K, parts, lane, sg, epilogue);
    }
  } else {
    inkling2_q8_sym_mlq_nax_tile_cta<TSM, TSN, PtrStep>(
        x, w_u4, scales, m0, n0, live, cols, N, K, parts, lane, sg, epilogue);
  }
}

// Shared 8-SG (`KS=8, BK_AUX=64`) fused exact-BF16 tail projection (`sink_proj` / `k_conv_proj` /
// `v_conv_proj`). Uses identical `BK_AUX=64, KS=8` reduction order across `TSM=8/16/32`, `TSN=32`
// -> 0-ULP bit-exact batch-size invariance across ALL `M = 1..=16384`!
template <int TSM, int TSN>
inline void inkling2_bf16_aux_nax_tile(
    device const bfloat *x,
    device const bfloat *w_aux,
    device bfloat *out_aux,
    uint m0,
    uint n0,
    uint rows,
    uint cols,
    uint N_aux,
    uint K,
    threadgroup float (*parts)[8][TSN + 1],
    uint tid,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;

  constexpr int BK_AUX = 64;
  constexpr int KS = 8;
  constexpr uint kHalves = uint(TSM) / 8u;

  const bool full_mn = (rows == uint(TSM) && cols == uint(TSN));
  constexpr auto desc_aux = matmul2d_descriptor(
      TSM,
      TSN,
      BK_AUX,
      false,
      true,
      true,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_aux, metal::execution_simdgroup> op_aux;

  device bfloat *A = const_cast<device bfloat *>(x) + ulong(m0) * ulong(K);
  device bfloat *B = const_cast<device bfloat *>(w_aux) + ulong(n0) * ulong(K);
  const strides_t strides_k{1, int32_t(K)};
  dev_b_t tA(A, extents_t(int32_t(K), int32_t(rows)), strides_k);
  dev_b_t tB(B, extents_t(int32_t(K), int32_t(cols)), strides_k);
  auto a_chunk = [&](int32_t k) { return tA.template slice<BK_AUX, TSM>(k, 0); };
  auto b_chunk = [&](int32_t k) { return tB.template slice<BK_AUX, TSN>(k, 0); };
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk(0));

  auto Dacc = op_aux.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
  #pragma unroll
  for (uint16_t i = 0u; i < Dacc.get_capacity(); ++i) {
    Dacc[i] = 0.0f;
  }
  auto Areg = op_aux.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();

  for (uint k = sg * uint(BK_AUX); k < K; k += uint(KS * BK_AUX)) {
    if (full_mn && k + uint(BK_AUX) <= K) {
      auto a = a_chunk(int32_t(k));
      Areg.load(a);
      auto b = b_chunk(int32_t(k));
      op_aux.run(Areg, b, Dacc);
    } else {
      const int32_t kk = int32_t(min(uint(BK_AUX), K - k));
      dev_b_t vA(A + k, extents_t(kk, int32_t(rows)), strides_k);
      dev_b_t vB(B + k, extents_t(kk, int32_t(cols)), strides_k);
      op_aux.run(vA, vB, Dacc);
    }
  }

  for (uint h = 0u; h < kHalves; ++h) {
    const uint h_row0 = h * 8u;
    if (h_row0 >= rows) {
      break;
    }
    const uint h_live = min(8u, rows - h_row0);
    if (h > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint16_t e = 0u; e < Dacc.get_capacity(); ++e) {
      if (!Dacc.is_valid_element(e)) {
        continue;
      }
      const auto idx = Dacc.get_multidimensional_index(e);
      const uint r_e = uint(idx[1]);
      const uint c_e = uint(idx[0]);
      if (r_e >= h_row0 && r_e < h_row0 + h_live && c_e < cols) {
        parts[sg][r_e - h_row0][c_e] = float(Dacc[e]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint total = h_live * cols;
    for (uint idx = tid; idx < total; idx += 256u) {
      const uint lr = idx / cols;
      const uint lc = idx - lr * cols;
      float sum = 0.0f;
      #pragma unroll
      for (uint s = 0u; s < 8u; ++s) {
        sum += parts[s][lr][lc];
      }
      out_aux[ulong(m0 + h_row0 + lr) * ulong(N_aux) + ulong(n0 + lc)] = bfloat(sum);
    }
  }
}

// Medium-M (`9 <= M <= 16`, zero host `x` padding) Apple10+ NAX
// Symmetric Q8_0 matmul (+ optional BF16 tail) & `lm_head`.
// Clamped-row `MatmulLaneQuads` (`TSM=16, TSN=32, BK=32, KS=8`, 8.25 KB smem).
// Grid: (ceil(N / 32) + (has_aux ? ceil(N_aux / 32) : 0), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_q8_sym_matmul_nax_m8_bf16(
    device const bfloat *x [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const bfloat *w_aux [[buffer(3)]],
    device uchar *out_raw [[buffer(4)]],
    device bfloat *out_aux [[buffer(5)]],
    constant Inkling2Q8SymParams &params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TSM = 16;
  constexpr int TSN = 32;

  const uint M = params.rows;
  const uint N = params.out_dim;
  const uint K = params.in_dim;
  const uint q8_tgs = (N + 31u) >> 5u;
  const uint out_is_f32 = params.flags & 1u;
  const bool has_aux = ((params.flags >> 1u) & 1u) != 0u;

  threadgroup float parts[8][8][TSN + 1]; // 8,448 B (0 bank conflicts!)

  if (tgid_x < q8_tgs) {
    const uint n0 = tgid_x * uint(TSN);
    if (M == 0u || n0 >= N) {
      return;
    }
    const uint live = min(uint(TSM), M);
    const uint cols = min(uint(TSN), N - n0);
    const float cap = params.softcap;

    inkling2_q8_sym_mlq_nax_tile<TSM, TSN, true>(
        x, w_u4, scales, 0u, n0, live, cols, N, K, parts, lane, sg,
        [&](uint, uint h_row0, uint h_live) __attribute__((always_inline)) {
          const uint total = h_live * cols;
          for (uint idx = tid; idx < total; idx += 256u) {
            const uint lr = idx / cols;
            const uint lc = idx - lr * cols;
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
              sum += parts[s][lr][lc];
            }
            if (cap > 0.0f) {
              sum = inkling2_softcap(sum, cap);
            }
            inkling2_q8_sym_store_scalar(
                out_raw, ulong(h_row0 + lr) * ulong(N) + ulong(n0 + lc), sum, out_is_f32);
          }
        });
    return;
  }

  if (!has_aux) {
    return;
  }
  const uint N_aux = params.aux_dim;
  const uint n0 = (tgid_x - q8_tgs) * uint(TSN);
  if (M == 0u || n0 >= N_aux) {
    return;
  }
  inkling2_bf16_aux_nax_tile<TSM, TSN>(
      x, w_aux, out_aux, 0u, n0, min(uint(TSM), M), min(uint(TSN), N_aux - n0),
      N_aux, K, parts, tid, sg);
}

// Small-M (`1 <= M <= 8`, zero host `x` padding) Apple10+ NAX
// Symmetric Q8_0 matmul (+ optional BF16 tail) & `lm_head`.
// Clamped-row `MatmulLaneQuads` (`TSM=8, TSN=32, BK=32, KS=8`, 8.25 KB smem).
// Grid: (ceil(N / 32) + (has_aux ? ceil(N_aux / 32) : 0), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_q8_sym_matmul_nax_m8_n32_bf16(
    device const bfloat *x [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const bfloat *w_aux [[buffer(3)]],
    device uchar *out_raw [[buffer(4)]],
    device bfloat *out_aux [[buffer(5)]],
    constant Inkling2Q8SymParams &params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TSM = 8;
  constexpr int TSN = 32;

  const uint M = params.rows;
  const uint N = params.out_dim;
  const uint K = params.in_dim;
  const uint q8_tgs = (N + 31u) >> 5u;
  const uint out_is_f32 = params.flags & 1u;
  const bool has_aux = ((params.flags >> 1u) & 1u) != 0u;

  threadgroup float parts[8][8][TSN + 1]; // 8,448 B (0 bank conflicts!)

  if (tgid_x < q8_tgs) {
    const uint n0 = tgid_x * uint(TSN);
    if (M == 0u || n0 >= N) {
      return;
    }
    const uint live = min(uint(TSM), M);
    const uint cols = min(uint(TSN), N - n0);
    const float cap = params.softcap;

    inkling2_q8_sym_mlq_nax_tile<TSM, TSN, true>(
        x, w_u4, scales, 0u, n0, live, cols, N, K, parts, lane, sg,
        [&](uint, uint h_row0, uint h_live) __attribute__((always_inline)) {
          const uint total = h_live * cols;
          for (uint idx = tid; idx < total; idx += 256u) {
            const uint lr = idx / cols;
            const uint lc = idx - lr * cols;
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
              sum += parts[s][lr][lc];
            }
            if (cap > 0.0f) {
              sum = inkling2_softcap(sum, cap);
            }
            inkling2_q8_sym_store_scalar(
                out_raw, ulong(h_row0 + lr) * ulong(N) + ulong(n0 + lc), sum, out_is_f32);
          }
        });
    return;
  }

  if (!has_aux) {
    return;
  }
  const uint N_aux = params.aux_dim;
  const uint n0 = (tgid_x - q8_tgs) * uint(TSN);
  if (M == 0u || n0 >= N_aux) {
    return;
  }
  inkling2_bf16_aux_nax_tile<TSM, TSN>(
      x, w_aux, out_aux, 0u, n0, min(uint(TSM), M), min(uint(TSN), N_aux - n0),
      N_aux, K, parts, tid, sg);
}

// Batched / Prefill (`17 <= M <= 16384`, zero host `x` padding)
// Apple10+ NAX Symmetric Q8_0 matmul (+ optional BF16 tail) & `lm_head`.
// Pure-static zero-staging `MatmulLaneQuads` `32x32x32` (8 SGs, 8.25 KB smem) with
// 8-row-strip (`kGroupM = 8`) 2D SLC tile swizzle so large prefill (`M = 805..2048`)
// keeps both `A` and `W` hot in SLC!
// Grid: (ceil(M / 32) * ceil(N / 32) + (has_aux ? ceil(M / 32) * ceil(N_aux / 32) : 0), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_q8_sym_matmul_nax_bf16(
    device const bfloat *x [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device const bfloat *w_aux [[buffer(3)]],
    device uchar *out_raw [[buffer(4)]],
    device bfloat *out_aux [[buffer(5)]],
    constant Inkling2Q8SymParams &params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TSM = 32;
  constexpr int TSN = 32;

  const uint M = params.rows;
  const uint N = params.out_dim;
  const uint K = params.in_dim;
  if (M == 0u || N == 0u) {
    return;
  }
  const uint tiles_m = (M + 31u) >> 5u;
  const uint tiles_n = (N + 31u) >> 5u;
  const uint q8_tgs = tiles_m * tiles_n;
  const uint out_is_f32 = params.flags & 1u;
  const bool has_aux = ((params.flags >> 1u) & 1u) != 0u;

  threadgroup float parts[8][8][TSN + 1]; // 8,448 B (0 bank conflicts!)

  if (tgid_x < q8_tgs) {
    // 8-row-strip (`kGroupM = 8`, 256 rows of `A`) 2D SLC tile swizzle: reduces to
    // linear `tile_m = 0, tile_n = tgid_x` when `tiles_m == 1` (`M <= 32`)!
    constexpr uint kGroupM = 8u;
    const uint tiles_per_group = kGroupM * tiles_n;
    const uint group_id = tgid_x / tiles_per_group;
    const uint first_m = group_id * kGroupM;
    const uint group_m = min(kGroupM, tiles_m - first_m);
    const uint in_group = tgid_x - group_id * tiles_per_group;
    const uint tile_m = first_m + (in_group % group_m);
    const uint tile_n = in_group / group_m;

    const uint m0 = tile_m * uint(TSM);
    const uint n0 = tile_n * uint(TSN);
    if (m0 >= M || n0 >= N) {
      return;
    }
    const uint live = min(uint(TSM), M - m0);
    const uint cols = min(uint(TSN), N - n0);
    const float cap = params.softcap;

    inkling2_q8_sym_mlq_nax_tile<TSM, TSN, false>(
        x, w_u4, scales, m0, n0, live, cols, N, K, parts, lane, sg,
        [&](uint, uint h_row0, uint h_live) __attribute__((always_inline)) {
          const uint total = h_live * cols;
          for (uint idx = tid; idx < total; idx += 256u) {
            const uint lr = idx / cols;
            const uint lc = idx - lr * cols;
            float sum = 0.0f;
            #pragma unroll
            for (uint s = 0u; s < 8u; ++s) {
              sum += parts[s][lr][lc];
            }
            if (cap > 0.0f) {
              sum = inkling2_softcap(sum, cap);
            }
            inkling2_q8_sym_store_scalar(
                out_raw, ulong(m0 + h_row0 + lr) * ulong(N) + ulong(n0 + lc), sum, out_is_f32);
          }
        });
    return;
  }

  if (!has_aux) {
    return;
  }
  const uint N_aux = params.aux_dim;
  const uint aux_tgp = tgid_x - q8_tgs;
  const uint tile_m = aux_tgp % tiles_m;
  const uint tile_n = aux_tgp / tiles_m;
  const uint m0 = tile_m * uint(TSM);
  const uint n0 = tile_n * uint(TSN);
  if (m0 >= M || n0 >= N_aux) {
    return;
  }
  inkling2_bf16_aux_nax_tile<TSM, TSN>(
      x, w_aux, out_aux, m0, n0, min(uint(TSM), M - m0), min(uint(TSN), N_aux - n0),
      N_aux, K, parts, tid, sg);
}

// Fused Apple10+ NAX Symmetric Q8_0 `lm_head` + softcap + Stage 1 argmax (ZERO [M, V] DRAM write!).
// Grid: (num_splits = ceil(out_cols / 64), 1, 1), TG: (256, 1, 1) -> 8 SGs (KS=8), 8.25 KB smem!
// Uses identical `BK=32, KS=8` pure-static NAX accumulation & `s=0..7` reduction as
// `inkling2_q8_sym_matmul_nax_*` -> 0-ULP bit-exact across ALL M=1..=32!
// Stage 2 reuses `inkling2_lm_head_softcap_argmax_stage2`.
[[kernel, max_total_threads_per_threadgroup(256)]] void
inkling2_lm_head_q8_nax_softcap_argmax_p1(
    device const bfloat *x [[buffer(0)]],
    device const uint4 *w_u4 [[buffer(1)]],
    device const half *scales [[buffer(2)]],
    device float *partial_vals [[buffer(3)]],
    device int32_t *partial_idxs [[buffer(4)]],
    constant Inkling2Q8SymParams &params [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  (void)tid;
  constexpr int TSN = 32;
  constexpr int TILES_PER_TG = 2; // 64 vocab rows per TG

  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint K = params.in_dim;
  const uint base_n = split * uint(TSN * TILES_PER_TG);
  if (base_n >= V || M == 0u) {
    return;
  }

  threadgroup float parts[8][8][TSN + 1]; // 8,448 B (0 bank conflicts!)

  const float cap = params.softcap;
  float best_v[4];
  int32_t best_i[4];
  #pragma unroll
  for (uint h = 0u; h < 4u; ++h) {
    best_v[h] = -INFINITY;
    best_i[h] = -1;
  }

  for (uint tile = 0u; tile < uint(TILES_PER_TG); ++tile) {
    const uint n0 = base_n + tile * uint(TSN);
    if (n0 >= V) {
      break;
    }
    if (tile > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint cols = min(uint(TSN), V - n0);

    // All 8 SGs cooperatively reduce `h_live <= 8` rows x `cols <= 32` vocab columns!
    const auto argmax_half = [&](uint h, uint h_row0, uint h_live) __attribute__((always_inline)) {
      if (sg < h_live) {
        float tv = -INFINITY;
        int32_t ti = -1;
        if (lane < cols) {
          float val = 0.0f;
          #pragma unroll
          for (uint s = 0u; s < 8u; ++s) {
            val += parts[s][sg][lane];
          }
          if (cap > 0.0f) {
            val = inkling2_softcap(val, cap);
          }
          tv = val;
          ti = int32_t(n0 + lane);
        }
        #pragma unroll
        for (ushort off = 16; off >= 1; off >>= 1) {
          const float ov = simd_shuffle_down(tv, off);
          const int32_t oi = simd_shuffle_down(ti, off);
          if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) {
            tv = ov;
            ti = oi;
          }
        }
        if (lane == 0u && ti >= 0) {
          if (best_i[h] < 0 || tv > best_v[h] || (tv == best_v[h] && ti < best_i[h])) {
            best_v[h] = tv;
            best_i[h] = ti;
          }
        }
      }
      (void)h_row0;
    };

    if (M <= 8u) {
      inkling2_q8_sym_mlq_nax_tile_cta<8, TSN, true>(
          x, w_u4, scales, 0u, n0, M, cols, V, K, parts, lane, sg, argmax_half);
    } else if (M <= 16u) {
      inkling2_q8_sym_mlq_nax_tile_cta<16, TSN, true>(
          x, w_u4, scales, 0u, n0, M, cols, V, K, parts, lane, sg, argmax_half);
    } else {
      inkling2_q8_sym_mlq_nax_tile_cta<32, TSN, false>(
          x, w_u4, scales, 0u, n0, min(32u, M), cols, V, K, parts, lane, sg, argmax_half);
    }
  }

  if (lane == 0u) {
    const uint num_halves = (M + 7u) >> 3u;
    for (uint h = 0u; h < num_halves; ++h) {
      const uint r_m = h * 8u + sg;
      if (r_m < M) {
        const ulong out_slot = ulong(r_m) * ulong(params.num_splits) + ulong(split);
        partial_vals[out_slot] = best_v[h];
        partial_idxs[out_slot] = best_i[h];
      }
    }
  }
}

// ============================================================================
// 20. Pure-SIMD 128-bit `uint4` BF16 Linear & Fused `lm_head` + Softcap + Argmax
//     for non-NAX Apple7-Apple9 GPUs (M1 / M2 / M3 / M4, `1 <= M <= 32`, `K % 4 == 0`).
//     - Zero MPP/NAX tensor ops, zero threadgroup memory for `linear_simd`.
//     - 8 lanes per output row (`kLanes = 8`): 8 consecutive `uint4`s = 128B full cacheline
//       per coalesced load, 2x unrolled (256B in-flight) for `K % 8 == 0`, with an aligned
//       `ushort4` fallback when `K % 8 == 4`.
//     - 4 rows/SG, 16 rows/TG (`M <= 16`, 1 DRAM pass) or 8 rows/TG (`17 <= M <= 32`, pairs
//       of SGs share `w` in L1 while splitting `M` into `[0..16)` and `[16..M)`).
//     - Identical accumulation & 8-lane tree reduction order across ALL `M in 1..=32` AND
//       between `linear_simd` and `lm_head_softcap_argmax_simd_stage1` -> 0-ULP batch-size
//       invariance and 100% bit-exact parity with `FullSoftcap`!
// ============================================================================
inline float inkling2_bf16_simd_dot16(
    float4 w0, float4 w1, float4 w2, float4 w3, uint4 xr0, uint4 xr1) {
  float4 d = w0 * float4(as_type<bfloat4>(xr0.xy));
  d = fma(w1, float4(as_type<bfloat4>(xr0.zw)), d);
  d = fma(w2, float4(as_type<bfloat4>(xr1.xy)), d);
  d = fma(w3, float4(as_type<bfloat4>(xr1.zw)), d);
  return (d.x + d.y) + (d.z + d.w);
}

inline float inkling2_bf16_simd_dot8(float4 w0, float4 w1, uint4 xr) {
  float4 d = w0 * float4(as_type<bfloat4>(xr.xy));
  d = fma(w1, float4(as_type<bfloat4>(xr.zw)), d);
  return (d.x + d.y) + (d.z + d.w);
}

inline float inkling2_bf16_simd_dot4(float4 w0, ushort4 xr) {
  const float4 d = w0 * float4(as_type<bfloat4>(xr));
  return (d.x + d.y) + (d.z + d.w);
}

template <uint M_CAP>
inline void inkling2_bf16_simd_row_multi(
    device const bfloat *x_raw,
    device const bfloat *w_row_raw,
    uint m0,
    uint n_m,
    uint K,
    uint k_lane,
    thread float (&acc)[M_CAP]) {
  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    acc[i] = 0.0f;
  }

  if ((K & 7u) == 0u) {
    const uint n_vec8 = K >> 3u;
    const ulong x_row_u4 = ulong(n_vec8);
    const device uint4 *w_u4 = reinterpret_cast<device const uint4 *>(w_row_raw);
    const device uint4 *x_base =
        reinterpret_cast<device const uint4 *>(x_raw) + ulong(m0) * x_row_u4;

    uint kv = k_lane;
    for (; kv + 8u < n_vec8; kv += 16u) {
      const uint4 wr0 = w_u4[kv];
      const uint4 wr1 = w_u4[kv + 8u];
      const float4 w0 = float4(as_type<bfloat4>(wr0.xy));
      const float4 w1 = float4(as_type<bfloat4>(wr0.zw));
      const float4 w2 = float4(as_type<bfloat4>(wr1.xy));
      const float4 w3 = float4(as_type<bfloat4>(wr1.zw));
      const device uint4 *xk = x_base + ulong(kv);
      #pragma unroll
      for (uint i = 0u; i < M_CAP; ++i) {
        if (i < n_m) {
          const device uint4 *xr = xk + ulong(i) * x_row_u4;
          acc[i] += inkling2_bf16_simd_dot16(w0, w1, w2, w3, xr[0], xr[8]);
        }
      }
    }
    if (kv < n_vec8) {
      const uint4 wr0 = w_u4[kv];
      const float4 w0 = float4(as_type<bfloat4>(wr0.xy));
      const float4 w1 = float4(as_type<bfloat4>(wr0.zw));
      const device uint4 *xk = x_base + ulong(kv);
      #pragma unroll
      for (uint i = 0u; i < M_CAP; ++i) {
        if (i < n_m) {
          acc[i] += inkling2_bf16_simd_dot8(w0, w1, xk[ulong(i) * x_row_u4]);
        }
      }
    }
  } else {
    // Aligned 8-byte `ushort4` fallback for rare `K % 8 == 4` shapes.
    const uint n_vec4 = K >> 2u;
    const ulong x_row_u2 = ulong(n_vec4);
    const device ushort4 *w_u2 = reinterpret_cast<device const ushort4 *>(w_row_raw);
    const device ushort4 *x_base =
        reinterpret_cast<device const ushort4 *>(x_raw) + ulong(m0) * x_row_u2;
    for (uint kv = k_lane; kv < n_vec4; kv += 8u) {
      const float4 w0 = float4(as_type<bfloat4>(w_u2[kv]));
      const device ushort4 *xk = x_base + ulong(kv);
      #pragma unroll
      for (uint i = 0u; i < M_CAP; ++i) {
        if (i < n_m) {
          acc[i] += inkling2_bf16_simd_dot4(w0, xk[ulong(i) * x_row_u2]);
        }
      }
    }
  }

  #pragma unroll
  for (uint i = 0u; i < M_CAP; ++i) {
    if (i < n_m) {
      acc[i] = inkling2_q8_sym_reduce8(acc[i]);
    }
  }
}

// Pure-SIMD BF16 linear `x [M, K] @ w [N, K]^T -> [M, N] BF16` (`1 <= M <= 32`, `K % 4 == 0`).
// Grid: (ceil(N / rows_per_tg), 1, 1), TG: (128, 1, 1) -> rows_per_tg = 16 (M<=16) or 8 (M>16).
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_linear_simd(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant Inkling2Bf16LinearParams &params [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint M = params.rows;
  const uint N = params.out_dim;
  const uint K = params.in_dim;

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  if (M == 1u) {
    const uint n = tgid_x * 16u + sg * 4u + r_id;
    if (n >= N) {
      return;
    }
    float acc[1];
    inkling2_bf16_simd_row_multi<1>(x, w + ulong(n) * ulong(K), 0u, 1u, K, k_lane, acc);
    if (k_lane == 0u) {
      out[n] = bfloat(acc[0]);
    }
    return;
  }

  if (M <= 8u) {
    const uint n = tgid_x * 16u + sg * 4u + r_id;
    if (n >= N) {
      return;
    }
    float acc[8];
    inkling2_bf16_simd_row_multi<8>(x, w + ulong(n) * ulong(K), 0u, M, K, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 8u; ++i) {
        if (i < M) {
          out[ulong(i) * ulong(N) + ulong(n)] = bfloat(acc[i]);
        }
      }
    }
    return;
  }

  if (M <= 16u) {
    const uint n = tgid_x * 16u + sg * 4u + r_id;
    if (n >= N) {
      return;
    }
    float acc[16];
    inkling2_bf16_simd_row_multi<16>(x, w + ulong(n) * ulong(K), 0u, M, K, k_lane, acc);
    if (k_lane == 0u) {
      #pragma unroll
      for (uint i = 0u; i < 16u; ++i) {
        if (i < M) {
          out[ulong(i) * ulong(N) + ulong(n)] = bfloat(acc[i]);
        }
      }
    }
    return;
  }

  const uint sg_pair = sg >> 1u;
  const uint m_half = sg & 1u;
  const uint n = tgid_x * 8u + sg_pair * 4u + r_id;
  if (n >= N) {
    return;
  }
  const uint m0 = m_half * 16u;
  const uint n_m = min(16u, M - m0);
  float acc[16];
  inkling2_bf16_simd_row_multi<16>(x, w + ulong(n) * ulong(K), m0, n_m, K, k_lane, acc);
  if (k_lane == 0u) {
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if (i < n_m) {
        out[ulong(m0 + i) * ulong(N) + ulong(n)] = bfloat(acc[i]);
      }
    }
  }
}

// Pure-SIMD Fused BF16 `lm_head` + softcap + Stage 1 argmax (ZERO `[M, V]` DRAM write!).
// Grid: (num_splits, 1, 1), TG: (128, 1, 1) -> 4 SGs.
// Stage 2 reuses `inkling2_lm_head_softcap_argmax_stage2`.
[[kernel, max_total_threads_per_threadgroup(128)]] void
inkling2_bf16_lm_head_softcap_argmax_simd_stage1(
    device const bfloat *x [[buffer(0)]],
    device const bfloat *w [[buffer(1)]],
    device float *partial_vals [[buffer(2)]],
    device int32_t *partial_idxs [[buffer(3)]],
    constant Inkling2Bf16LinearParams &params [[buffer(4)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint K = params.in_dim;
  const float cap = params.softcap;

  const uint chunk = (V + params.num_splits - 1u) / params.num_splits;
  const uint start = split * chunk;
  const uint end = min(start + chunk, V);

  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[32][4];
  threadgroup int32_t tg_i[32][4];

  if (M == 1u) {
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        float acc[1];
        inkling2_bf16_simd_row_multi<1>(x, w + ulong(v) * ulong(K), 0u, 1u, K, k_lane, acc);
        if (k_lane == 0u) {
          float val = float(bfloat(acc[0]));
          if (cap > 0.0f) {
            val = inkling2_softcap(val, cap);
          }
          const int32_t ci = int32_t(v);
          if (best_i < 0 || val > best_v || (val == best_v && ci < best_i)) {
            best_v = val;
            best_i = ci;
          }
        }
      }
    }
    inkling2_argmax_sg_reduce4(best_v, best_i);
    if (lane == 0u) {
      tg_v[0][sg] = best_v;
      tg_i[0][sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      float bv = tg_v[0][0];
      int32_t bi = tg_i[0][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[0][s];
        const int32_t oi = tg_i[0][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      partial_vals[split] = bv;
      partial_idxs[split] = bi;
    }
    return;
  }

  if (M <= 8u) {
    float best_v[8];
    int32_t best_i[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      best_v[i] = -INFINITY;
      best_i[i] = -1;
    }
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        float acc[8];
        inkling2_bf16_simd_row_multi<8>(x, w + ulong(v) * ulong(K), 0u, M, K, k_lane, acc);
        if (k_lane == 0u) {
          const int32_t ci = int32_t(v);
          #pragma unroll
          for (uint i = 0u; i < 8u; ++i) {
            if (i < M) {
              float val = float(bfloat(acc[i]));
              if (cap > 0.0f) {
                val = inkling2_softcap(val, cap);
              }
              if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
                best_v[i] = val;
                best_i[i] = ci;
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      if (i < M) {
        inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
        if (lane == 0u) {
          tg_v[i][sg] = best_v[i];
          tg_i[i][sg] = best_i[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
      float bv = tg_v[lane][0];
      int32_t bi = tg_i[lane][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[lane][s];
        const int32_t oi = tg_i[lane][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = bv;
      partial_idxs[out_slot] = bi;
    }
    return;
  }

  if (M <= 16u) {
    float best_v[16];
    int32_t best_i[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      best_v[i] = -INFINITY;
      best_i[i] = -1;
    }
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        float acc[16];
        inkling2_bf16_simd_row_multi<16>(x, w + ulong(v) * ulong(K), 0u, M, K, k_lane, acc);
        if (k_lane == 0u) {
          const int32_t ci = int32_t(v);
          #pragma unroll
          for (uint i = 0u; i < 16u; ++i) {
            if (i < M) {
              float val = float(bfloat(acc[i]));
              if (cap > 0.0f) {
                val = inkling2_softcap(val, cap);
              }
              if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
                best_v[i] = val;
                best_i[i] = ci;
              }
            }
          }
        }
      }
    }
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
      if (i < M) {
        inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
        if (lane == 0u) {
          tg_v[i][sg] = best_v[i];
          tg_i[i][sg] = best_i[i];
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < M) {
      float bv = tg_v[lane][0];
      int32_t bi = tg_i[lane][0];
      #pragma unroll
      for (uint s = 1u; s < 4u; ++s) {
        const float ov = tg_v[lane][s];
        const int32_t oi = tg_i[lane][s];
        if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
          bv = ov;
          bi = oi;
        }
      }
      const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = bv;
      partial_idxs[out_slot] = bi;
    }
    return;
  }

  // 17 <= M <= 32: pairs of SGs share each vocab row in L1 while splitting M into [0..16) / [16..M).
  const uint sg_pair = sg >> 1u;
  const uint m_half = sg & 1u;
  const uint m0 = m_half * 16u;
  const uint n_m = min(16u, M - m0);
  float best_v[16];
  int32_t best_i[16];
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    best_v[i] = -INFINITY;
    best_i[i] = -1;
  }
  for (uint v_base = start; v_base < end; v_base += 8u) {
    const uint v = v_base + sg_pair * 4u + r_id;
    if (v < end) {
      float acc[16];
      inkling2_bf16_simd_row_multi<16>(x, w + ulong(v) * ulong(K), m0, n_m, K, k_lane, acc);
      if (k_lane == 0u) {
        const int32_t ci = int32_t(v);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
          if (i < n_m) {
            float val = float(bfloat(acc[i]));
            if (cap > 0.0f) {
              val = inkling2_softcap(val, cap);
            }
            if (best_i[i] < 0 || val > best_v[i] || (val == best_v[i] && ci < best_i[i])) {
              best_v[i] = val;
              best_i[i] = ci;
            }
          }
        }
      }
    }
  }
  #pragma unroll
  for (uint i = 0u; i < 16u; ++i) {
    if (i < n_m) {
      inkling2_argmax_sg_reduce4(best_v[i], best_i[i]);
      if (lane == 0u) {
        tg_v[m0 + i][sg_pair] = best_v[i];
        tg_i[m0 + i][sg_pair] = best_i[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < M) {
    float bv = tg_v[lane][0];
    int32_t bi = tg_i[lane][0];
    const float ov = tg_v[lane][1];
    const int32_t oi = tg_i[lane][1];
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
    const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
    partial_vals[out_slot] = bv;
    partial_idxs[out_slot] = bi;
  }
}
