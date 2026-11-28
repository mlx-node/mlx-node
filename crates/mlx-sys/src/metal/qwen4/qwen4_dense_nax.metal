// AOT Metal 4 NAX dense Q8_0 matmul for Qwen3.8-Flash-Next (R = 1..16).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Operates directly on `qwen4_exp`'s RowMajor affine Q8_0 layout:
//   w:      uint32 [N, K/4]   (uchar [N, K], unsigned 0..255)
//   scales: half   [N, K/32]
//   biases: half   [N, K/32]
//
// Exact affine group-32 NAX decomposition:
//   sum_{k=0..31} x[r,k] * (u8[c,k] * s[c] + b[c])
//     = s[c] * (sum_{k=0..31} x[r,k] * half(u8[c,k])) + b[c] * (sum_{k=0..31} x[r,k])
// Because every integer 0..255 is 0-ULP exact in FP16 (`half`), staging raw
// `half(u8)` eliminates all FP16 weight dequantization rounding AND removes all
// FMA work from weight staging, matching `dense_decode`'s FP32 `qdot` to <= 1 ULP.
//
// 2 simdgroups (64 threads), BN = 64 (32 cols/SG), BK = 32 (1:1 with group_size = 32),
// double-buffered threadgroup `Ws` (8 KB) + zero-padded `As` (1 KB M=8 / 2 KB M=16).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

struct Qwen4DenseNaxParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t splits;
};

inline void q4_dense_stage_u8_32_half(
    uint4 w0,
    uint4 w1,
    threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  dst4[0] = half4(as_type<uchar4>(w0.x));
  dst4[1] = half4(as_type<uchar4>(w0.y));
  dst4[2] = half4(as_type<uchar4>(w0.z));
  dst4[3] = half4(as_type<uchar4>(w0.w));
  dst4[4] = half4(as_type<uchar4>(w1.x));
  dst4[5] = half4(as_type<uchar4>(w1.y));
  dst4[6] = half4(as_type<uchar4>(w1.z));
  dst4[7] = half4(as_type<uchar4>(w1.w));
}

template <ushort kRows>
inline void qwen4_q8_nax_run(
    const device uint32_t* w,
    const device half* scales,
    const device half* biases,
    const device bfloat* x,
    device bfloat* y,
    device float* partials,
    constant Qwen4DenseNaxParams& p,
    threadgroup half* Ws,
    threadgroup bfloat* As,
    threadgroup float* stage_s,
    threadgroup float* stage_b,
    threadgroup float* stage_xsum,
    uint2 group,
    uint lane,
    uint sg) {
  static_assert(kRows == 8 || kRows == 16, "supported M tiles");
  constexpr ushort kCols = 32;
  constexpr ushort kStep = 32;
  constexpr uint kStage = kCols * kStep; // 1024 halfs
  constexpr uint kChunks = kRows * 4u;   // 32 (M=8) or 64 (M=16) uint4 chunks

  const uint tid = sg * 32u + lane;
  const uint col0 = group.x * 64u + sg * 32u;
  const uint n = col0 + lane;
  const uint K = p.K;
  const uint N = p.N;
  const uint M = p.M;
  const uint splits = p.splits;
  const uint total_steps = K >> 5u;
  const uint step_begin = (group.y * total_steps) / splits;
  const uint step_end = ((group.y + 1u) * total_steps) / splits;

  threadgroup half* my_ws = Ws + sg * 2u * kStage;

  constexpr auto desc = matmul2d_descriptor(
      kRows, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at0(
      As, dextents<int, 2>{kStep, kRows}, array<int, 2>{1, kStep});
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at1(
      As + kRows * kStep, dextents<int, 2>{kStep, kRows}, array<int, 2>{1, kStep});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_ws, dextents<int, 2>{kStep, kCols}, array<int, 2>{1, kStep});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_ws + kStage, dextents<int, 2>{kStep, kCols}, array<int, 2>{1, kStep});

  auto a0 = at0.template slice<kStep, kRows>(0, 0);
  auto a1 = at1.template slice<kStep, kRows>(0, 0);
  auto b0 = bt0.template slice<kStep, kCols>(0, 0);
  auto b1 = bt1.template slice<kStep, kCols>(0, 0);

  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  if (step_begin < step_end) {
    const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
        w + ulong(n) * ulong(K >> 2u));
    const device half* s_row = scales + ulong(n) * ulong(total_steps);
    const device half* b_row = biases + ulong(n) * ulong(total_steps);

    const uint a_row = tid >> 2u;
    const uint a_col = (tid & 3u) * 8u;
    const bool a_live = (tid < kChunks) && (a_row < M);

    uint4 cur_w0 = w_u4[step_begin * 2u];
    uint4 cur_w1 = w_u4[step_begin * 2u + 1u];
    float cur_s = float(s_row[step_begin]);
    float cur_b = float(b_row[step_begin]);
    uint4 cur_a = a_live
        ? *reinterpret_cast<const device uint4*>(
              x + ulong(a_row) * K + step_begin * kStep + a_col)
        : uint4(0u);

    for (uint step = step_begin; step < step_end; ++step) {
      const uint buf = (step - step_begin) & 1u;
      q4_dense_stage_u8_32_half(
          cur_w0, cur_w1, my_ws + buf * kStage + lane * kStep);
      stage_s[sg * 64u + buf * 32u + lane] = cur_s;
      stage_b[sg * 64u + buf * 32u + lane] = cur_b;

      float local_xsum = 0.0f;
      if (tid < kChunks) {
        *reinterpret_cast<threadgroup uint4*>(
            As + buf * kRows * kStep + a_row * kStep + a_col) = cur_a;
        const float4 v0 = float4(as_type<bfloat4>(cur_a.xy));
        const float4 v1 = float4(as_type<bfloat4>(cur_a.zw));
        const float4 s4 = v0 + v1;
        local_xsum = (s4.x + s4.y) + (s4.z + s4.w);
      }
      local_xsum += simd_shuffle_xor(local_xsum, 1u);
      local_xsum += simd_shuffle_xor(local_xsum, 2u);
      if (tid < kChunks && (tid & 3u) == 0u) {
        stage_xsum[buf * kRows + a_row] = local_xsum;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint next = step + 1u;
      if (next < step_end) {
        cur_w0 = w_u4[next * 2u];
        cur_w1 = w_u4[next * 2u + 1u];
        cur_s = float(s_row[next]);
        cur_b = float(b_row[next]);
        cur_a = a_live
            ? *reinterpret_cast<const device uint4*>(
                  x + ulong(a_row) * K + next * kStep + a_col)
            : uint4(0u);
      }

      if (buf) {
        op.run(a1, b1, tmp);
      } else {
        op.run(a0, b0, tmp);
      }
      const threadgroup float* sc_ptr = stage_s + sg * 64u + buf * 32u;
      const threadgroup float* bi_ptr = stage_b + sg * 64u + buf * 32u;
      const threadgroup float* xs_ptr = stage_xsum + buf * kRows;
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  }

  if (splits == 1u) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      if (r < M) {
        y[ulong(r) * N + col0 + c] = bfloat(float(acc[i]));
      }
    }
  } else {
    const ulong split_base = ulong(group.y) * ulong(M) * ulong(N);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      if (r < M) {
        partials[split_base + ulong(r) * N + col0 + c] = float(acc[i]);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_q8_nax_m8(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device half* biases [[buffer(2)]],
    const device bfloat* x [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant Qwen4DenseNaxParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half Ws[2 * 2 * 1024];
  threadgroup bfloat As[2 * 8 * 32];
  threadgroup float stage_s[2 * 2 * 32];
  threadgroup float stage_b[2 * 2 * 32];
  threadgroup float stage_xsum[2 * 8];
  qwen4_q8_nax_run<8>(
      w, scales, biases, x, y, partials, p, Ws, As, stage_s, stage_b,
      stage_xsum, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_q8_nax_m16(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device half* biases [[buffer(2)]],
    const device bfloat* x [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    device float* partials [[buffer(5)]],
    constant Qwen4DenseNaxParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half Ws[2 * 2 * 1024];
  threadgroup bfloat As[2 * 16 * 32];
  threadgroup float stage_s[2 * 2 * 32];
  threadgroup float stage_b[2 * 2 * 32];
  threadgroup float stage_xsum[2 * 16];
  qwen4_q8_nax_run<16>(
      w, scales, biases, x, y, partials, p, Ws, As, stage_s, stage_b,
      stage_xsum, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_q8_nax_split_reduce(
    const device float* partials [[buffer(0)]],
    device bfloat* y [[buffer(1)]],
    constant Qwen4DenseNaxParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const ulong total = ulong(p.M) * ulong(p.N);
  if (ulong(gid) >= total) return;
  float sum = 0.0f;
  for (uint s = 0u; s < p.splits; ++s) {
    sum += partials[ulong(s) * total + ulong(gid)];
  }
  y[gid] = bfloat(sum);
}
