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

inline void q4_dense_stage_sym_q8_32_bf16(
    uint4 w0,
    uint4 w1,
    threadgroup bfloat* dst) {
  threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(dst);
  // Every signed int8 in [-128..127] is 0-ULP exact in bfloat16 (7 mantissa bits + implicit 1).
  dst4[0] = bfloat4(as_type<char4>(w0.x ^ 0x80808080u));
  dst4[1] = bfloat4(as_type<char4>(w0.y ^ 0x80808080u));
  dst4[2] = bfloat4(as_type<char4>(w0.z ^ 0x80808080u));
  dst4[3] = bfloat4(as_type<char4>(w0.w ^ 0x80808080u));
  dst4[4] = bfloat4(as_type<char4>(w1.x ^ 0x80808080u));
  dst4[5] = bfloat4(as_type<char4>(w1.y ^ 0x80808080u));
  dst4[6] = bfloat4(as_type<char4>(w1.z ^ 0x80808080u));
  dst4[7] = bfloat4(as_type<char4>(w1.w ^ 0x80808080u));
}

inline void q4_dense_stage_zero_32_bf16(threadgroup bfloat* dst) {
  threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(dst);
  const bfloat4 z = bfloat4(bfloat(0.0f));
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    dst4[i] = z;
  }
}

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
    uint3 group,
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
  const uint row0 = group.z * uint(kRows);
  if (row0 >= M) {
    return;
  }
  const uint local_m = min(uint(kRows), M - row0);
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
    const bool a_live = (tid < kChunks) && (a_row < local_m);

    uint4 cur_w0 = w_u4[step_begin * 2u];
    uint4 cur_w1 = w_u4[step_begin * 2u + 1u];
    float cur_s = float(s_row[step_begin]);
    float cur_b = float(b_row[step_begin]);
    uint4 cur_a = a_live
        ? *reinterpret_cast<const device uint4*>(
              x + ulong(row0 + a_row) * K + step_begin * kStep + a_col)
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
                  x + ulong(row0 + a_row) * K + next * kStep + a_col)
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
      if (r < local_m) {
        y[ulong(row0 + r) * N + col0 + c] = bfloat(float(acc[i]));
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
      if (r < local_m) {
        partials[split_base + ulong(row0 + r) * N + col0 + c] = float(acc[i]);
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
    uint3 group [[threadgroup_position_in_grid]],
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
    uint3 group [[threadgroup_position_in_grid]],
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

// Symmetric Q8_0 NAX matmul (M = 1..=32, no biases buffer):
//   - 4 SGs (128 threads), 32 cols/SG = 128 cols/TG
//   - Single-buffered exact unscaled `bfloat(char4)` `Ws` + `stage_s` per SG (8.5 KiB TG mem -> 12 SGs/core)
//   - Direct `device bfloat` reads for `x` (0 `threadgroup_barrier`s in the K-loop)
//   - Every int8 in [-128..127] is 0-ULP exact in bfloat16; FP32 `scale` applied post-MMA via FMA
//   - `m8` (kRows=8, M<=8), `m16` (kRows=16, M=9..=16 or M=25..=32 w/ grid_z=2),
//     `m24` (dual 16+8 fragments reading `w` and `scales` ONCE for M=17..=24).
template <ushort kRows>
inline void qwen4_q8_sym_nax_single_run(
    const device uint32_t* w,
    const device half* scales,
    const device bfloat* x,
    device bfloat* y,
    device float* partials,
    constant Qwen4DenseNaxParams& p,
    threadgroup bfloat* Ws,
    threadgroup float* stage_s,
    uint3 group,
    uint lane,
    uint sg) {
  static_assert(kRows == 8 || kRows == 16, "supported symmetric M tiles");
  constexpr ushort kCols = 32;
  constexpr ushort kStep = 32;
  constexpr uint kStage = kCols * kStep; // 1024 bfloats = 2 KiB / SG

  const uint col0 = group.x * 128u + sg * 32u;
  const uint n = col0 + lane;
  const uint K = p.K;
  const uint N = p.N;
  const uint M = p.M;
  const uint row0 = group.z * uint(kRows);
  if (row0 >= M) {
    return;
  }
  const uint local_m = min(uint(kRows), M - row0);
  const uint splits = p.splits;
  const bool n_valid = n < N;
  const uint total_steps = K >> 5u;
  const uint step_begin = (group.y * total_steps) / splits;
  const uint step_end = ((group.y + 1u) * total_steps) / splits;

  threadgroup bfloat* my_ws = Ws + sg * kStage;
  threadgroup float* my_s = stage_s + sg * kCols;
  device bfloat* x_dev = const_cast<device bfloat*>(x) + ulong(row0) * ulong(K);
  const array<int, 2> x_strides{1, int(K)};

  constexpr auto desc = matmul2d_descriptor(
      kRows, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
      my_ws, dextents<int, 2>{kStep, kCols}, array<int, 2>{1, kStep});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA(
      x_dev, dextents<int, 2>{int(K), int(local_m)}, x_strides);
  auto b0 = bt.template slice<kStep, kCols>(0, 0);
  auto a_proto = tA.template slice<kStep, kRows>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a_proto), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  if (step_begin < step_end && col0 < N) {
    const device uint4* w_u4 = nullptr;
    const device half* s_row = nullptr;
    uint4 cur_w0 = uint4(0u);
    uint4 cur_w1 = uint4(0u);
    float cur_s = 0.0f;
    if (n_valid) {
      w_u4 = reinterpret_cast<const device uint4*>(
          w + ulong(n) * ulong(K >> 2u));
      s_row = scales + ulong(n) * ulong(total_steps);
      cur_w0 = w_u4[step_begin * 2u];
      cur_w1 = w_u4[step_begin * 2u + 1u];
      cur_s = float(s_row[step_begin]);
    } else {
      q4_dense_stage_zero_32_bf16(my_ws + lane * kStep);
      my_s[lane] = 0.0f;
    }

    const bool full_m = (local_m == uint(kRows));
    for (uint step = step_begin; step < step_end; ++step) {
      if (step > step_begin) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (n_valid) {
        q4_dense_stage_sym_q8_32_bf16(cur_w0, cur_w1, my_ws + lane * kStep);
        my_s[lane] = cur_s;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint next = step + 1u;
      if (n_valid && next < step_end) {
        cur_w0 = w_u4[next * 2u];
        cur_w1 = w_u4[next * 2u + 1u];
        cur_s = float(s_row[next]);
      }

      if (full_m) {
        auto av = tA.template slice<kStep, kRows>(int(step * kStep), 0);
        op.run(av, b0, tmp);
      } else {
        tensor<device bfloat, dextents<int, 2>, tensor_inline> av(
            x_dev + step * kStep, dextents<int, 2>{kStep, int(local_m)}, x_strides);
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        const auto idx = tmp.get_multidimensional_index(i);
        acc[i] = fma(tmp[i], my_s[idx[0]], acc[i]);
      }
    }
  }

  if (col0 >= N) {
    return;
  }
  if (splits == 1u) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto idx = acc.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      if (r < local_m && col0 + c < N) {
        y[ulong(row0 + r) * N + col0 + c] = bfloat(float(acc[i]));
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
      if (r < local_m && col0 + c < N) {
        partials[split_base + ulong(row0 + r) * N + col0 + c] = float(acc[i]);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q8_sym_nax_m8(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant Qwen4DenseNaxParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat Ws[4 * 32 * 32];
  threadgroup float stage_s[4 * 32];
  qwen4_q8_sym_nax_single_run<8>(
      w, scales, x, y, partials, p, Ws, stage_s, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q8_sym_nax_m16(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant Qwen4DenseNaxParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  alignas(16) threadgroup bfloat Ws[4 * 32 * 32];
  threadgroup float stage_s[4 * 32];
  qwen4_q8_sym_nax_single_run<16>(
      w, scales, x, y, partials, p, Ws, stage_s, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_q8_sym_nax_m24(
    const device uint32_t* w [[buffer(0)]],
    const device half* scales [[buffer(1)]],
    const device bfloat* x [[buffer(2)]],
    device bfloat* y [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant Qwen4DenseNaxParams& p [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr ushort kRowsLo = 16;
  constexpr ushort kRowsHi = 8;
  constexpr ushort kRowsTotal = kRowsLo + kRowsHi;
  constexpr ushort kCols = 32;
  constexpr ushort kStep = 32;
  constexpr uint kStage = kCols * kStep; // 1024 bfloats = 2 KiB / SG

  alignas(16) threadgroup bfloat Ws[4 * kStage]; // 8 KiB
  threadgroup float stage_s[4 * kCols];          // 512 B

  const uint col0 = group.x * 128u + sg * 32u;
  const uint n = col0 + lane;
  const uint K = p.K;
  const uint N = p.N;
  const uint M = p.M;
  const uint row0 = group.z * uint(kRowsTotal);
  if (row0 >= M) {
    return;
  }
  const uint local_m = min(uint(kRowsTotal), M - row0);
  const uint m_lo = min(uint(kRowsLo), local_m);
  const uint m_hi = (local_m > uint(kRowsLo)) ? (local_m - uint(kRowsLo)) : 0u;
  const uint splits = p.splits;
  const bool n_valid = n < N;
  const uint total_steps = K >> 5u;
  const uint step_begin = (group.y * total_steps) / splits;
  const uint step_end = ((group.y + 1u) * total_steps) / splits;

  threadgroup bfloat* my_ws = Ws + sg * kStage;
  threadgroup float* my_s = stage_s + sg * kCols;
  device bfloat* x_lo = const_cast<device bfloat*>(x) + ulong(row0) * ulong(K);
  device bfloat* x_hi = x_lo + ulong(kRowsLo) * ulong(K);
  const array<int, 2> x_strides{1, int(K)};

  constexpr auto desc_lo = matmul2d_descriptor(
      kRowsLo, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply);
  constexpr auto desc_hi = matmul2d_descriptor(
      kRowsHi, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc_lo, execution_simdgroups<1>> op_lo;
  matmul2d<desc_hi, execution_simdgroups<1>> op_hi;

  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
      my_ws, dextents<int, 2>{kStep, kCols}, array<int, 2>{1, kStep});
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_lo(
      x_lo, dextents<int, 2>{int(K), int(m_lo)}, x_strides);
  tensor<device bfloat, dextents<int, 2>, tensor_inline> tA_hi(
      (m_hi > 0u) ? x_hi : x_lo,
      dextents<int, 2>{int(K), int(max(1u, m_hi))},
      x_strides);
  auto b0 = bt.template slice<kStep, kCols>(0, 0);
  auto a_lo_proto = tA_lo.template slice<kStep, kRowsLo>(0, 0);
  auto a_hi_proto = tA_hi.template slice<kStep, kRowsHi>(0, 0);
  auto acc_lo = op_lo.template get_destination_cooperative_tensor<
      decltype(a_lo_proto), decltype(b0), float>();
  auto acc_hi = op_hi.template get_destination_cooperative_tensor<
      decltype(a_hi_proto), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
    acc_lo[i] = 0.0f;
  }
#pragma unroll
  for (ushort i = 0; i < acc_hi.get_capacity(); ++i) {
    acc_hi[i] = 0.0f;
  }

  if (step_begin < step_end && col0 < N) {
    const device uint4* w_u4 = nullptr;
    const device half* s_row = nullptr;
    uint4 cur_w0 = uint4(0u);
    uint4 cur_w1 = uint4(0u);
    float cur_s = 0.0f;
    if (n_valid) {
      w_u4 = reinterpret_cast<const device uint4*>(
          w + ulong(n) * ulong(K >> 2u));
      s_row = scales + ulong(n) * ulong(total_steps);
      cur_w0 = w_u4[step_begin * 2u];
      cur_w1 = w_u4[step_begin * 2u + 1u];
      cur_s = float(s_row[step_begin]);
    } else {
      q4_dense_stage_zero_32_bf16(my_ws + lane * kStep);
      my_s[lane] = 0.0f;
    }

    const bool full_lo = (m_lo == uint(kRowsLo));
    const bool full_hi = (m_hi == uint(kRowsHi));
    for (uint step = step_begin; step < step_end; ++step) {
      if (step > step_begin) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (n_valid) {
        q4_dense_stage_sym_q8_32_bf16(cur_w0, cur_w1, my_ws + lane * kStep);
        my_s[lane] = cur_s;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      const uint next = step + 1u;
      if (n_valid && next < step_end) {
        cur_w0 = w_u4[next * 2u];
        cur_w1 = w_u4[next * 2u + 1u];
        cur_s = float(s_row[next]);
      }

      {
        auto tmp_lo = op_lo.template get_destination_cooperative_tensor<
            decltype(a_lo_proto), decltype(b0), float>();
        if (full_lo) {
          auto av = tA_lo.template slice<kStep, kRowsLo>(int(step * kStep), 0);
          op_lo.run(av, b0, tmp_lo);
        } else {
          tensor<device bfloat, dextents<int, 2>, tensor_inline> av(
              x_lo + step * kStep, dextents<int, 2>{kStep, int(m_lo)}, x_strides);
          op_lo.run(av, b0, tmp_lo);
        }
#pragma unroll
        for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
          const auto idx = tmp_lo.get_multidimensional_index(i);
          acc_lo[i] = fma(tmp_lo[i], my_s[idx[0]], acc_lo[i]);
        }
      }
      if (m_hi > 0u) {
        auto tmp_hi = op_hi.template get_destination_cooperative_tensor<
            decltype(a_hi_proto), decltype(b0), float>();
        if (full_hi) {
          auto av = tA_hi.template slice<kStep, kRowsHi>(int(step * kStep), 0);
          op_hi.run(av, b0, tmp_hi);
        } else {
          tensor<device bfloat, dextents<int, 2>, tensor_inline> av(
              x_hi + step * kStep, dextents<int, 2>{kStep, int(m_hi)}, x_strides);
          op_hi.run(av, b0, tmp_hi);
        }
#pragma unroll
        for (ushort i = 0; i < acc_hi.get_capacity(); ++i) {
          const auto idx = tmp_hi.get_multidimensional_index(i);
          acc_hi[i] = fma(tmp_hi[i], my_s[idx[0]], acc_hi[i]);
        }
      }
    }
  }

  if (col0 >= N) {
    return;
  }
  if (splits == 1u) {
#pragma unroll
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (!acc_lo.is_valid_element(i)) continue;
      const auto idx = acc_lo.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      if (r < m_lo && col0 + c < N) {
        y[ulong(row0 + r) * N + col0 + c] = bfloat(float(acc_lo[i]));
      }
    }
    if (m_hi > 0u) {
#pragma unroll
      for (ushort i = 0; i < acc_hi.get_capacity(); ++i) {
        if (!acc_hi.is_valid_element(i)) continue;
        const auto idx = acc_hi.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint c = uint(idx[0]);
        if (r < m_hi && col0 + c < N) {
          y[ulong(row0 + uint(kRowsLo) + r) * N + col0 + c] =
              bfloat(float(acc_hi[i]));
        }
      }
    }
  } else {
    const ulong split_base = ulong(group.y) * ulong(M) * ulong(N);
#pragma unroll
    for (ushort i = 0; i < acc_lo.get_capacity(); ++i) {
      if (!acc_lo.is_valid_element(i)) continue;
      const auto idx = acc_lo.get_multidimensional_index(i);
      const uint r = uint(idx[1]);
      const uint c = uint(idx[0]);
      if (r < m_lo && col0 + c < N) {
        partials[split_base + ulong(row0 + r) * N + col0 + c] =
            float(acc_lo[i]);
      }
    }
    if (m_hi > 0u) {
#pragma unroll
      for (ushort i = 0; i < acc_hi.get_capacity(); ++i) {
        if (!acc_hi.is_valid_element(i)) continue;
        const auto idx = acc_hi.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint c = uint(idx[0]);
        if (r < m_hi && col0 + c < N) {
          partials[split_base + ulong(row0 + uint(kRowsLo) + r) * N + col0 + c] =
              float(acc_hi[i]);
        }
      }
    }
  }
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
