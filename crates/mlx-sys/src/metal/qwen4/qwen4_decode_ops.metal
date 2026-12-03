// AOT Decode Sublayer Fusion Kernels for Qwen3.8-Flash-Next (qwen4_exp).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Kernels:
//   1. `qwen4_inject_norm_bf16`: fused residual injection + per-stream RMSNorm
//      with dynamic `num_sgs` (capped by `maxTotalThreadsPerThreadgroup() / 32`).
//   2. `qwen4_hc_down_act_q8_splitk_simd` / `_nax` + `qwen4_hc_down_act_reduce`:
//      dynamic K-split affine Q8_0 hc_down projection + `/4` SiLU epilogue.
//   3. `qwen4_small_dense_bf16_out_bf16` / `_out_f32`:
//      direct BF16 X @ W^T without transpose or per-row slicing.
//   4. `qwen4_gdn_ab_proj_f32`:
//      paired alpha + beta FP32 projection in a single dispatch.
//   5. `qwen4_moe_router_proj_f32` + `qwen4_moe_route_select_e512`:
//      fused router logits + shared gate logit + top-k softmax routing.
//   6. `qwen4_stream_mean_bf16`:
//      4-stream BF16 -> FP32 stream-order mean -> BF16 (bit-exact `stream_mean`).

#pragma clang fp reassociate(off)
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

// ============================================================================
// Parameter ABIs
// ============================================================================

struct Qwen4InjectNormParams {
  uint32_t rows;
  uint32_t hidden;     // 2560 (multiple of 128)
  uint32_t hc;         // 4
  uint32_t num_sgs;    // dynamic in 1..=20 (<= maxTotalThreadsPerThreadgroup / 32)
  float    eps;
  uint32_t has_branch; // 1 = inject branch*inject + norm; 0 = norm-only
  uint32_t _pad1;
  uint32_t _pad2;
};

struct Qwen4HcDownParams {
  uint32_t M;          // rows (1..16)
  uint32_t N;          // 320
  uint32_t K;          // 10240 (multiple of 32)
  uint32_t splits;     // dynamic K-split partitions (1..16)
  float    post_scale; // 0.25f (1 / hc_count)
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};

struct Qwen4HcDownInjectParams {
  uint32_t M;          // live rows
  uint32_t N_down;     // 320 (multiple of 64 for tiled64)
  uint32_t N_inj;      // 4 (0 if no inject)
  uint32_t K;          // 10240 (multiple of 256 for rowmajor, 64 for tiled64)
  float    post_scale; // 0.25f (1 / hc_count)
  uint32_t has_biases; // 1 = affine (u8*s + b); 0 = q8_symmetric_128 ((u8^0x80)*s)
  uint32_t _pad0;
  uint32_t _pad1;
};

struct Qwen4HcInjectScaleParams {
  uint32_t count;      // total BF16 elements
  float    inv_hc;     // 0.25f (1 / hc_count)
  float    mul_scale;  // 2.0f
  uint32_t _pad0;
};

struct Qwen4SmallDenseParams {
  uint32_t M;          // rows (1..32)
  uint32_t N;          // out_dim
  uint32_t K;          // in_dim (multiple of 8)
  uint32_t N_b;        // second out_dim for paired ab_proj (0 otherwise)
};

struct Qwen4FusedRouterParams {
  uint32_t M;          // rows (1..32)
  uint32_t K;          // hidden (2560, multiple of 8)
  uint32_t E;          // 512
  uint32_t top_k;      // 10 (<= 16)
};

struct Qwen4StreamMeanParams {
  uint32_t M;          // rows
  uint32_t hidden;     // 2560 (multiple of 8)
  uint32_t hc;         // 4
  uint32_t _pad0;
};

// ============================================================================
// 1. AOT Fused Inject + Per-Stream RMSNorm (`qwen4_inject_norm_bf16`)
//    Grid: (1, hc, rows), TG: (32 * num_sgs, 1, 1)
//    Bit-identical to `inject_norm.metal.inc` for ANY `num_sgs` in 1..=20.
// ============================================================================
[[kernel]] void qwen4_inject_norm_bf16(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* inject [[buffer(2)]],
    const device float* scale [[buffer(3)]],
    device bfloat* stream [[buffer(4)]],
    device bfloat* normed [[buffer(5)]],
    constant Qwen4InjectNormParams& p [[buffer(6)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint N_READS = 4u;
  const uint row = tg_pos.z;
  const uint hc = tg_pos.y;
  if (row >= p.rows || hc >= p.hc) {
    return;
  }
  const uint H = p.hidden;
  const uint W = p.hc * H;
  const uint NT = H / N_READS;
  const uint num_slices = (H + 127u) / 128u; // 20 slices for H = 2560 (80 groups of 32)
  const uint num_sgs = p.num_sgs;

  threadgroup float local_sums[32];
  if (sgi == 0u && lane >= num_slices) {
    local_sums[lane] = 0.0f;
  }

  const ulong base = ulong(row) * ulong(W) + ulong(hc) * ulong(H);
  const ulong branch_base = ulong(row) * ulong(H);
  const bool has_branch = (p.has_branch != 0u);
  const bfloat inj_t =
      has_branch ? inject[ulong(row) * ulong(p.hc) + ulong(hc)] : bfloat(0.0f);

  // Keep up to 5 slices (20 bfloats = 10 regs) in registers so num_sgs >= 4
  // never re-reads `stream`/`residual`; fallback reads from device if num_sgs < 4.
  bfloat kept[5 * N_READS];
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    uint si = 0u;
    for (uint g = sgi; g < num_slices; g += num_sgs, ++si) {
      const uint lid = g * 32u + lane;
      float acc = 0.0f;
      if (lid < NT) {
        for (uint i = 0u; i < N_READS; ++i) {
          const uint d = lid * N_READS + i;
          bfloat r = residual[base + d];
          if (has_branch) {
            bfloat sp = branch[branch_base + d] * inj_t;
            r = r + sp;
            stream[base + d] = r;
          }
          if (si < 5u) {
            kept[si * N_READS + i] = r;
          }
          const float xf = float(r);
          volatile float sq = xf * xf;
          acc = sq + acc;
        }
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[g] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float total = simd_sum(local_sums[lane]);
  volatile float mean = total * (1.0f / float(H));
  const float denom = metal::precise::sqrt(mean + p.eps);

  uint si = 0u;
  for (uint g = sgi; g < num_slices; g += num_sgs, ++si) {
    const uint lid = g * 32u + lane;
    if (lid < NT) {
      for (uint i = 0u; i < N_READS; ++i) {
        const uint d = lid * N_READS + i;
        const bfloat rv = (si < 5u)
            ? kept[si * N_READS + i]
            : (has_branch ? stream[base + d] : residual[base + d]);
        const float n = float(rv) / denom;
        normed[base + d] = bfloat(n * scale[ulong(hc) * ulong(H) + d]);
      }
    }
  }
}

// ============================================================================
// 2. Dynamic K-Split Affine Q8_0 `hc_down` + `/4` SiLU Epilogue
// ============================================================================

inline float q4_dec_sum_bf16_32(const thread float4 (&x0)[4], const thread float4 (&x1)[4]) {
  const float4 s = ((x0[0] + x0[1]) + (x0[2] + x0[3])) +
                   ((x1[0] + x1[1]) + (x1[2] + x1[3]));
  return (s.x + s.y) + (s.z + s.w);
}

inline float q4_dec_dot_q8_32_u4(
    uint4 p0,
    uint4 p1,
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(as_type<uchar4>(p0.x)), x0[0]);
  acc += dot(float4(as_type<uchar4>(p0.y)), x0[1]);
  acc += dot(float4(as_type<uchar4>(p0.z)), x0[2]);
  acc += dot(float4(as_type<uchar4>(p0.w)), x0[3]);
  acc += dot(float4(as_type<uchar4>(p1.x)), x1[0]);
  acc += dot(float4(as_type<uchar4>(p1.y)), x1[1]);
  acc += dot(float4(as_type<uchar4>(p1.z)), x1[2]);
  acc += dot(float4(as_type<uchar4>(p1.w)), x1[3]);
  return acc;
}

// Single-dispatch AOT Q8_0 `hc_down` + `/4` SiLU epilogue (zero NAX, M1-M5+):
// Matches `mixer_act_decode.metal.inc` bit-for-bit across all M = 1..=16:
//   - Grid: (N, ceil(M / 4), 1), TG: (256, 1, 1) -> 8 SGs x 32 lanes per (col, 4-row tile).
//   - Exact `kquant.h` `load_vector<bfloat, float, 8, 8>` + `qdot<float, 8, 8, false>`
//     in blocks of 256 (VP = 8 x 32 lanes), processed in chunks of 40 blocks (1 pass for K = 10240).
//   - Simdgroup 0 sums terms in strictly ascending block order before `simd_sum`,
//     preserving the 1-simdgroup chain bit-for-bit regardless of batch size M.
inline float q4_dec_kquant_load_q8_8(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v = float(x[i]);
    sum += v;
    x_thread[i] = v;
  }
  return sum;
}

inline float q4_dec_kquant_qdot_q8_8(
    const device uint8_t* w,
    const thread float (&x_thread)[8],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    accum += x_thread[i] * float(w[i]);
  }
  return scale * accum + sum * bias;
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_hc_down_act_q8_splitk_simd(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    const device bfloat* silu_table [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Qwen4HcDownParams& p [[buffer(6)]],
    threadgroup float* terms [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVP = 8u;
  constexpr uint kBlock = kVP * 32u; // 256
  constexpr uint kChunk = 40u;       // 40 * 256 = 10240 (1 pass); 5 KiB/row dynamic TG memory
  constexpr uint kPer = kChunk / 8u; // 5 blocks per SG

  const uint col_out = group.x;
  const uint row_base = group.y * 4u;
  if (col_out >= p.N || row_base >= p.M) {
    return;
  }
  const uint active = min(4u, p.M - row_base);
  const uint K = p.K;
  const uint N = p.N;
  const uint nb = K >> 8u; // K / 256
  const uint n_groups = K >> 5u;

  const device uint8_t* w_row =
      reinterpret_cast<const device uint8_t*>(w) + ulong(col_out) * ulong(K);
  const device half* s_row = scales + ulong(col_out) * ulong(n_groups);
  const device half* b_row = biases + ulong(col_out) * ulong(n_groups);

#define QWEN4_HC_DOWN_RUN(ACTIVE)                                                 \
  do {                                                                            \
    constexpr uint A = (ACTIVE);                                                  \
    float acc[A];                                                                 \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) acc[r] = 0.0f;                                  \
    for (uint blk_base = 0u; blk_base < nb; blk_base += kChunk) {                 \
      const uint chunk_blocks = min(kChunk, nb - blk_base);                       \
      for (uint j = 0u; j < kPer; ++j) {                                          \
        const uint b = sg * kPer + j;                                             \
        if (b < chunk_blocks) {                                                   \
          const uint col = (blk_base + b) * kBlock + lane * kVP;                  \
          float values[A][8];                                                     \
          float sum[A];                                                           \
          _Pragma("unroll")                                                       \
          for (uint r = 0u; r < A; ++r) {                                         \
            sum[r] = q4_dec_kquant_load_q8_8(                                     \
                x + ulong(row_base + r) * ulong(K) + col, values[r]);             \
          }                                                                       \
          const uint grp = col >> 5u;                                             \
          const float sc = float(s_row[grp]);                                     \
          const float bi = float(b_row[grp]);                                     \
          const device uint8_t* codes = w_row + col;                              \
          _Pragma("unroll")                                                       \
          for (uint r = 0u; r < A; ++r) {                                         \
            terms[(r * kChunk + b) * 32u + lane] =                                \
                q4_dec_kquant_qdot_q8_8(codes, values[r], sc, bi, sum[r]);        \
          }                                                                       \
        }                                                                         \
      }                                                                           \
      threadgroup_barrier(mem_flags::mem_threadgroup);                            \
      if (sg == 0u) {                                                             \
        _Pragma("unroll")                                                         \
        for (uint r = 0u; r < A; ++r) {                                           \
          for (uint b = 0u; b < chunk_blocks; ++b) {                              \
            acc[r] += terms[(r * kChunk + b) * 32u + lane];                       \
          }                                                                       \
        }                                                                         \
      }                                                                           \
      if (blk_base + kChunk < nb) {                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                          \
      }                                                                           \
    }                                                                             \
    if (sg == 0u) {                                                               \
      _Pragma("unroll")                                                           \
      for (uint r = 0u; r < A; ++r) {                                             \
        const float value = simd_sum(acc[r]);                                     \
        if (lane == 0u) {                                                         \
          const bfloat v = bfloat(value);                                         \
          const bfloat scaled = bfloat(v * bfloat(p.post_scale));                 \
          out[ulong(row_base + r) * ulong(N) + ulong(col_out)] =                  \
              silu_table[as_type<ushort>(scaled)];                                \
        }                                                                         \
      }                                                                           \
    }                                                                             \
  } while (0)

  switch (active) {
    case 4u: QWEN4_HC_DOWN_RUN(4u); break;
    case 3u: QWEN4_HC_DOWN_RUN(3u); break;
    case 2u: QWEN4_HC_DOWN_RUN(2u); break;
    default: QWEN4_HC_DOWN_RUN(1u); break;
  }
#undef QWEN4_HC_DOWN_RUN
}

#if __METAL_VERSION__ >= 400
// Stage 1 (Apple10+ NAX, M = 4..16):
// Grid: (ceil(N / 64), splits, 1), TG: (64, 1, 1) -> 2 SGs x 32 cols/SG = 64 cols/TG.
[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_hc_down_act_q8_splitk_nax(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device float* partials [[buffer(4)]],
    constant Qwen4HcDownParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr ushort kRows = 16;
  constexpr ushort kCols = 32;
  constexpr ushort kStep = 32;
  constexpr uint kStage = kCols * kStep;
  constexpr uint kChunks = kRows * 4u; // 64 uint4 chunks

  if (group.y >= p.splits) return;
  const uint tid = sg * 32u + lane;
  const uint col0 = group.x * 64u + sg * 32u;
  const uint n = col0 + lane;
  const uint K = p.K;
  const uint N = p.N;
  const uint M = p.M;
  const uint total_steps = K >> 5u;
  const uint step_begin = (group.y * total_steps) / p.splits;
  const uint step_end = ((group.y + 1u) * total_steps) / p.splits;

  alignas(16) threadgroup half Ws[2 * 2 * kStage];
  alignas(16) threadgroup bfloat As[2 * kRows * kStep];
  threadgroup float stage_s[2 * 2 * 32];
  threadgroup float stage_b[2 * 2 * 32];
  threadgroup float stage_xsum[2 * kRows];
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
  auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const bool n_valid = n < N;
  const uint n_clamped = min(n, N - 1u);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
      w + ulong(n_clamped) * ulong(K >> 2u));
  const device half* s_row = scales + ulong(n_clamped) * ulong(total_steps);
  const device half* b_row = biases + ulong(n_clamped) * ulong(total_steps);

  const uint a_row = tid >> 2u;
  const uint a_col = (tid & 3u) * 8u;
  const bool a_live = (tid < kChunks) && (a_row < M);

  for (uint step = step_begin; step < step_end; ++step) {
    const uint buf = (step - step_begin) & 1u;
    threadgroup half4* dst4 =
        reinterpret_cast<threadgroup half4*>(my_ws + buf * kStage + lane * kStep);
    if (n_valid) {
      const uint4 w0 = w_u4[step * 2u];
      const uint4 w1 = w_u4[step * 2u + 1u];
      dst4[0] = half4(as_type<uchar4>(w0.x));
      dst4[1] = half4(as_type<uchar4>(w0.y));
      dst4[2] = half4(as_type<uchar4>(w0.z));
      dst4[3] = half4(as_type<uchar4>(w0.w));
      dst4[4] = half4(as_type<uchar4>(w1.x));
      dst4[5] = half4(as_type<uchar4>(w1.y));
      dst4[6] = half4(as_type<uchar4>(w1.z));
      dst4[7] = half4(as_type<uchar4>(w1.w));
      stage_s[sg * 64u + buf * 32u + lane] = float(s_row[step]);
      stage_b[sg * 64u + buf * 32u + lane] = float(b_row[step]);
    } else {
#pragma unroll
      for (uint j = 0u; j < 8u; ++j) dst4[j] = half4(0.0h);
      stage_s[sg * 64u + buf * 32u + lane] = 0.0f;
      stage_b[sg * 64u + buf * 32u + lane] = 0.0f;
    }

    const uint4 cur_a = a_live
        ? *reinterpret_cast<const device uint4*>(x + ulong(a_row) * K + step * kStep + a_col)
        : uint4(0u);
    *reinterpret_cast<threadgroup uint4*>(
        As + buf * kRows * kStep + a_row * kStep + a_col) = cur_a;
    const float4 s4 =
        float4(as_type<bfloat4>(cur_a.xy)) + float4(as_type<bfloat4>(cur_a.zw));
    float local_xsum = (s4.x + s4.y) + (s4.z + s4.w);
    local_xsum += simd_shuffle_xor(local_xsum, 1u);
    local_xsum += simd_shuffle_xor(local_xsum, 2u);
    if ((tid & 3u) == 0u) {
      stage_xsum[buf * kRows + a_row] = local_xsum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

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

  const ulong split_base = ulong(group.y) * ulong(M) * ulong(N);
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]);
    const uint c = uint(idx[0]);
    if (r < M && col0 + c < N) {
      partials[split_base + ulong(r) * N + col0 + c] = float(acc[i]);
    }
  }
}
#endif  // __METAL_VERSION__ >= 400

// Stage 2: Deterministic ascending-split FP32 sum + `* post_scale` + BF16 SiLU LUT.
// Grid: (ceil(N / 32), M, 1), TG: (32, 1, 1)
[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_hc_down_act_reduce(
    const device float* partials [[buffer(0)]],
    const device bfloat* silu_table [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Qwen4HcDownParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint col = group.x * 32u + lane;
  const uint row = group.y;
  if (col >= p.N || row >= p.M) {
    return;
  }
  const ulong stride = ulong(p.M) * ulong(p.N);
  const ulong base = ulong(row) * ulong(p.N) + ulong(col);
  float val = 0.0f;
  for (uint sp = 0u; sp < p.splits; ++sp) {
    val += partials[ulong(sp) * stride + base];
  }
  const bfloat scaled = bfloat(bfloat(val) * bfloat(p.post_scale));
  out[base] = silu_table[as_type<ushort>(scaled)];
}

// ============================================================================
// 3. Small Dense BF16 GEMM (`X [M, K] @ W [N, K]^T`, M = 1..=32, K % 8 == 0)
//    Zero transpose, zero row-slicing, optional FP32 output.
//    Grid: (ceil(N / 4), ceil(M / 8), 1), TG: (128, 1, 1) -> 4 SGs x 1 col/SG.
// ============================================================================

inline float q4_bf16_fma8(float acc, float4 w0, float4 w1, uint4 xr) {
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

template <typename OutT>
inline void qwen4_small_dense_bf16_1col(
    const device bfloat* x,
    const device bfloat* w,
    device OutT* out,
    threadgroup float (*sg_part)[4],
    uint M,
    uint N,
    uint K,
    uint2 group,
    uint lane,
    uint sg) {
  const uint n = group.x;
  const uint r0 = group.y * 8u;
  if (n >= N || r0 >= M) {
    return;
  }
  const uint K8 = K >> 3u;
  const uint k_stride = (K8 + 3u) >> 2u;
  const uint k_begin = sg * k_stride;
  const uint k_end = min(K8, k_begin + k_stride);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w + ulong(n) * K);

  if (M == 1u) {
    float acc = 0.0f;
    const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x);
    for (uint k8 = k_begin + lane; k8 < k_end; k8 += 32u) {
      const uint4 wv = w_u4[k8];
      acc = q4_bf16_fma8(acc, float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x_u4[k8]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
      sg_part[0][sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      out[n] = OutT((sg_part[0][0] + sg_part[0][1]) + (sg_part[0][2] + sg_part[0][3]));
    }
    return;
  }

  const uint nr = min(8u, M - r0);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k8 = k_begin + lane; k8 < k_end; k8 += 32u) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    for (uint r = 0u; r < nr; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * K);
      acc[r] = q4_bf16_fma8(acc[r], w0, w1, x_u4[k8]);
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      sg_part[r][sg] = sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < nr) {
    const uint r = lane;
    out[ulong(r0 + r) * N + n] =
        OutT((sg_part[r][0] + sg_part[r][1]) + (sg_part[r][2] + sg_part[r][3]));
  }
}

template <typename OutT>
inline void qwen4_small_dense_bf16_run(
    const device bfloat* x,
    const device bfloat* w,
    device OutT* out,
    uint M,
    uint N,
    uint K,
    uint2 group,
    uint lane,
    uint sg) {
  const uint n = group.x * 4u + sg;
  const uint r0 = group.y * 8u;
  if (n >= N || r0 >= M) {
    return;
  }
  const uint K8 = K >> 3u;
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(w + ulong(n) * K);

  if (M == 1u) {
    float acc = 0.0f;
    const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x);
    for (uint k8 = lane; k8 < K8; k8 += 32u) {
      const uint4 wv = w_u4[k8];
      acc = q4_bf16_fma8(acc, float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x_u4[k8]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
      out[n] = OutT(sum);
    }
    return;
  }

  const uint nr = min(8u, M - r0);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k8 = lane; k8 < K8; k8 += 32u) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    for (uint r = 0u; r < nr; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * K);
      acc[r] = q4_bf16_fma8(acc[r], w0, w1, x_u4[k8]);
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      out[ulong(r0 + r) * N + n] = OutT(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_small_dense_bf16_out_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant Qwen4SmallDenseParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_part[8][4];
  if (p.N <= 128u) {
    qwen4_small_dense_bf16_1col<bfloat>(x, w, out, sg_part, p.M, p.N, p.K, group, lane, sg);
  } else {
    qwen4_small_dense_bf16_run<bfloat>(x, w, out, p.M, p.N, p.K, group, lane, sg);
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_small_dense_bf16_out_f32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant Qwen4SmallDenseParams& p [[buffer(3)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_part[8][4];
  if (p.N <= 128u) {
    qwen4_small_dense_bf16_1col<float>(x, w, out, sg_part, p.M, p.N, p.K, group, lane, sg);
  } else {
    qwen4_small_dense_bf16_run<float>(x, w, out, p.M, p.N, p.K, group, lane, sg);
  }
}

// ============================================================================
// 4. Paired GDN Alpha + Beta FP32 Projection (`qwen4_gdn_ab_proj_f32`)
//    When N_a + N_b <= 128: 1 col/TG (4 SGs cooperating across K) for full GPU occupancy.
//    Otherwise: 4 cols/TG.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_gdn_ab_proj_f32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_a [[buffer(1)]],
    const device bfloat* w_b [[buffer(2)]],
    device float* out_a [[buffer(3)]],
    device float* out_b [[buffer(4)]],
    constant Qwen4SmallDenseParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_part[8][4];
  if (p.N + p.N_b <= 128u) {
    if (group.x < p.N) {
      qwen4_small_dense_bf16_1col<float>(x, w_a, out_a, sg_part, p.M, p.N, p.K, group, lane, sg);
    } else {
      const uint2 g_b = uint2(group.x - p.N, group.y);
      qwen4_small_dense_bf16_1col<float>(x, w_b, out_b, sg_part, p.M, p.N_b, p.K, g_b, lane, sg);
    }
    return;
  }
  const uint tgs_a = (p.N + 3u) >> 2u;
  if (group.x < tgs_a) {
    qwen4_small_dense_bf16_run<float>(x, w_a, out_a, p.M, p.N, p.K, group, lane, sg);
  } else {
    const uint2 g_b = uint2(group.x - tgs_a, group.y);
    qwen4_small_dense_bf16_run<float>(x, w_b, out_b, p.M, p.N_b, p.K, g_b, lane, sg);
  }
}

// ============================================================================
// 5. Fused MoE Router Projection + Shared Gate + Top-K E=512 Selection
// ============================================================================

// Dispatch 1: Computes router FP32 logits `[M, E]` AND pre-sigmoid BF16
// `shared_gate [M]` (row `E`) in one pass!
// Grid: (ceil((E + 1) / 4), ceil(M / 8), 1), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_router_proj_f32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* shared_w [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device bfloat* shared_out [[buffer(4)]],
    constant Qwen4FusedRouterParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint col = group.x * 4u + sg;
  const uint r0 = group.y * 8u;
  if (col > p.E || r0 >= p.M) {
    return;
  }
  const uint K = p.K;
  const uint K8 = K >> 3u;
  const bool is_shared = (col == p.E);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
      is_shared ? shared_w : (gate_w + ulong(col) * K));

  if (p.M == 1u) {
    float acc = 0.0f;
    const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x);
    for (uint k8 = lane; k8 < K8; k8 += 32u) {
      const uint4 wv = w_u4[k8];
      acc = q4_bf16_fma8(acc, float4(as_type<bfloat4>(wv.xy)), float4(as_type<bfloat4>(wv.zw)), x_u4[k8]);
    }
    const float sum = simd_sum(acc);
    if (lane == 0u) {
      if (is_shared) {
        shared_out[0] = bfloat(sum);
      } else {
        logits[col] = sum;
      }
    }
    return;
  }

  const uint nr = min(8u, p.M - r0);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  for (uint k8 = lane; k8 < K8; k8 += 32u) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    for (uint r = 0u; r < nr; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * K);
      acc[r] = q4_bf16_fma8(acc[r], w0, w1, x_u4[k8]);
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      if (is_shared) {
        shared_out[r0 + r] = bfloat(sum);
      } else {
        logits[ulong(r0 + r) * p.E + col] = sum;
      }
    }
  }
}

// Dispatch 2: Exact `routes.metal.inc` probability-first E=512 top-k selection.
// Grid: (M, 1, 1), TG: (128, 1, 1) -> 4 SGs, each thread reads 4 of 512 logits.
// Preserves BF16 probability rounding, `e > id` tie-break, ascending top-k slot
// order (`indices[top_k - 1 - i] = winner`), and sequential BF16 normalization!
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_route_select_e512(
    const device float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device bfloat* out_scores [[buffer(2)]],
    constant Qwen4FusedRouterParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.M) {
    return;
  }
  threadgroup float maxima[32];
  threadgroup float sums[32];
  threadgroup bfloat probs[512];

  if (sg == 0u) {
    maxima[lane] = -INFINITY;
    sums[lane] = 0.0f;
  }
  float values[4];
  float maximum = -INFINITY;
  const ulong row_base = ulong(row) * 512ul;
  for (uint i = 0u; i < 4u; ++i) {
    values[i] = float(bfloat(logits[row_base + tid * 4u + i]));
    maximum = (maximum < values[i]) ? values[i] : maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  maximum = simd_max(maximum);
  if (lane == 0u) maxima[sg] = maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    maximum = simd_max(maxima[lane]);
    if (lane == 0u) maxima[0] = maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float normalizer = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    values[i] = metal::fast::exp(values[i] - maxima[0]);
    normalizer += values[i];
  }
  normalizer = simd_sum(normalizer);
  if (lane == 0u) sums[sg] = normalizer;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    normalizer = simd_sum(sums[lane]);
    if (lane == 0u) sums[0] = normalizer;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  normalizer = 1.0f / sums[0];
  for (uint i = 0u; i < 4u; ++i) {
    probs[tid * 4u + i] = bfloat(values[i] * normalizer);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg != 0u) return;
  float pv[16];
  bool taken[16];
  for (uint i = 0u; i < 16u; ++i) {
    pv[i] = float(probs[lane + i * 32u]);
    taken[i] = false;
  }
  const uint top_k = p.top_k;
  bfloat selected[16];
  uint indices[16];
  for (uint i = 0u; i < top_k; ++i) {
    float best = -INFINITY;
    uint id = 0u;
    for (uint j = 0u; j < 16u; ++j) {
      const uint e = lane + j * 32u;
      if (!taken[j] && (pv[j] > best || (pv[j] == best && e > id))) {
        best = pv[j];
        id = e;
      }
    }
    const float mx = simd_max(best);
    uint winner = simd_max(best == mx ? id : 0u);
    if (isnan(normalizer)) {
      winner = 511u - i;
    }
    const uint slot = top_k - 1u - i;
    indices[slot] = winner;
    selected[slot] = probs[winner];
    for (uint j = 0u; j < 16u; ++j) {
      if (lane + j * 32u == winner) {
        taken[j] = true;
      }
    }
  }
  bfloat denominator = bfloat(0.0f);
  for (uint i = 0u; i < top_k; ++i) {
    denominator = bfloat(selected[i] + denominator);
  }
  if (lane < top_k) {
    out_ids[ulong(row) * top_k + lane] = indices[lane];
    out_scores[ulong(row) * top_k + lane] = bfloat(selected[lane] / denominator);
  }
}

// ============================================================================
// 6. 4-Stream Mean (`qwen4_stream_mean_bf16`)
//    Bit-exact match to `hidden_taps::stream_mean`:
//      (((float(s0) + float(s1)) + float(s2)) + float(s3)) * 0.25f -> bfloat.
//    Grid: (ceil((hidden / 8) / 256), M, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_stream_mean_bf16(
    const device bfloat* x [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant Qwen4StreamMeanParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]) {
  #pragma clang fp contract(off)
  #pragma clang fp reassociate(off)
  const uint c8 = gid.x;
  const uint row = gid.y;
  const uint H8 = p.hidden >> 3u;
  if (row >= p.M || c8 >= H8) {
    return;
  }
  const device uint4* x_u4 =
      reinterpret_cast<const device uint4*>(x + ulong(row) * ulong(p.hc) * ulong(p.hidden));
  const uint4 v0 = x_u4[0u * H8 + c8];
  const uint4 v1 = x_u4[1u * H8 + c8];
  const uint4 v2 = x_u4[2u * H8 + c8];
  const uint4 v3 = x_u4[3u * H8 + c8];

  const float4 a0 = float4(as_type<bfloat4>(v0.xy));
  const float4 a1 = float4(as_type<bfloat4>(v1.xy));
  const float4 a2 = float4(as_type<bfloat4>(v2.xy));
  const float4 a3 = float4(as_type<bfloat4>(v3.xy));
  const float4 s_lo = (((a0 + a1) + a2) + a3) * 0.25f;

  const float4 b0 = float4(as_type<bfloat4>(v0.zw));
  const float4 b1 = float4(as_type<bfloat4>(v1.zw));
  const float4 b2 = float4(as_type<bfloat4>(v2.zw));
  const float4 b3 = float4(as_type<bfloat4>(v3.zw));
  const float4 s_hi = (((b0 + b1) + b2) + b3) * 0.25f;

  uint4 out_v;
  out_v.xy = as_type<uint2>(bfloat4(s_lo));
  out_v.zw = as_type<uint2>(bfloat4(s_hi));
  reinterpret_cast<device uint4*>(out + ulong(row) * ulong(p.hidden))[c8] = out_v;
}

// ============================================================================
// 7. Single-Dispatch Fused `hc_down` (Row-Major or Tiled64 Q8_0) + `hc_inject`
//    (`2 * sigmoid(w / 4)`) & Standalone Prefill `hc_inject_scale` Helper
// ============================================================================

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline bfloat q4_dec_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(fabs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(metal::precise::divide(1.0f, float(denom)));
  return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}

inline bfloat q4_dec_silu_div4_bf16(float value, float post_scale) {
  const bfloat scaled = bfloat(float(bfloat(value)) * post_scale);
  return bfloat(float(scaled) * float(q4_dec_sigmoid_bf16(scaled)));
}

inline bfloat q4_dec_inject_scale_bf16(float value, float post_scale) {
  const bfloat scaled = bfloat(float(bfloat(value)) * post_scale);
  return bfloat(float(q4_dec_sigmoid_bf16(scaled)) * 2.0f);
}
#pragma clang fp contract(fast)

inline float q4_dec_kquant_qdot_q8_8_sym(
    const device uint8_t* w,
    const thread float (&x_thread)[8],
    float scale) {
  const uint2 w2 = *reinterpret_cast<const device uint2*>(w) ^ 0x80808080u;
  const char4 lo = as_type<char4>(w2.x);
  const char4 hi = as_type<char4>(w2.y);
  float accum = x_thread[0] * float(lo.x);
  accum += x_thread[1] * float(lo.y);
  accum += x_thread[2] * float(lo.z);
  accum += x_thread[3] * float(lo.w);
  accum += x_thread[4] * float(hi.x);
  accum += x_thread[5] * float(hi.y);
  accum += x_thread[6] * float(hi.z);
  accum += x_thread[7] * float(hi.w);
  return scale * accum;
}

inline float q4_dec_tiled64_dot32_packed(
    uint4 cur_a,
    uint4 cur_b,
    const device uint4* xr) {
  const uint4 q0 = xr[0];
  const uint4 q1 = xr[1];
  const uint4 q2 = xr[2];
  const uint4 q3 = xr[3];
  float acc = dot(float4(as_type<char4>(cur_a.x)), float4(as_type<bfloat4>(q0.xy)));
  acc += dot(float4(as_type<char4>(cur_a.z)), float4(as_type<bfloat4>(q0.zw)));
  acc += dot(float4(as_type<char4>(cur_b.x)), float4(as_type<bfloat4>(q1.xy)));
  acc += dot(float4(as_type<char4>(cur_b.z)), float4(as_type<bfloat4>(q1.zw)));
  acc += dot(float4(as_type<char4>(cur_a.y)), float4(as_type<bfloat4>(q2.xy)));
  acc += dot(float4(as_type<char4>(cur_a.w)), float4(as_type<bfloat4>(q2.zw)));
  acc += dot(float4(as_type<char4>(cur_b.y)), float4(as_type<bfloat4>(q3.xy)));
  acc += dot(float4(as_type<char4>(cur_b.w)), float4(as_type<bfloat4>(q3.zw)));
  return acc;
}

template <uint A>
inline void q4_dec_hc_inject_bf16_col(
    const device bfloat* x,
    const device bfloat* w_inject,
    device bfloat* out_inject,
    threadgroup float* sg_buf,
    uint row_base,
    uint inj_col,
    uint N_inj,
    uint K,
    float post_scale,
    uint sg,
    uint lane) {
  const uint tid = sg * 32u + lane;
  const uint K8 = K >> 3u;
  const device uint4* w_u4 =
      reinterpret_cast<const device uint4*>(w_inject + ulong(inj_col) * ulong(K));

  float acc[A];
#pragma unroll
  for (uint r = 0u; r < A; ++r) {
    acc[r] = 0.0f;
  }
  for (uint k8 = tid; k8 < K8; k8 += 256u) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
    for (uint r = 0u; r < A; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(row_base + r) * ulong(K));
      acc[r] = q4_bf16_fma8(acc[r], w0, w1, x_u4[k8]);
    }
  }
#pragma unroll
  for (uint r = 0u; r < A; ++r) {
    const float s = simd_sum(acc[r]);
    if (lane == 0u) {
      sg_buf[r * 8u + sg] = s;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
#pragma unroll
    for (uint r = 0u; r < A; ++r) {
      float total = 0.0f;
#pragma unroll
      for (uint s = 0u; s < 8u; ++s) {
        total += sg_buf[r * 8u + s];
      }
      out_inject[ulong(row_base + r) * ulong(N_inj) + ulong(inj_col)] =
          q4_dec_inject_scale_bf16(total, post_scale);
    }
  }
}

// Single-dispatch fused Row-Major Q8_0 (affine or q8_symmetric_128) `hc_down` +
// optional BF16 `hc_inject` (`2 * sigmoid(w / 4)`).
// Grid: (N_down + N_inj, ceil(M / 4), 1), TG: (256, 1, 1), dynamic TG mem:
// `min(M, 4) * 40 * 32 * sizeof(float)`.
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_hc_down_inject_rowmajor(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_down [[buffer(1)]],
    const device half* scales_down [[buffer(2)]],
    const device half* biases_down [[buffer(3)]],
    const device bfloat* w_inject [[buffer(4)]],
    device bfloat* out_down [[buffer(5)]],
    device bfloat* out_inject [[buffer(6)]],
    constant Qwen4HcDownInjectParams& p [[buffer(7)]],
    threadgroup float* terms [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVP = 8u;
  constexpr uint kBlock = kVP * 32u;  // 256
  constexpr uint kChunk = 40u;        // 40 * 256 = 10240 (1 pass)
  constexpr uint kPer = kChunk / 8u;  // 5 blocks per SG

  const uint row_base = group.y * 4u;
  if (row_base >= p.M || group.x >= p.N_down + p.N_inj) {
    return;
  }
  const uint active = min(4u, p.M - row_base);
  const uint K = p.K;

  if (group.x >= p.N_down) {
    const uint inj_col = group.x - p.N_down;
    switch (active) {
      case 4u: q4_dec_hc_inject_bf16_col<4u>(x, w_inject, out_inject, terms, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      case 3u: q4_dec_hc_inject_bf16_col<3u>(x, w_inject, out_inject, terms, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      case 2u: q4_dec_hc_inject_bf16_col<2u>(x, w_inject, out_inject, terms, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      default: q4_dec_hc_inject_bf16_col<1u>(x, w_inject, out_inject, terms, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
    }
    return;
  }

  const uint col_out = group.x;
  const uint N = p.N_down;
  const uint nb = K >> 8u;
  const uint n_groups = K >> 5u;
  const bool has_biases = (p.has_biases != 0u);
  const device uint8_t* w_row =
      reinterpret_cast<const device uint8_t*>(w_down) + ulong(col_out) * ulong(K);
  const device half* s_row = scales_down + ulong(col_out) * ulong(n_groups);
  const device half* b_row =
      has_biases ? (biases_down + ulong(col_out) * ulong(n_groups)) : nullptr;

#define QWEN4_HC_DOWN_INJ_RM_RUN(ACTIVE)                                          \
  do {                                                                            \
    constexpr uint A = (ACTIVE);                                                  \
    float acc[A];                                                                 \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) acc[r] = 0.0f;                                  \
    for (uint blk_base = 0u; blk_base < nb; blk_base += kChunk) {                 \
      const uint chunk_blocks = min(kChunk, nb - blk_base);                       \
      for (uint j = 0u; j < kPer; ++j) {                                          \
        const uint b = sg * kPer + j;                                             \
        if (b < chunk_blocks) {                                                   \
          const uint col = (blk_base + b) * kBlock + lane * kVP;                  \
          float values[A][8];                                                     \
          float sum[A];                                                           \
          _Pragma("unroll")                                                       \
          for (uint r = 0u; r < A; ++r) {                                         \
            sum[r] = q4_dec_kquant_load_q8_8(                                     \
                x + ulong(row_base + r) * ulong(K) + col, values[r]);             \
          }                                                                       \
          const uint grp = col >> 5u;                                             \
          const float sc = float(s_row[grp]);                                     \
          const device uint8_t* codes = w_row + col;                              \
          if (has_biases) {                                                       \
            const float bi = float(b_row[grp]);                                   \
            _Pragma("unroll")                                                     \
            for (uint r = 0u; r < A; ++r) {                                       \
              terms[(r * kChunk + b) * 32u + lane] =                              \
                  q4_dec_kquant_qdot_q8_8(codes, values[r], sc, bi, sum[r]);      \
            }                                                                     \
          } else {                                                                \
            _Pragma("unroll")                                                     \
            for (uint r = 0u; r < A; ++r) {                                       \
              terms[(r * kChunk + b) * 32u + lane] =                              \
                  q4_dec_kquant_qdot_q8_8_sym(codes, values[r], sc);              \
            }                                                                     \
          }                                                                       \
        }                                                                         \
      }                                                                           \
      threadgroup_barrier(mem_flags::mem_threadgroup);                            \
      if (sg == 0u) {                                                             \
        _Pragma("unroll")                                                         \
        for (uint r = 0u; r < A; ++r) {                                           \
          for (uint b = 0u; b < chunk_blocks; ++b) {                              \
            acc[r] += terms[(r * kChunk + b) * 32u + lane];                       \
          }                                                                       \
        }                                                                         \
      }                                                                           \
      if (blk_base + kChunk < nb) {                                               \
        threadgroup_barrier(mem_flags::mem_threadgroup);                          \
      }                                                                           \
    }                                                                             \
    if (sg == 0u) {                                                               \
      _Pragma("unroll")                                                           \
      for (uint r = 0u; r < A; ++r) {                                             \
        const float value = simd_sum(acc[r]);                                     \
        if (lane == 0u) {                                                         \
          out_down[ulong(row_base + r) * ulong(N) + ulong(col_out)] =             \
              q4_dec_silu_div4_bf16(value, p.post_scale);                         \
        }                                                                         \
      }                                                                           \
    }                                                                             \
  } while (0)

  switch (active) {
    case 4u: QWEN4_HC_DOWN_INJ_RM_RUN(4u); break;
    case 3u: QWEN4_HC_DOWN_INJ_RM_RUN(3u); break;
    case 2u: QWEN4_HC_DOWN_INJ_RM_RUN(2u); break;
    default: QWEN4_HC_DOWN_INJ_RM_RUN(1u); break;
  }
#undef QWEN4_HC_DOWN_INJ_RM_RUN
}

// Single-dispatch fused Splash Tiled64 Q8_0 `hc_down` + optional BF16 `hc_inject`
// (`2 * sigmoid(w / 4)`).
// Each `hc_down` TG owns 8 contiguous output columns (256B = 2 full 128B cache lines
// per 32-group, 100% coalesced across lanes `0..7` x 4 sub-groups x 8 SGs = 32 groups
// in flight per TG -> 40 TGs for N=320 + 4 TGs for hc_inject = 44 TGs in ONE dispatch!).
// Grid: (N_down / 8 + N_inj, ceil(M / 4), 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_hc_down_inject_tiled64(
    const device bfloat* x [[buffer(0)]],
    const device uchar* plane0 [[buffer(1)]],
    const device half* meta [[buffer(2)]],
    const device bfloat* w_inject [[buffer(3)]],
    device bfloat* out_down [[buffer(4)]],
    device bfloat* out_inject [[buffer(5)]],
    constant Qwen4HcDownInjectParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_parts[8][4][8];

  const uint row_base = group.y * 4u;
  const uint tiles_down = p.N_down >> 3u;
  if (row_base >= p.M || group.x >= tiles_down + p.N_inj) {
    return;
  }
  const uint active = min(4u, p.M - row_base);
  const uint K = p.K;

  if (group.x >= tiles_down) {
    const uint inj_col = group.x - tiles_down;
    threadgroup float* sg_buf = &tg_parts[0][0][0];
    switch (active) {
      case 4u: q4_dec_hc_inject_bf16_col<4u>(x, w_inject, out_inject, sg_buf, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      case 3u: q4_dec_hc_inject_bf16_col<3u>(x, w_inject, out_inject, sg_buf, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      case 2u: q4_dec_hc_inject_bf16_col<2u>(x, w_inject, out_inject, sg_buf, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
      default: q4_dec_hc_inject_bf16_col<1u>(x, w_inject, out_inject, sg_buf, row_base, inj_col, p.N_inj, K, p.post_scale, sg, lane); break;
    }
    return;
  }

  const uint G = K >> 5u;
  const uint col_local = lane & 7u;
  const uint col = group.x * 8u + col_local;
  const uint plane_tile = col >> 6u;
  const uint plane_row = col & 63u;
  const ulong base_idx = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;
  const uint g_lane = sg * 4u + (lane >> 3u);
  const uint N = p.N_down;

#define QWEN4_HC_DOWN_INJ_T64_RUN(ACTIVE)                                         \
  do {                                                                            \
    constexpr uint A = (ACTIVE);                                                  \
    float acc[A];                                                                 \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) acc[r] = 0.0f;                                  \
    for (uint g = g_lane; g < G; g += 32u) {                                      \
      const uint4 cur_a = p0_base[ulong(g) * 128ul];                              \
      const uint4 cur_b = p0_base[ulong(g) * 128ul + 1ul];                        \
      const float d = float(m_base[ulong(g) * 64ul]);                             \
      _Pragma("unroll")                                                           \
      for (uint r = 0u; r < A; ++r) {                                             \
        const device uint4* xr = reinterpret_cast<const device uint4*>(           \
            x + ulong(row_base + r) * ulong(K) + ulong(g) * 32ul);                \
        acc[r] = fma(d, q4_dec_tiled64_dot32_packed(cur_a, cur_b, xr), acc[r]);   \
      }                                                                           \
    }                                                                             \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) {                                               \
      float v = acc[r];                                                           \
      v += simd_shuffle_xor(v, 8u);                                               \
      v += simd_shuffle_xor(v, 16u);                                              \
      if (lane < 8u) {                                                            \
        tg_parts[sg][r][lane] = v;                                                \
      }                                                                           \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                              \
    if (sg == 0u && lane < 8u) {                                                  \
      _Pragma("unroll")                                                           \
      for (uint r = 0u; r < A; ++r) {                                             \
        float total = 0.0f;                                                       \
        _Pragma("unroll")                                                         \
        for (uint s = 0u; s < 8u; ++s) {                                          \
          total += tg_parts[s][r][lane];                                          \
        }                                                                         \
        out_down[ulong(row_base + r) * ulong(N) + ulong(group.x * 8u + lane)] =   \
            q4_dec_silu_div4_bf16(total, p.post_scale);                           \
      }                                                                           \
    }                                                                             \
  } while (0)

  switch (active) {
    case 4u: QWEN4_HC_DOWN_INJ_T64_RUN(4u); break;
    case 3u: QWEN4_HC_DOWN_INJ_T64_RUN(3u); break;
    case 2u: QWEN4_HC_DOWN_INJ_T64_RUN(2u); break;
    default: QWEN4_HC_DOWN_INJ_T64_RUN(1u); break;
  }
#undef QWEN4_HC_DOWN_INJ_T64_RUN
}

// Standalone AOT prefill helper: `out[i] = bfloat(mul_scale * sigmoid(bfloat(in[i] * inv_hc)))`.
// Eliminates `Divide + Sigmoid + Multiply` (3 dispatches -> 1) in prefill `M > 16`.
// Grid: (ceil(count / 256), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_hc_inject_scale_bf16(
    const device bfloat* in [[buffer(0)]],
    device bfloat* out [[buffer(1)]],
    constant Qwen4HcInjectScaleParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= p.count) {
    return;
  }
  const bfloat scaled = bfloat(float(in[gid]) * p.inv_hc);
  out[gid] = bfloat(float(q4_dec_sigmoid_bf16(scaled)) * p.mul_scale);
}
