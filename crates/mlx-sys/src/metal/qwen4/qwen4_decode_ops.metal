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
//   7. `qwen4_hc_down_inject_{rowmajor,tiled64,tiled64_c4}` + `qwen4_hc_inject_scale_bf16`:
//      single-dispatch fused hc_down + hc_inject.
//   7b. `qwen4_inject_norm_hc_down_inject_{tiled64,tiled64_c4,rowmajor}`:
//      single-dispatch decode (`M == 1`) fused inject_norm + hc_down + hc_inject
//      keeping `xn` in threadgroup SRAM (0-ULP bit-identical).
//   8. `qwen4_hc_prefill_prologue_bf16`:
//      single-dispatch bit-exact prefill HC prologue fusing residual injection +
//      per-stream RMSNorm + per-64 symmetric INT8 activation quantization +
//      BF16 `hc_inject` projection & `2 * sigmoid(w / 4)` scaling.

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

struct Qwen4InjectNormHcDownInjectParams {
  uint32_t hidden;     // H (multiple of 128, <= 3584)
  uint32_t hc;         // 4
  uint32_t N_down;     // 320 / 256 / ...
  uint32_t N_inj;      // 4 (0 if no inject)
  uint32_t K;          // 4 * H
  uint32_t has_branch; // 1 = inject branch*prev_inj + norm; 0 = norm-only
  uint32_t has_biases; // 1 = affine (u8*s + b); 0 = q8_symmetric_128
  uint32_t M;          // live rows 1..=32 (0 defaults to 1 for compatibility)
  float    eps;
  float    post_scale; // 0.25f (1 / hc_count)
  uint32_t _pad1;
  uint32_t _pad2;
};

struct Qwen4HcInjectScaleParams {
  uint32_t count;      // total BF16 elements
  float    inv_hc;     // 0.25f (1 / hc_count)
  float    mul_scale;  // 2.0f
  uint32_t _pad0;
};

struct Qwen4HcPrefillPrologueParams {
  uint32_t rows;       // M (live rows)
  uint32_t M_pad;      // ceil(M / 32) * 32 when has_quant != 0, else M
  uint32_t hidden;     // H (multiple of 128, <= 4096)
  uint32_t hc;         // 4
  float    eps;        // rms_norm_eps
  float    inv_hc;     // 0.25f (1 / hc_count)
  uint32_t has_branch; // 1 = stream = residual + branch * prev_inj; 0 = norm-only
  uint32_t has_inject; // 1 = compute inject_out = 2*sigmoid(bf16(normed @ w_inject^T) * inv_hc)
  uint32_t has_quant;  // 1 = emit per-64 symmetric INT8 (xq, x_sa)
  uint32_t num_sgs;    // 4, 8, or 16 (multiple of 4, <= maxThreads / 32)
  uint32_t _pad0;
  uint32_t _pad1;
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
  const uint num_slices = (H + 127u) / 128u; // 16 slices for H=2048, 20 for H=2560
  const uint num_sgs = p.num_sgs;

  threadgroup float local_sums[32];
  if (sgi == 0u && lane >= num_slices) {
    local_sums[lane] = 0.0f;
  }

  const ulong base4 = (ulong(row) * ulong(W) + ulong(hc) * ulong(H)) >> 2u;
  const ulong branch_base4 = (ulong(row) * ulong(H)) >> 2u;
  const ulong scale_base4 = (ulong(hc) * ulong(H)) >> 2u;
  const device bfloat4* residual4 = reinterpret_cast<const device bfloat4*>(residual);
  const device bfloat4* branch4 = reinterpret_cast<const device bfloat4*>(branch);
  const device float4* scale4 = reinterpret_cast<const device float4*>(scale);
  device bfloat4* stream4 = reinterpret_cast<device bfloat4*>(stream);
  device bfloat4* normed4 = reinterpret_cast<device bfloat4*>(normed);

  const bool has_branch = (p.has_branch != 0u);
  const bfloat inj_t =
      has_branch ? inject[ulong(row) * ulong(p.hc) + ulong(hc)] : bfloat(0.0f);
  const bfloat4 inj4 = bfloat4(inj_t);

  // Fast path when 1 SG owns 1 slice (rows <= 8 for H=2048/2560: 100% of AR decode
  // and verify M <= 8!): zero loop, 1 bfloat4 in registers, prefetch cold `scale4`
  // before the reduction barrier so DRAM latency overlaps with simd_sum + sqrt.
  if (num_sgs == num_slices) {
    const uint lid = sgi * 32u + lane;
    bfloat4 r = bfloat4(bfloat(0.0f));
    float4 sc = float4(0.0f);
    float acc = 0.0f;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      if (lid < NT) {
        r = residual4[base4 + lid];
        if (has_branch) {
          const bfloat4 sp = branch4[branch_base4 + lid] * inj4;
          r = r + sp;
          stream4[base4 + lid] = r;
        }
        sc = scale4[scale_base4 + lid];
        const float4 xf = float4(r);
        const float4 sq = xf * xf;
        acc = sq.x + acc;
        acc = sq.y + acc;
        acc = sq.z + acc;
        acc = sq.w + acc;
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[sgi] = acc;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float denom;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float total = simd_sum(local_sums[lane]);
      const float mean = total * (1.0f / float(H));
      denom = metal::precise::sqrt(mean + p.eps);
    }

    if (lid < NT) {
      const float4 n = float4(r) / denom;
      normed4[base4 + lid] = bfloat4(n * sc);
    }
    return;
  }

  // General multi-slice path (rows > 8 or small max_sgs): vectorized bfloat4/float4
  // keeping up to 5 slices in registers and prefetching slice 0's scale4 before barrier.
  bfloat4 kept[5];
  float4 sc0 = float4(0.0f);
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    uint si = 0u;
    for (uint g = sgi; g < num_slices; g += num_sgs, ++si) {
      const uint lid = g * 32u + lane;
      float acc = 0.0f;
      if (lid < NT) {
        bfloat4 r = residual4[base4 + lid];
        if (has_branch) {
          const bfloat4 sp = branch4[branch_base4 + lid] * inj4;
          r = r + sp;
          stream4[base4 + lid] = r;
        }
        if (si < 5u) {
          kept[si] = r;
        }
        if (si == 0u) {
          sc0 = scale4[scale_base4 + lid];
        }
        const float4 xf = float4(r);
        const float4 sq = xf * xf;
        acc = sq.x + acc;
        acc = sq.y + acc;
        acc = sq.z + acc;
        acc = sq.w + acc;
      }
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[g] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float denom;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float total = simd_sum(local_sums[lane]);
    const float mean = total * (1.0f / float(H));
    denom = metal::precise::sqrt(mean + p.eps);
  }

  uint si = 0u;
  for (uint g = sgi; g < num_slices; g += num_sgs, ++si) {
    const uint lid = g * 32u + lane;
    if (lid < NT) {
      const bfloat4 rv = (si < 5u)
          ? kept[si]
          : (has_branch ? stream4[base4 + lid] : residual4[base4 + lid]);
      const float4 sc = (si == 0u) ? sc0 : scale4[scale_base4 + lid];
      const float4 n = float4(rv) / denom;
      normed4[base4 + lid] = bfloat4(n * sc);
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

template <uint NR, typename OutT>
inline void q4_small_dense_1col_nr(
    const device bfloat* x,
    const device uint4* w_u4,
    device OutT* out,
    threadgroup float (*sg_part)[4],
    uint n,
    uint r0,
    uint N,
    uint K,
    uint k_begin,
    uint k_end,
    uint lane,
    uint sg) {
  float acc[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    acc[r] = 0.0f;
  }

  uint k8 = k_begin + lane;
  for (; k8 + 32u < k_end; k8 += 64u) {
    const uint4 wva = w_u4[k8];
    const uint4 wvb = w_u4[k8 + 32u];
    const float4 wa0 = float4(as_type<bfloat4>(wva.xy));
    const float4 wa1 = float4(as_type<bfloat4>(wva.zw));
    const float4 wb0 = float4(as_type<bfloat4>(wvb.xy));
    const float4 wb1 = float4(as_type<bfloat4>(wvb.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xva = x_u4[k8];
      const uint4 xvb = x_u4[k8 + 32u];
      acc[r] += dot(wa0, float4(as_type<bfloat4>(xva.xy)));
      acc[r] += dot(wa1, float4(as_type<bfloat4>(xva.zw)));
      acc[r] += dot(wb0, float4(as_type<bfloat4>(xvb.xy)));
      acc[r] += dot(wb1, float4(as_type<bfloat4>(xvb.zw)));
    }
  }
  if (k8 < k_end) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xv = x_u4[k8];
      acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy)));
      acc[r] += dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      sg_part[r][sg] = sum;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < NR) {
    out[ulong(r0 + lane) * ulong(N) + ulong(n)] = OutT(
        (sg_part[lane][0] + sg_part[lane][1]) +
        (sg_part[lane][2] + sg_part[lane][3]));
  }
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
  const device uint4* w_u4 =
      reinterpret_cast<const device uint4*>(w + ulong(n) * ulong(K));
  const uint nr = min(8u, M - r0);
  switch (nr) {
    case 8u: q4_small_dense_1col_nr<8u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 7u: q4_small_dense_1col_nr<7u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 6u: q4_small_dense_1col_nr<6u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 5u: q4_small_dense_1col_nr<5u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 4u: q4_small_dense_1col_nr<4u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 3u: q4_small_dense_1col_nr<3u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    case 2u: q4_small_dense_1col_nr<2u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
    default: q4_small_dense_1col_nr<1u>(x, w_u4, out, sg_part, n, r0, N, K, k_begin, k_end, lane, sg); break;
  }
}

template <uint NR, typename OutT>
inline void q4_small_dense_run_nr(
    const device bfloat* x,
    const device uint4* w_u4,
    device OutT* out,
    uint n,
    uint r0,
    uint N,
    uint K,
    uint lane) {
  const uint K8 = K >> 3u;
  float acc[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    acc[r] = 0.0f;
  }

  uint k8 = lane;
  for (; k8 + 32u < K8; k8 += 64u) {
    const uint4 wva = w_u4[k8];
    const uint4 wvb = w_u4[k8 + 32u];
    const float4 wa0 = float4(as_type<bfloat4>(wva.xy));
    const float4 wa1 = float4(as_type<bfloat4>(wva.zw));
    const float4 wb0 = float4(as_type<bfloat4>(wvb.xy));
    const float4 wb1 = float4(as_type<bfloat4>(wvb.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xva = x_u4[k8];
      const uint4 xvb = x_u4[k8 + 32u];
      acc[r] += dot(wa0, float4(as_type<bfloat4>(xva.xy)));
      acc[r] += dot(wa1, float4(as_type<bfloat4>(xva.zw)));
      acc[r] += dot(wb0, float4(as_type<bfloat4>(xvb.xy)));
      acc[r] += dot(wb1, float4(as_type<bfloat4>(xvb.zw)));
    }
  }
  if (k8 < K8) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xv = x_u4[k8];
      acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy)));
      acc[r] += dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      out[ulong(r0 + r) * ulong(N) + ulong(n)] = OutT(sum);
    }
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
  const device uint4* w_u4 =
      reinterpret_cast<const device uint4*>(w + ulong(n) * ulong(K));
  const uint nr = min(8u, M - r0);
  switch (nr) {
    case 8u: q4_small_dense_run_nr<8u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 7u: q4_small_dense_run_nr<7u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 6u: q4_small_dense_run_nr<6u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 5u: q4_small_dense_run_nr<5u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 4u: q4_small_dense_run_nr<4u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 3u: q4_small_dense_run_nr<3u>(x, w_u4, out, n, r0, N, K, lane); break;
    case 2u: q4_small_dense_run_nr<2u>(x, w_u4, out, n, r0, N, K, lane); break;
    default: q4_small_dense_run_nr<1u>(x, w_u4, out, n, r0, N, K, lane); break;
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
// Grid: (ceil((E + 1) / sg_per_tg), ceil(M / 8), 1), TG: (64, 1, 1) (2 SGs/TG
// -> 129 TGs for E=256 / 257 TGs for E=512, balanced across 40-core M5 Max!).
template <uint NR>
inline void q4_moe_router_proj_nr(
    const device bfloat* x,
    const device uint4* w_u4,
    device float* logits,
    device bfloat* shared_out,
    uint col,
    uint r0,
    uint K,
    uint E,
    bool is_shared,
    uint lane) {
  const uint K8 = K >> 3u;
  float acc[NR];
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    acc[r] = 0.0f;
  }

  uint k8 = lane;
  for (; k8 + 32u < K8; k8 += 64u) {
    const uint4 wva = w_u4[k8];
    const uint4 wvb = w_u4[k8 + 32u];
    const float4 wa0 = float4(as_type<bfloat4>(wva.xy));
    const float4 wa1 = float4(as_type<bfloat4>(wva.zw));
    const float4 wb0 = float4(as_type<bfloat4>(wvb.xy));
    const float4 wb1 = float4(as_type<bfloat4>(wvb.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xva = x_u4[k8];
      const uint4 xvb = x_u4[k8 + 32u];
      acc[r] += dot(wa0, float4(as_type<bfloat4>(xva.xy)));
      acc[r] += dot(wa1, float4(as_type<bfloat4>(xva.zw)));
      acc[r] += dot(wb0, float4(as_type<bfloat4>(xvb.xy)));
      acc[r] += dot(wb1, float4(as_type<bfloat4>(xvb.zw)));
    }
  }
  if (k8 < K8) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
    for (uint r = 0u; r < NR; ++r) {
      const device uint4* x_u4 =
          reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K));
      const uint4 xv = x_u4[k8];
      acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy)));
      acc[r] += dot(w1, float4(as_type<bfloat4>(xv.zw)));
    }
  }
#pragma unroll
  for (uint r = 0u; r < NR; ++r) {
    const float sum = simd_sum(acc[r]);
    if (lane == 0u) {
      if (is_shared) {
        shared_out[r0 + r] = bfloat(sum);
      } else {
        logits[ulong(r0 + r) * ulong(E) + ulong(col)] = sum;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_router_proj_f32(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* shared_w [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device bfloat* shared_out [[buffer(4)]],
    constant Qwen4FusedRouterParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint sg_per_tg = tg_size.x >> 5u;
  const uint col = group.x * sg_per_tg + sg;
  const uint r0 = group.y * 8u;
  if (col > p.E || r0 >= p.M) {
    return;
  }
  const bool is_shared = (col == p.E);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
      is_shared ? shared_w : (gate_w + ulong(col) * ulong(p.K)));
  const uint nr = min(8u, p.M - r0);
  switch (nr) {
    case 8u: q4_moe_router_proj_nr<8u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 7u: q4_moe_router_proj_nr<7u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 6u: q4_moe_router_proj_nr<6u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 5u: q4_moe_router_proj_nr<5u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 4u: q4_moe_router_proj_nr<4u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 3u: q4_moe_router_proj_nr<3u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 2u: q4_moe_router_proj_nr<2u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    default: q4_moe_router_proj_nr<1u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
  }
}

// Versioned M=1..=16 router projection (`qwen4_moe_router_proj_f32_m16`):
// halves gate_w/shared_w DRAM reads for M = 9..=16 with identical `k8 += 64u`
// accumulation order (0-ULP bit-exact with `qwen4_moe_router_proj_f32`).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_router_proj_f32_m16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* shared_w [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device bfloat* shared_out [[buffer(4)]],
    constant Qwen4FusedRouterParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint sg_per_tg = tg_size.x >> 5u;
  const uint col = group.x * sg_per_tg + sg;
  const uint r0 = group.y * 16u;
  if (col > p.E || r0 >= p.M) {
    return;
  }
  const bool is_shared = (col == p.E);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
      is_shared ? shared_w : (gate_w + ulong(col) * ulong(p.K)));
  const uint nr = min(16u, p.M - r0);
  switch (nr) {
    case 16u: q4_moe_router_proj_nr<16u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 15u: q4_moe_router_proj_nr<15u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 14u: q4_moe_router_proj_nr<14u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 13u: q4_moe_router_proj_nr<13u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 12u: q4_moe_router_proj_nr<12u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 11u: q4_moe_router_proj_nr<11u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 10u: q4_moe_router_proj_nr<10u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 9u:  q4_moe_router_proj_nr<9u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 8u:  q4_moe_router_proj_nr<8u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 7u:  q4_moe_router_proj_nr<7u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 6u:  q4_moe_router_proj_nr<6u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 5u:  q4_moe_router_proj_nr<5u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 4u:  q4_moe_router_proj_nr<4u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 3u:  q4_moe_router_proj_nr<3u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 2u:  q4_moe_router_proj_nr<2u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    default:  q4_moe_router_proj_nr<1u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
  }
}

// Versioned M=17..=24 router projection (`qwen4_moe_router_proj_f32_m24`):
// reads gate_w/shared_w ONCE for M = 17..=24 with identical `k8 += 64u`
// accumulation order (0-ULP bit-exact with `qwen4_moe_router_proj_f32`).
[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_router_proj_f32_m24(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* gate_w [[buffer(1)]],
    const device bfloat* shared_w [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device bfloat* shared_out [[buffer(4)]],
    constant Qwen4FusedRouterParams& p [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint2 tg_size [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint sg_per_tg = tg_size.x >> 5u;
  const uint col = group.x * sg_per_tg + sg;
  const uint r0 = group.y * 24u;
  if (col > p.E || r0 >= p.M) {
    return;
  }
  const bool is_shared = (col == p.E);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(
      is_shared ? shared_w : (gate_w + ulong(col) * ulong(p.K)));
  const uint nr = min(24u, p.M - r0);
  switch (nr) {
    case 24u: q4_moe_router_proj_nr<24u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 23u: q4_moe_router_proj_nr<23u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 22u: q4_moe_router_proj_nr<22u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 21u: q4_moe_router_proj_nr<21u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 20u: q4_moe_router_proj_nr<20u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 19u: q4_moe_router_proj_nr<19u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 18u: q4_moe_router_proj_nr<18u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    case 17u: q4_moe_router_proj_nr<17u>(x, w_u4, logits, shared_out, col, r0, p.K, p.E, is_shared, lane); break;
    default:
      for (uint r_off = 0u; r_off < nr; r_off += 8u) {
        const uint chunk = min(8u, nr - r_off);
        switch (chunk) {
          case 8u: q4_moe_router_proj_nr<8u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 7u: q4_moe_router_proj_nr<7u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 6u: q4_moe_router_proj_nr<6u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 5u: q4_moe_router_proj_nr<5u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 4u: q4_moe_router_proj_nr<4u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 3u: q4_moe_router_proj_nr<3u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          case 2u: q4_moe_router_proj_nr<2u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
          default: q4_moe_router_proj_nr<1u>(x, w_u4, logits, shared_out, col, r0 + r_off, p.K, p.E, is_shared, lane); break;
        }
      }
      break;
  }
}

// Dispatch 2: Single-SG (32-thread) register-resident probability-first E={256,512}
// top-k selection with ZERO threadgroup barriers and ZERO threadgroup memory!
// Grid: (M, 1, 1), TG: (32, 1, 1) -> each lane loads E/128 float4 vectors coalesced.
// Preserves BF16 probability rounding, `e > id` tie-break, ascending top-k slot
// order (`indices[top_k - 1 - i] = winner`), and sequential BF16 normalization.
template <uint E>
inline void qwen4_moe_route_select_impl(
    const device float* logits,
    device uint* out_ids,
    device bfloat* out_scores,
    constant Qwen4FusedRouterParams& p,
    uint row,
    uint lane) {
  static_assert((E % 128u) == 0u, "E must be a multiple of 128");
  constexpr uint QuadsPerLane = E / 128u; // 2 for E=256, 4 for E=512
  constexpr uint PerLane = E / 32u;       // 8 for E=256, 16 for E=512
  if (row >= p.M) {
    return;
  }

  const device float4* row_f4 =
      reinterpret_cast<const device float4*>(logits + ulong(row) * ulong(E));
  float vals[PerLane];
  float maximum = -INFINITY;
#pragma unroll
  for (uint q = 0u; q < QuadsPerLane; ++q) {
    const float4 v4 = float4(bfloat4(row_f4[q * 32u + lane]));
    vals[q * 4u + 0u] = v4.x;
    vals[q * 4u + 1u] = v4.y;
    vals[q * 4u + 2u] = v4.z;
    vals[q * 4u + 3u] = v4.w;
    maximum = (maximum < v4.x) ? v4.x : maximum;
    maximum = (maximum < v4.y) ? v4.y : maximum;
    maximum = (maximum < v4.z) ? v4.z : maximum;
    maximum = (maximum < v4.w) ? v4.w : maximum;
  }
  maximum = simd_max(maximum);

  float normalizer = 0.0f;
#pragma unroll
  for (uint i = 0u; i < PerLane; ++i) {
    vals[i] = metal::fast::exp(vals[i] - maximum);
    normalizer += vals[i];
  }
  normalizer = simd_sum(normalizer);
  const float inv = 1.0f / normalizer;

  const bool is_nan = isnan(inv);
  // Pack ((bf16_bits + 1) << 10) | e into uint32: softmax probs are non-negative so
  // unsigned bit order matches float order + `e > id` tie-break in 1 single simd_max/round!
  uint keys[PerLane];
#pragma unroll
  for (uint j = 0u; j < PerLane; ++j) {
    const uint q = j >> 2u;
    const uint c = j & 3u;
    const uint e = (q * 32u + lane) * 4u + c;
    const ushort bits = as_type<ushort>(bfloat(vals[j] * inv)) & ushort(0x7FFFu);
    keys[j] = ((uint(bits) + 1u) << 10u) | e;
  }

  const uint top_k = p.top_k;
  bfloat selected[16];
  uint indices[16];
  for (uint i = 0u; i < top_k; ++i) {
    uint best_key = 0u;
#pragma unroll
    for (uint j = 0u; j < PerLane; ++j) {
      best_key = max(best_key, keys[j]);
    }
    const uint win_key = simd_max(best_key);
    uint winner;
    bfloat win_prob;
    if (is_nan) {
      winner = (E - 1u) - i;
      win_prob = bfloat(inv);
    } else {
      winner = win_key & 0x3FFu;
      win_prob = as_type<bfloat>(ushort((win_key >> 10u) - 1u));
    }
    const uint slot = top_k - 1u - i;
    indices[slot] = winner;
    selected[slot] = win_prob;
#pragma unroll
    for (uint j = 0u; j < PerLane; ++j) {
      if (keys[j] == win_key) {
        keys[j] = 0u;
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

[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_route_select_e512(
    const device float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device bfloat* out_scores [[buffer(2)]],
    constant Qwen4FusedRouterParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  qwen4_moe_route_select_impl<512u>(logits, out_ids, out_scores, p, row, lane);
}

[[kernel, max_total_threads_per_threadgroup(32)]] void qwen4_moe_route_select_e256(
    const device float* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device bfloat* out_scores [[buffer(2)]],
    constant Qwen4FusedRouterParams& p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  qwen4_moe_route_select_impl<256u>(logits, out_ids, out_scores, p, row, lane);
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

#if __METAL_VERSION__ >= 400
inline ushort2 q4_dec_t64_coord(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

template <ushort FragRows>
inline void q4_dec_hc_down_nax_bn16_s1(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* w_inject,
    device float* partials,
    device bfloat* out_inject,
    constant Qwen4HcDownInjectParams& p,
    threadgroup float (*parts)[16][16],
    uint tgid,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint N = p.N_down;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint splits = p._pad0;
  const uint n_tiles = N >> 4u;
  const uint down_tgs = n_tiles * splits;
  if (tgid >= down_tgs + p.N_inj) {
    return;
  }
  const uint tid = sg * 32u + lane;

  if (tgid >= down_tgs) {
    const uint inj_col = tgid - down_tgs;
    const uint K8 = K >> 3u;
    const device uint4* w_u4 =
        reinterpret_cast<const device uint4*>(w_inject + ulong(inj_col) * ulong(K));
    threadgroup float* sg_buf = &parts[0][0][0];
    for (uint r0 = 0u; r0 < M; r0 += 8u) {
      const uint nr = min(8u, M - r0);
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (nr == 8u) {
        for (uint k8 = tid; k8 < K8; k8 += 256u) {
          const uint4 wv = w_u4[k8];
          const float4 w0 = float4(as_type<bfloat4>(wv.xy));
          const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const uint4 xv =
                reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K))[k8];
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
                dot(w1, float4(as_type<bfloat4>(xv.zw)));
          }
        }
      } else {
        for (uint k8 = tid; k8 < K8; k8 += 256u) {
          const uint4 wv = w_u4[k8];
          const float4 w0 = float4(as_type<bfloat4>(wv.xy));
          const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            if (r < nr) {
              const uint4 xv =
                  reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K))[k8];
              acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
                  dot(w1, float4(as_type<bfloat4>(xv.zw)));
            }
          }
        }
      }
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        if (r < nr) {
          const float s = simd_sum(acc[r]);
          if (lane == 0u) {
            sg_buf[r * 8u + sg] = s;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u && lane < nr) {
        float sum = 0.0f;
#pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
          sum += sg_buf[lane * 8u + s];
        }
        out_inject[ulong(r0 + lane) * ulong(p.N_inj) + ulong(inj_col)] =
            q4_dec_inject_scale_bf16(sum, p.post_scale);
      }
      if (r0 + 8u < M) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  const uint split = tgid / n_tiles;
  const uint tile_x = tgid - split * n_tiles;
  const uint col0 = tile_x * 16u;
  const uint begin = (split * G) / splits;
  const uint end = ((split + 1u) * G) / splits;

  constexpr auto desc = matmul2d_descriptor(
      FragRows, 16, 16, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat* x_rows = const_cast<device bfloat*>(x);
  const array<int, 2> x_strides{1, int(K)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice_proto = tensor(x_rows, extents<int, 16, FragRows>(), x_strides);
  auto sums = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    sums[e] = 0.0f;
  }

  const ushort2 coord = q4_dec_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;
  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
  const device half* cm = meta + base_rec;
  const bool full = (M == uint(FragRows));

  for (uint g = begin + sg; g < end; g += 8u) {
    const device uchar* g0 = c0 + ulong(g) * 64ul * 32ul;
    const device half* gm = cm + ulong(g) * 64ul;
#pragma unroll
    for (ushort j = 0; j < 2; ++j) {
      const uint2 q =
          *reinterpret_cast<const device uint2*>(g0 + ulong(8u * uint(j)) * 32ul);
      const half d = gm[8u * uint(j)];
      const half4 lo = half4(as_type<char4>(q.x)) * d;
      const half4 hi = half4(as_type<char4>(q.y)) * d;
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4u * j + i] = lo[i];
        second[4u * j + i] = hi[i];
      }
    }
    if (full) {
      auto a = tensor(x_rows + ulong(g * 32u), extents<int, 16, FragRows>(), x_strides);
      op.run(a, first, sums);
      auto b = tensor(x_rows + ulong(g * 32u + 16u), extents<int, 16, FragRows>(), x_strides);
      op.run(b, second, sums);
    } else {
      auto a = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u), dextents<int, 2>{16, int(M)}, x_strides);
      op.run(a, first, sums);
      auto b = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows + ulong(g * 32u + 16u), dextents<int, 2>{16, int(M)}, x_strides);
      op.run(b, second, sums);
    }
  }

#pragma unroll
  for (ushort e = 0; e < sums.get_capacity(); ++e) {
    if (!sums.is_valid_element(e)) {
      continue;
    }
    const auto idx = sums.get_multidimensional_index(e);
    const uint lr = uint(idx[1]);
    const uint lc = uint(idx[0]);
    if (lr < M) {
      parts[sg][lr][lc] = float(sums[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr uint kTotalOut = uint(FragRows) * 16u;
  for (uint idx = tid; idx < kTotalOut; idx += 256u) {
    const uint lr = idx >> 4u;
    const uint lc = idx & 15u;
    if (lr >= M) {
      continue;
    }
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      total += parts[s][lr][lc];
    }
    partials[(ulong(split) * ulong(M) + ulong(lr)) * ulong(N) + ulong(col0 + lc)] = total;
  }
}

// Dual-accumulator M = 17..=32 Stage 1 NAX helper: shares dequantized Tiled64
// weight fragments across rows 0..15 and 16..M-1 (zero extra weight reads or TG mem).
inline void q4_dec_hc_down_nax_bn16_s1_m32(
    const device bfloat* x,
    const device uchar* plane0,
    const device half* meta,
    const device bfloat* w_inject,
    device float* partials,
    device bfloat* out_inject,
    constant Qwen4HcDownInjectParams& p,
    threadgroup float (*parts)[16][16],
    uint tgid,
    uint sg,
    uint lane) {
  const uint M = p.M;
  const uint M_hi = M - 16u;
  const uint N = p.N_down;
  const uint K = p.K;
  const uint G = K >> 5u;
  const uint splits = p._pad0;
  const uint n_tiles = N >> 4u;
  const uint down_tgs = n_tiles * splits;
  if (tgid >= down_tgs + p.N_inj) {
    return;
  }
  const uint tid = sg * 32u + lane;

  if (tgid >= down_tgs) {
    const uint inj_col = tgid - down_tgs;
    const uint K8 = K >> 3u;
    const device uint4* w_u4 =
        reinterpret_cast<const device uint4*>(w_inject + ulong(inj_col) * ulong(K));
    threadgroup float* sg_buf = &parts[0][0][0];
    for (uint r0 = 0u; r0 < M; r0 += 8u) {
      const uint nr = min(8u, M - r0);
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (nr == 8u) {
        for (uint k8 = tid; k8 < K8; k8 += 256u) {
          const uint4 wv = w_u4[k8];
          const float4 w0 = float4(as_type<bfloat4>(wv.xy));
          const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const uint4 xv =
                reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K))[k8];
            acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
                dot(w1, float4(as_type<bfloat4>(xv.zw)));
          }
        }
      } else {
        for (uint k8 = tid; k8 < K8; k8 += 256u) {
          const uint4 wv = w_u4[k8];
          const float4 w0 = float4(as_type<bfloat4>(wv.xy));
          const float4 w1 = float4(as_type<bfloat4>(wv.zw));
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            if (r < nr) {
              const uint4 xv =
                  reinterpret_cast<const device uint4*>(x + ulong(r0 + r) * ulong(K))[k8];
              acc[r] += dot(w0, float4(as_type<bfloat4>(xv.xy))) +
                  dot(w1, float4(as_type<bfloat4>(xv.zw)));
            }
          }
        }
      }
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        if (r < nr) {
          const float s = simd_sum(acc[r]);
          if (lane == 0u) {
            sg_buf[r * 8u + sg] = s;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg == 0u && lane < nr) {
        float sum = 0.0f;
#pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
          sum += sg_buf[lane * 8u + s];
        }
        out_inject[ulong(r0 + lane) * ulong(p.N_inj) + ulong(inj_col)] =
            q4_dec_inject_scale_bf16(sum, p.post_scale);
      }
      if (r0 + 8u < M) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    return;
  }

  const uint split = tgid / n_tiles;
  const uint tile_x = tgid - split * n_tiles;
  const uint col0 = tile_x * 16u;
  const uint begin = (split * G) / splits;
  const uint end = ((split + 1u) * G) / splits;

  constexpr auto desc = matmul2d_descriptor(
      16, 16, 16, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  device bfloat* x_rows0 = const_cast<device bfloat*>(x);
  device bfloat* x_rows1 = x_rows0 + 16ul * ulong(K);
  const array<int, 2> x_strides{1, int(K)};
  auto first = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto second = op.template get_right_input_cooperative_tensor<bfloat, half, float>();
  auto slice_proto = tensor(x_rows0, extents<int, 16, 16>(), x_strides);
  auto sums0 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
  auto sums1 = op.template get_destination_cooperative_tensor<
      decltype(slice_proto), decltype(first), float>();
#pragma unroll
  for (ushort e = 0; e < sums0.get_capacity(); ++e) {
    sums0[e] = 0.0f;
    sums1[e] = 0.0f;
  }

  const ushort2 coord = q4_dec_t64_coord(ushort(lane));
  const ushort chunk = coord.x >> 2u;
  const uint plane_tile = col0 >> 6u;
  const uint plane_row = (col0 & 63u) + uint(coord.y);
  const ulong base_rec = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uchar* c0 = plane0 + base_rec * 32ul + ulong(chunk) * 8ul;
  const device half* cm = meta + base_rec;
  const bool full_hi = (M_hi == 16u);

  for (uint g = begin + sg; g < end; g += 8u) {
    const device uchar* g0 = c0 + ulong(g) * 64ul * 32ul;
    const device half* gm = cm + ulong(g) * 64ul;
#pragma unroll
    for (ushort j = 0; j < 2; ++j) {
      const uint2 q =
          *reinterpret_cast<const device uint2*>(g0 + ulong(8u * uint(j)) * 32ul);
      const half d = gm[8u * uint(j)];
      const half4 lo = half4(as_type<char4>(q.x)) * d;
      const half4 hi = half4(as_type<char4>(q.y)) * d;
#pragma unroll
      for (ushort i = 0; i < 4; ++i) {
        first[4u * j + i] = lo[i];
        second[4u * j + i] = hi[i];
      }
    }
    auto a0 = tensor(x_rows0 + ulong(g * 32u), extents<int, 16, 16>(), x_strides);
    op.run(a0, first, sums0);
    auto b0 = tensor(x_rows0 + ulong(g * 32u + 16u), extents<int, 16, 16>(), x_strides);
    op.run(b0, second, sums0);
    if (full_hi) {
      auto a1 = tensor(x_rows1 + ulong(g * 32u), extents<int, 16, 16>(), x_strides);
      op.run(a1, first, sums1);
      auto b1 = tensor(x_rows1 + ulong(g * 32u + 16u), extents<int, 16, 16>(), x_strides);
      op.run(b1, second, sums1);
    } else {
      auto a1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows1 + ulong(g * 32u), dextents<int, 2>{16, int(M_hi)}, x_strides);
      op.run(a1, first, sums1);
      auto b1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          x_rows1 + ulong(g * 32u + 16u), dextents<int, 2>{16, int(M_hi)}, x_strides);
      op.run(b1, second, sums1);
    }
  }

#pragma unroll
  for (ushort e = 0; e < sums0.get_capacity(); ++e) {
    if (!sums0.is_valid_element(e)) {
      continue;
    }
    const auto idx = sums0.get_multidimensional_index(e);
    parts[sg][uint(idx[1])][uint(idx[0])] = float(sums0[e]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 256u; idx += 256u) {
    const uint lr = idx >> 4u;
    const uint lc = idx & 15u;
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      total += parts[s][lr][lc];
    }
    partials[(ulong(split) * ulong(M) + ulong(lr)) * ulong(N) + ulong(col0 + lc)] = total;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
  for (ushort e = 0; e < sums1.get_capacity(); ++e) {
    if (!sums1.is_valid_element(e)) {
      continue;
    }
    const auto idx = sums1.get_multidimensional_index(e);
    const uint lr = uint(idx[1]);
    if (lr < M_hi) {
      parts[sg][lr][uint(idx[0])] = float(sums1[e]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint idx = tid; idx < 256u; idx += 256u) {
    const uint lr = idx >> 4u;
    const uint lc = idx & 15u;
    if (lr >= M_hi) {
      continue;
    }
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      total += parts[s][lr][lc];
    }
    partials[(ulong(split) * ulong(M) + ulong(16u + lr)) * ulong(N) + ulong(col0 + lc)] = total;
  }
}

// Apple10+ NAX split-K BN=16 Stage 1 (`p._pad1 == 0`) and Stage 2 (`p._pad1 == 1`)
// fused Splash Tiled64 Q8_0 `hc_down` + optional BF16 `hc_inject` for batched M = 5..=32.
// Kept in its own `_nax` kernel entry point so Apple7-9 GPUs can load the SIMD
// `qwen4_hc_down_inject_tiled64` kernel without hitting cooperative_tensor pipeline errors.
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_hc_down_inject_tiled64_nax(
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
  threadgroup float nax_parts[8][16][16];
  if (p._pad1 == 1u) {
    const ulong gid = ulong(group.x) * 256ul + ulong(sg * 32u + lane);
    const ulong total = ulong(p.M) * ulong(p.N_down);
    if (gid >= total) {
      return;
    }
    const device float* partials = reinterpret_cast<const device float*>(x);
    float acc = 0.0f;
    for (uint s = 0u; s < p._pad0; ++s) {
      acc += partials[ulong(s) * total + gid];
    }
    out_down[gid] = q4_dec_silu_div4_bf16(acc, p.post_scale);
    return;
  }
  device float* partials = reinterpret_cast<device float*>(out_down);
  if (p.M <= 8u) {
    q4_dec_hc_down_nax_bn16_s1<8>(
        x, plane0, meta, w_inject, partials, out_inject, p, nax_parts, group.x, sg, lane);
  } else if (p.M <= 16u) {
    q4_dec_hc_down_nax_bn16_s1<16>(
        x, plane0, meta, w_inject, partials, out_inject, p, nax_parts, group.x, sg, lane);
  } else {
    q4_dec_hc_down_nax_bn16_s1_m32(
        x, plane0, meta, w_inject, partials, out_inject, p, nax_parts, group.x, sg, lane);
  }
}
#endif

// Single-dispatch fused Splash Tiled64 Q8_0 `hc_down` + optional BF16 `hc_inject`
// (`2 * sigmoid(w / 4)`), pure SIMD (Apple7+).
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
    if (g_lane < G) {                                                             \
      uint4 cur_a = p0_base[ulong(g_lane) * 128ul];                               \
      uint4 cur_b = p0_base[ulong(g_lane) * 128ul + 1ul];                         \
      float cur_d = float(m_base[ulong(g_lane) * 64ul]);                          \
      for (uint g = g_lane; g < G; g += 32u) {                                    \
        const uint g_next = g + 32u;                                              \
        uint4 nxt_a = uint4(0u), nxt_b = uint4(0u);                               \
        float nxt_d = 0.0f;                                                       \
        if (g_next < G) {                                                         \
          nxt_a = p0_base[ulong(g_next) * 128ul];                                 \
          nxt_b = p0_base[ulong(g_next) * 128ul + 1ul];                           \
          nxt_d = float(m_base[ulong(g_next) * 64ul]);                            \
        }                                                                         \
        _Pragma("unroll")                                                         \
        for (uint r = 0u; r < A; ++r) {                                           \
          const device uint4* xr = reinterpret_cast<const device uint4*>(         \
              x + ulong(row_base + r) * ulong(K) + ulong(g) * 32ul);              \
          acc[r] = fma(cur_d, q4_dec_tiled64_dot32_packed(cur_a, cur_b, xr), acc[r]); \
        }                                                                         \
        cur_a = nxt_a;                                                            \
        cur_b = nxt_b;                                                            \
        cur_d = nxt_d;                                                            \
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

// 4-cols/TG occupancy variant of `qwen4_hc_down_inject_tiled64` for narrower
// `N_down` (e.g. `N_down = 256` -> 64 + 4 = 68 TGs, saturating 40-core GPUs!).
// Each `hc_down` TG owns 4 contiguous columns (128B = 1 full cache line per 32-group,
// 8 groups/SG x 8 SGs = 64 groups in flight per TG).
// Grid: (N_down / 4 + N_inj, ceil(M / 4), 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_hc_down_inject_tiled64_c4(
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
  threadgroup float tg_parts[8][4][4];

  const uint row_base = group.y * 4u;
  const uint tiles_down = p.N_down >> 2u;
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
  const uint col_local = lane & 3u;
  const uint col = group.x * 4u + col_local;
  const uint plane_tile = col >> 6u;
  const uint plane_row = col & 63u;
  const ulong base_idx = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;
  const uint g_lane = sg * 8u + (lane >> 2u);
  const uint N = p.N_down;

#define QWEN4_HC_DOWN_INJ_T64_C4_RUN(ACTIVE)                                      \
  do {                                                                            \
    constexpr uint A = (ACTIVE);                                                  \
    float acc[A];                                                                 \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) acc[r] = 0.0f;                                  \
    if (g_lane < G) {                                                             \
      uint4 cur_a = p0_base[ulong(g_lane) * 128ul];                               \
      uint4 cur_b = p0_base[ulong(g_lane) * 128ul + 1ul];                         \
      float cur_d = float(m_base[ulong(g_lane) * 64ul]);                          \
      for (uint g = g_lane; g < G; g += 64u) {                                    \
        const uint g_next = g + 64u;                                              \
        uint4 nxt_a = uint4(0u), nxt_b = uint4(0u);                               \
        float nxt_d = 0.0f;                                                       \
        if (g_next < G) {                                                         \
          nxt_a = p0_base[ulong(g_next) * 128ul];                                 \
          nxt_b = p0_base[ulong(g_next) * 128ul + 1ul];                           \
          nxt_d = float(m_base[ulong(g_next) * 64ul]);                            \
        }                                                                         \
        _Pragma("unroll")                                                         \
        for (uint r = 0u; r < A; ++r) {                                           \
          const device uint4* xr = reinterpret_cast<const device uint4*>(         \
              x + ulong(row_base + r) * ulong(K) + ulong(g) * 32ul);              \
          acc[r] = fma(cur_d, q4_dec_tiled64_dot32_packed(cur_a, cur_b, xr), acc[r]); \
        }                                                                         \
        cur_a = nxt_a;                                                            \
        cur_b = nxt_b;                                                            \
        cur_d = nxt_d;                                                            \
      }                                                                           \
    }                                                                             \
    _Pragma("unroll")                                                             \
    for (uint r = 0u; r < A; ++r) {                                               \
      float v = acc[r];                                                           \
      v += simd_shuffle_xor(v, 4u);                                               \
      v += simd_shuffle_xor(v, 8u);                                               \
      v += simd_shuffle_xor(v, 16u);                                              \
      if (lane < 4u) {                                                            \
        tg_parts[sg][r][lane] = v;                                                \
      }                                                                           \
    }                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                              \
    if (sg == 0u && lane < 4u) {                                                  \
      _Pragma("unroll")                                                           \
      for (uint r = 0u; r < A; ++r) {                                             \
        float total = 0.0f;                                                       \
        _Pragma("unroll")                                                         \
        for (uint s = 0u; s < 8u; ++s) {                                          \
          total += tg_parts[s][r][lane];                                          \
        }                                                                         \
        out_down[ulong(row_base + r) * ulong(N) + ulong(group.x * 4u + lane)] =   \
            q4_dec_silu_div4_bf16(total, p.post_scale);                           \
      }                                                                           \
    }                                                                             \
  } while (0)

  switch (active) {
    case 4u: QWEN4_HC_DOWN_INJ_T64_C4_RUN(4u); break;
    case 3u: QWEN4_HC_DOWN_INJ_T64_C4_RUN(3u); break;
    case 2u: QWEN4_HC_DOWN_INJ_T64_C4_RUN(2u); break;
    default: QWEN4_HC_DOWN_INJ_T64_C4_RUN(1u); break;
  }
#undef QWEN4_HC_DOWN_INJ_T64_C4_RUN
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

// ============================================================================
// 7b. Single-Dispatch Decode (`M == 1`) Fused `inject_norm` + `hc_down_inject`
//     Keeps per-stream RMSNorm output `xn` (`K * 2` B <= 28 KiB) hot in
//     threadgroup SRAM across Phase 1 -> Phase 2. `group.x == 0` writes
//     `stream` (when `has_branch != 0`) and `normed` (needed by `hyper_up`)
//     once to DRAM with zero write races. 0-ULP bit-identical to
//     `qwen4_inject_norm_bf16` + `qwen4_hc_down_inject_{tiled64[_c4],rowmajor}`.
// ============================================================================

inline void q4_dec_inject_norm_to_tg(
    const device bfloat* residual,
    const device bfloat* branch,
    const device bfloat* prev_inj,
    const device float* norm_scale,
    device bfloat* stream_out,
    device bfloat* normed_out,
    threadgroup bfloat* xn,
    threadgroup float (*local_sums)[32],
    uint H,
    float eps,
    bool has_branch,
    bool write_outputs,
    uint sg,
    uint lane) {
  const uint stream_s = sg >> 1u;
  const uint local_sg = sg & 1u;
  const uint num_slices = H >> 7u; // H / 128 (H is a multiple of 128, <= 3584 -> <= 28)
  if (local_sg == 0u && lane >= num_slices) {
    local_sums[stream_s][lane] = 0.0f;
  }

  const ulong base4 = (ulong(stream_s) * ulong(H)) >> 2u;
  const uint stream_off4 = (stream_s * H) >> 2u;
  const device bfloat4* residual4 = reinterpret_cast<const device bfloat4*>(residual);
  const device bfloat4* branch4 = reinterpret_cast<const device bfloat4*>(branch);
  const device float4* scale4 = reinterpret_cast<const device float4*>(norm_scale);
  device bfloat4* stream4 = reinterpret_cast<device bfloat4*>(stream_out);
  device bfloat4* normed4 = reinterpret_cast<device bfloat4*>(normed_out);
  threadgroup bfloat4* xn4 = reinterpret_cast<threadgroup bfloat4*>(xn);

  const bfloat4 inj4 = bfloat4(has_branch ? prev_inj[stream_s] : bfloat(0.0f));

  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint g = local_sg; g < num_slices; g += 2u) {
      const uint lid = g * 32u + lane;
      bfloat4 r = residual4[base4 + lid];
      if (has_branch) {
        const bfloat4 sp = branch4[lid] * inj4;
        r = r + sp;
        if (write_outputs) {
          stream4[base4 + lid] = r;
        }
      }
      xn4[stream_off4 + lid] = r;
      const float4 xf = float4(r);
      const float4 sq = xf * xf;
      float acc = 0.0f;
      acc = sq.x + acc;
      acc = sq.y + acc;
      acc = sq.z + acc;
      acc = sq.w + acc;
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[stream_s][g] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float denom;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float total = simd_sum(local_sums[stream_s][lane]);
    const float mean = total * (1.0f / float(H));
    denom = metal::precise::sqrt(mean + eps);
  }

  for (uint g = local_sg; g < num_slices; g += 2u) {
    const uint lid = g * 32u + lane;
    const float4 sc = scale4[base4 + lid];
    bfloat4 n4;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float4 n = float4(xn4[stream_off4 + lid]) / denom;
      n4 = bfloat4(n * sc);
    }
    xn4[stream_off4 + lid] = n4;
    if (write_outputs) {
      normed4[base4 + lid] = n4;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

inline float q4_dec_tiled64_dot32_packed_tg(
    uint4 cur_a,
    uint4 cur_b,
    const threadgroup uint4* xr) {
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

inline void q4_dec_hc_inject_bf16_col1_tg(
    const threadgroup bfloat* xn,
    const device bfloat* w_inject,
    device bfloat* out_inject,
    threadgroup float* sg_buf,
    uint inj_col,
    uint K,
    float post_scale,
    uint sg,
    uint lane) {
  const uint tid = sg * 32u + lane;
  const uint K8 = K >> 3u;
  const device uint4* w_u4 =
      reinterpret_cast<const device uint4*>(w_inject + ulong(inj_col) * ulong(K));
  const threadgroup uint4* x_u4 = reinterpret_cast<const threadgroup uint4*>(xn);

  float acc = 0.0f;
  for (uint k8 = tid; k8 < K8; k8 += 256u) {
    const uint4 wv = w_u4[k8];
    const float4 w0 = float4(as_type<bfloat4>(wv.xy));
    const float4 w1 = float4(as_type<bfloat4>(wv.zw));
    acc = q4_bf16_fma8(acc, w0, w1, x_u4[k8]);
  }
  const float s = simd_sum(acc);
  if (lane == 0u) {
    sg_buf[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float total = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      total += sg_buf[i];
    }
    out_inject[inj_col] = q4_dec_inject_scale_bf16(total, post_scale);
  }
}

inline float q4_dec_kquant_load_q8_8_tg(
    const threadgroup bfloat* x,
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

// Single-dispatch decode/verify (`M = 1..=32`) fused `inject_norm` + Tiled64 Q8_0 `hc_down`
// (8 cols/TG) + optional BF16 `hc_inject`. Grid: (N_down / 8 + N_inj, M, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_inject_norm_hc_down_inject_tiled64(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device float* norm_scale [[buffer(3)]],
    const device uchar* plane0 [[buffer(4)]],
    const device half* meta [[buffer(5)]],
    const device bfloat* w_inject [[buffer(6)]],
    device bfloat* stream_out [[buffer(7)]],
    device bfloat* normed_out [[buffer(8)]],
    device bfloat* out_down [[buffer(9)]],
    device bfloat* out_inject [[buffer(10)]],
    constant Qwen4InjectNormHcDownInjectParams& p [[buffer(11)]],
    threadgroup bfloat* xn [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[4][32];
  threadgroup float tg_parts[8][8];

  const uint tgid = tg_pos.x;
  const uint row = tg_pos.y;
  const uint M = (p.M != 0u) ? p.M : 1u;
  const uint tiles_down = p.N_down >> 3u;
  if (row >= M || tgid >= tiles_down + p.N_inj) {
    return;
  }

  const bool has_branch = (p.has_branch != 0u);
  const device bfloat* residual_r = residual + ulong(row) * ulong(p.K);
  const device bfloat* branch_r = has_branch ? (branch + ulong(row) * ulong(p.hidden)) : branch;
  const device bfloat* prev_inj_r = has_branch ? (prev_inj + ulong(row) * ulong(p.hc)) : prev_inj;
  device bfloat* stream_out_r = has_branch ? (stream_out + ulong(row) * ulong(p.K)) : stream_out;
  device bfloat* normed_out_r = normed_out + ulong(row) * ulong(p.K);
  device bfloat* out_down_r = out_down + ulong(row) * ulong(p.N_down);
  device bfloat* out_inject_r = (p.N_inj > 0u) ? (out_inject + ulong(row) * ulong(p.N_inj)) : out_inject;

  q4_dec_inject_norm_to_tg(
      residual_r, branch_r, prev_inj_r, norm_scale, stream_out_r, normed_out_r,
      xn, local_sums, p.hidden, p.eps, has_branch, tgid == 0u, sg, lane);

  if (tgid >= tiles_down) {
    q4_dec_hc_inject_bf16_col1_tg(
        xn, w_inject, out_inject_r, &tg_parts[0][0], tgid - tiles_down, p.K, p.post_scale, sg, lane);
    return;
  }

  const uint G = p.K >> 5u;
  const uint col_local = lane & 7u;
  const uint col = tgid * 8u + col_local;
  const uint plane_tile = col >> 6u;
  const uint plane_row = col & 63u;
  const ulong base_idx = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;
  const uint g_lane = sg * 4u + (lane >> 3u);

  float acc = 0.0f;
  if (g_lane < G) {
    uint4 cur_a = p0_base[ulong(g_lane) * 128ul];
    uint4 cur_b = p0_base[ulong(g_lane) * 128ul + 1ul];
    float cur_d = float(m_base[ulong(g_lane) * 64ul]);
    for (uint g = g_lane; g < G; g += 32u) {
      const uint g_next = g + 32u;
      uint4 nxt_a = uint4(0u), nxt_b = uint4(0u);
      float nxt_d = 0.0f;
      if (g_next < G) {
        nxt_a = p0_base[ulong(g_next) * 128ul];
        nxt_b = p0_base[ulong(g_next) * 128ul + 1ul];
        nxt_d = float(m_base[ulong(g_next) * 64ul]);
      }
      const threadgroup uint4* xr =
          reinterpret_cast<const threadgroup uint4*>(xn + g * 32u);
      acc = fma(cur_d, q4_dec_tiled64_dot32_packed_tg(cur_a, cur_b, xr), acc);
      cur_a = nxt_a;
      cur_b = nxt_b;
      cur_d = nxt_d;
    }
  }
  float v = acc;
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  if (lane < 8u) {
    tg_parts[sg][lane] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 8u) {
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      total += tg_parts[s][lane];
    }
    out_down_r[tgid * 8u + lane] = q4_dec_silu_div4_bf16(total, p.post_scale);
  }
}

// 4-cols/TG occupancy variant for narrower `N_down` (e.g. `N_down = 256` -> 68 TGs).
// Grid: (N_down / 4 + N_inj, M, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_inject_norm_hc_down_inject_tiled64_c4(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device float* norm_scale [[buffer(3)]],
    const device uchar* plane0 [[buffer(4)]],
    const device half* meta [[buffer(5)]],
    const device bfloat* w_inject [[buffer(6)]],
    device bfloat* stream_out [[buffer(7)]],
    device bfloat* normed_out [[buffer(8)]],
    device bfloat* out_down [[buffer(9)]],
    device bfloat* out_inject [[buffer(10)]],
    constant Qwen4InjectNormHcDownInjectParams& p [[buffer(11)]],
    threadgroup bfloat* xn [[threadgroup(0)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float local_sums[4][32];
  threadgroup float tg_parts[8][4];

  const uint tgid = tg_pos.x;
  const uint row = tg_pos.y;
  const uint M = (p.M != 0u) ? p.M : 1u;
  const uint tiles_down = p.N_down >> 2u;
  if (row >= M || tgid >= tiles_down + p.N_inj) {
    return;
  }

  const bool has_branch = (p.has_branch != 0u);
  const device bfloat* residual_r = residual + ulong(row) * ulong(p.K);
  const device bfloat* branch_r = has_branch ? (branch + ulong(row) * ulong(p.hidden)) : branch;
  const device bfloat* prev_inj_r = has_branch ? (prev_inj + ulong(row) * ulong(p.hc)) : prev_inj;
  device bfloat* stream_out_r = has_branch ? (stream_out + ulong(row) * ulong(p.K)) : stream_out;
  device bfloat* normed_out_r = normed_out + ulong(row) * ulong(p.K);
  device bfloat* out_down_r = out_down + ulong(row) * ulong(p.N_down);
  device bfloat* out_inject_r = (p.N_inj > 0u) ? (out_inject + ulong(row) * ulong(p.N_inj)) : out_inject;

  q4_dec_inject_norm_to_tg(
      residual_r, branch_r, prev_inj_r, norm_scale, stream_out_r, normed_out_r,
      xn, local_sums, p.hidden, p.eps, has_branch, tgid == 0u, sg, lane);

  if (tgid >= tiles_down) {
    q4_dec_hc_inject_bf16_col1_tg(
        xn, w_inject, out_inject_r, &tg_parts[0][0], tgid - tiles_down, p.K, p.post_scale, sg, lane);
    return;
  }

  const uint G = p.K >> 5u;
  const uint col_local = lane & 3u;
  const uint col = tgid * 4u + col_local;
  const uint plane_tile = col >> 6u;
  const uint plane_row = col & 63u;
  const ulong base_idx = ulong(plane_tile) * ulong(G) * 64ul + ulong(plane_row);
  const device uint4* p0_base =
      reinterpret_cast<const device uint4*>(plane0) + base_idx * 2ul;
  const device half* m_base = meta + base_idx;
  const uint g_lane = sg * 8u + (lane >> 2u);

  float acc = 0.0f;
  if (g_lane < G) {
    uint4 cur_a = p0_base[ulong(g_lane) * 128ul];
    uint4 cur_b = p0_base[ulong(g_lane) * 128ul + 1ul];
    float cur_d = float(m_base[ulong(g_lane) * 64ul]);
    for (uint g = g_lane; g < G; g += 64u) {
      const uint g_next = g + 64u;
      uint4 nxt_a = uint4(0u), nxt_b = uint4(0u);
      float nxt_d = 0.0f;
      if (g_next < G) {
        nxt_a = p0_base[ulong(g_next) * 128ul];
        nxt_b = p0_base[ulong(g_next) * 128ul + 1ul];
        nxt_d = float(m_base[ulong(g_next) * 64ul]);
      }
      const threadgroup uint4* xr =
          reinterpret_cast<const threadgroup uint4*>(xn + g * 32u);
      acc = fma(cur_d, q4_dec_tiled64_dot32_packed_tg(cur_a, cur_b, xr), acc);
      cur_a = nxt_a;
      cur_b = nxt_b;
      cur_d = nxt_d;
    }
  }
  float v = acc;
  v += simd_shuffle_xor(v, 4u);
  v += simd_shuffle_xor(v, 8u);
  v += simd_shuffle_xor(v, 16u);
  if (lane < 4u) {
    tg_parts[sg][lane] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 4u) {
    float total = 0.0f;
#pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      total += tg_parts[s][lane];
    }
    out_down_r[tgid * 4u + lane] = q4_dec_silu_div4_bf16(total, p.post_scale);
  }
}

// Single-dispatch decode/verify (`M = 1..=32`) fused `inject_norm` + Row-Major Q8_0
// (affine or q8_symmetric_128) `hc_down` + optional BF16 `hc_inject`.
// Grid: (N_down + N_inj, M, 1), TG: (256, 1, 1), dynamic TG mem:
//   threadgroup(0): `K * sizeof(bfloat)`
//   threadgroup(1): `40 * 32 * sizeof(float)` (5120 B)
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_inject_norm_hc_down_inject_rowmajor(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device float* norm_scale [[buffer(3)]],
    const device uint32_t* w_down [[buffer(4)]],
    const device half* scales_down [[buffer(5)]],
    const device half* biases_down [[buffer(6)]],
    const device bfloat* w_inject [[buffer(7)]],
    device bfloat* stream_out [[buffer(8)]],
    device bfloat* normed_out [[buffer(9)]],
    device bfloat* out_down [[buffer(10)]],
    device bfloat* out_inject [[buffer(11)]],
    constant Qwen4InjectNormHcDownInjectParams& p [[buffer(12)]],
    threadgroup bfloat* xn [[threadgroup(0)]],
    threadgroup float* terms [[threadgroup(1)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr uint kVP = 8u;
  constexpr uint kBlock = kVP * 32u;  // 256
  constexpr uint kChunk = 40u;        // 40 * 256 = 10240 (1 pass)
  constexpr uint kPer = kChunk / 8u;  // 5 blocks per SG

  threadgroup float local_sums[4][32];

  const uint tgid = tg_pos.x;
  const uint row = tg_pos.y;
  const uint M = (p.M != 0u) ? p.M : 1u;
  if (row >= M || tgid >= p.N_down + p.N_inj) {
    return;
  }

  const bool has_branch = (p.has_branch != 0u);
  const device bfloat* residual_r = residual + ulong(row) * ulong(p.K);
  const device bfloat* branch_r = has_branch ? (branch + ulong(row) * ulong(p.hidden)) : branch;
  const device bfloat* prev_inj_r = has_branch ? (prev_inj + ulong(row) * ulong(p.hc)) : prev_inj;
  device bfloat* stream_out_r = has_branch ? (stream_out + ulong(row) * ulong(p.K)) : stream_out;
  device bfloat* normed_out_r = normed_out + ulong(row) * ulong(p.K);
  device bfloat* out_down_r = out_down + ulong(row) * ulong(p.N_down);
  device bfloat* out_inject_r = (p.N_inj > 0u) ? (out_inject + ulong(row) * ulong(p.N_inj)) : out_inject;

  q4_dec_inject_norm_to_tg(
      residual_r, branch_r, prev_inj_r, norm_scale, stream_out_r, normed_out_r,
      xn, local_sums, p.hidden, p.eps, has_branch, tgid == 0u, sg, lane);

  if (tgid >= p.N_down) {
    q4_dec_hc_inject_bf16_col1_tg(
        xn, w_inject, out_inject_r, terms, tgid - p.N_down, p.K, p.post_scale, sg, lane);
    return;
  }

  const uint col_out = tgid;
  const uint K = p.K;
  const uint nb = K >> 8u;
  const uint n_groups = K >> 5u;
  const bool has_biases = (p.has_biases != 0u);
  const device uint8_t* w_row =
      reinterpret_cast<const device uint8_t*>(w_down) + ulong(col_out) * ulong(K);
  const device half* s_row = scales_down + ulong(col_out) * ulong(n_groups);
  const device half* b_row =
      has_biases ? (biases_down + ulong(col_out) * ulong(n_groups)) : nullptr;

  float acc = 0.0f;
  for (uint blk_base = 0u; blk_base < nb; blk_base += kChunk) {
    const uint chunk_blocks = min(kChunk, nb - blk_base);
    for (uint j = 0u; j < kPer; ++j) {
      const uint b = sg * kPer + j;
      if (b < chunk_blocks) {
        const uint col = (blk_base + b) * kBlock + lane * kVP;
        float values[8];
        const float sum = q4_dec_kquant_load_q8_8_tg(xn + col, values);
        const uint grp = col >> 5u;
        const float sc = float(s_row[grp]);
        const device uint8_t* codes = w_row + col;
        if (has_biases) {
          const float bi = float(b_row[grp]);
          terms[b * 32u + lane] = q4_dec_kquant_qdot_q8_8(codes, values, sc, bi, sum);
        } else {
          terms[b * 32u + lane] = q4_dec_kquant_qdot_q8_8_sym(codes, values, sc);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      for (uint b = 0u; b < chunk_blocks; ++b) {
        acc += terms[b * 32u + lane];
      }
    }
    if (blk_base + kChunk < nb) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  if (sg == 0u) {
    const float value = simd_sum(acc);
    if (lane == 0u) {
      out_down_r[col_out] = q4_dec_silu_div4_bf16(value, p.post_scale);
    }
  }
}

// ============================================================================
// 8. Bit-Exact Fused HC Prefill Prologue (`qwen4_hc_prefill_prologue_bf16`)
//    Fuses `inject_norm` + `tiled64_int8_quantize` + BF16 `hc_inject + scale`
//    into ONE register-resident pass (zero re-read of `stream` or `normed`).
//    - Grid: (1, 1, M_pad), TG: (32 * num_sgs, 1, 1) with num_sgs in {4, 8, 16}.
//    - Universal Metal 3.2 & 4.0 (zero NAX/MPP instructions).
//    - 0-ULP bit-identical to `qwen4_inject_norm_bf16` + `qwen4_tiled64_int8_quantize`
//      on `stream`, `normed`, `xq`, and `x_sa`.
// ============================================================================

inline void q4_dec_quantize_halfwarp_bf4(
    bfloat4 n4,
    thread char4& q4_out,
    thread uint& sa_bits_out) {
  const ushort4 bits = as_type<ushort4>(n4);
  const bool nf0 = (bits.x & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf1 = (bits.y & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf2 = (bits.z & ushort(0x7f80u)) == ushort(0x7f80u);
  const bool nf3 = (bits.w & ushort(0x7f80u)) == ushort(0x7f80u);
  const float4 fn = float4(n4);
  float ax = max(max(nf0 ? 0.0f : fabs(fn.x), nf1 ? 0.0f : fabs(fn.y)),
                 max(nf2 ? 0.0f : fabs(fn.z), nf3 ? 0.0f : fabs(fn.w)));
  // 16-lane half-warp reduction (lanes 0..15 and 16..31 each own one g64 group).
  ax = max(ax, simd_shuffle_xor(ax, 1u));
  ax = max(ax, simd_shuffle_xor(ax, 2u));
  ax = max(ax, simd_shuffle_xor(ax, 4u));
  ax = max(ax, simd_shuffle_xor(ax, 8u));
  const float amax = ax;

  uint nf_any = (nf0 || nf1 || nf2 || nf3) ? 1u : 0u;
  nf_any |= simd_shuffle_xor(nf_any, 1u);
  nf_any |= simd_shuffle_xor(nf_any, 2u);
  nf_any |= simd_shuffle_xor(nf_any, 4u);
  nf_any |= simd_shuffle_xor(nf_any, 8u);
  const bool any_nf = (nf_any != 0u);

  const bool coded = (!any_nf) && (amax > 0x1p-100f);
  const float q_inv = coded ? metal::precise::divide(127.0f, amax) : 0.0f;
  q4_out = coded
      ? char4(int(clamp(rint(fn.x * q_inv), -127.0f, 127.0f)),
              int(clamp(rint(fn.y * q_inv), -127.0f, 127.0f)),
              int(clamp(rint(fn.z * q_inv), -127.0f, 127.0f)),
              int(clamp(rint(fn.w * q_inv), -127.0f, 127.0f)))
      : char4(0);
  const float q_scale = coded ? metal::precise::divide(amax, 127.0f) : 0.0f;
  sa_bits_out = any_nf ? 0x7fc00000u : as_type<uint>(q_scale);
}

template <uint kSlicesPerSg>
inline void q4_hc_prologue_unrolled_s16(
    const device bfloat* residual,
    const device bfloat* branch,
    const device bfloat* prev_inj,
    const device float* scale,
    const device bfloat* w_inject,
    device bfloat* stream,
    device bfloat* normed,
    device int8_t* xq,
    device float* x_sa,
    device bfloat* inject_out,
    threadgroup float (*local_sums)[32],
    threadgroup float (*tg_inj)[4],
    constant Qwen4HcPrefillPrologueParams& p,
    uint row,
    uint sgi,
    uint lane) {
  const uint H = p.hidden;
  const uint W = 4u * H;
  const ulong W4 = ulong(W) >> 2u;
  const uint stream_s = sgi >> 2u;
  const uint local_sg = sgi & 3u;
  const uint num_slices = kSlicesPerSg * 4u;
  if (local_sg == 0u && lane >= num_slices) {
    local_sums[stream_s][lane] = 0.0f;
  }

  const ulong base4 = (ulong(row) * ulong(W) + ulong(stream_s) * ulong(H)) >> 2u;
  const ulong branch_base4 = (ulong(row) * ulong(H)) >> 2u;
  const ulong scale_base4 = (ulong(stream_s) * ulong(H)) >> 2u;
  const device bfloat4* residual4 = reinterpret_cast<const device bfloat4*>(residual);
  const device bfloat4* branch4 = reinterpret_cast<const device bfloat4*>(branch);
  const device float4* scale4 = reinterpret_cast<const device float4*>(scale);
  const device bfloat4* w_inj4 = reinterpret_cast<const device bfloat4*>(w_inject);
  device bfloat4* stream4 = reinterpret_cast<device bfloat4*>(stream);
  device bfloat4* normed4 = reinterpret_cast<device bfloat4*>(normed);
  device char4* xq4 = reinterpret_cast<device char4*>(xq);
  device uint* sa_out = reinterpret_cast<device uint*>(x_sa);
  const uint g64_stream_base = stream_s * (H >> 6u);

  const bool has_branch = (p.has_branch != 0u);
  const bool has_inject = (p.has_inject != 0u);
  const bool has_quant = (p.has_quant != 0u);
  const bfloat4 inj4 =
      bfloat4(has_branch ? prev_inj[ulong(row) * 4ul + ulong(stream_s)] : bfloat(0.0f));

  bfloat4 kept[kSlicesPerSg];
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    #pragma unroll
    for (uint si = 0u; si < kSlicesPerSg; ++si) {
      const uint g = local_sg + si * 4u;
      const uint lid = g * 32u + lane;
      bfloat4 r = residual4[base4 + lid];
      if (has_branch) {
        const bfloat4 sp = branch4[branch_base4 + lid] * inj4;
        r = r + sp;
        stream4[base4 + lid] = r;
      }
      kept[si] = r;
      const float4 xf = float4(r);
      const float4 sq = xf * xf;
      float acc = 0.0f;
      acc = sq.x + acc;
      acc = sq.y + acc;
      acc = sq.z + acc;
      acc = sq.w + acc;
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[stream_s][g] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float denom;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float total = simd_sum(local_sums[stream_s][lane]);
    const float mean = total * (1.0f / float(H));
    denom = metal::precise::sqrt(mean + p.eps);
  }

  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
  #pragma unroll
  for (uint si = 0u; si < kSlicesPerSg; ++si) {
    const uint g = local_sg + si * 4u;
    const uint lid = g * 32u + lane;
    const float4 sc = scale4[scale_base4 + lid];
    bfloat4 n4;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float4 n = float4(kept[si]) / denom;
      n4 = bfloat4(n * sc);
    }
    normed4[base4 + lid] = n4;
    if (has_quant) {
      char4 q4;
      uint sa_bits;
      q4_dec_quantize_halfwarp_bf4(n4, q4, sa_bits);
      xq4[base4 + lid] = q4;
      if ((lane & 15u) == 0u) {
        const uint g64 = g64_stream_base + g * 2u + (lane >> 4u);
        sa_out[ulong(g64) * ulong(p.M_pad) + ulong(row)] = sa_bits;
      }
    }
    if (has_inject) {
      const float4 fn = float4(n4);
      const ulong w_col = scale_base4 + ulong(lid);
      inj0 += dot(fn, float4(w_inj4[0ul * W4 + w_col]));
      inj1 += dot(fn, float4(w_inj4[1ul * W4 + w_col]));
      inj2 += dot(fn, float4(w_inj4[2ul * W4 + w_col]));
      inj3 += dot(fn, float4(w_inj4[3ul * W4 + w_col]));
    }
  }

  if (has_inject) {
    const float s0 = simd_sum(inj0);
    const float s1 = simd_sum(inj1);
    const float s2 = simd_sum(inj2);
    const float s3 = simd_sum(inj3);
    if (lane == 0u) {
      tg_inj[sgi][0] = s0;
      tg_inj[sgi][1] = s1;
      tg_inj[sgi][2] = s2;
      tg_inj[sgi][3] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && lane < 4u) {
      float total = 0.0f;
      #pragma unroll
      for (uint s = 0u; s < 16u; ++s) {
        total += tg_inj[s][lane];
      }
      inject_out[ulong(row) * 4ul + ulong(lane)] =
          q4_dec_inject_scale_bf16(total, p.inv_hc);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void
qwen4_hc_prefill_prologue_bf16(
    const device bfloat* residual [[buffer(0)]],
    const device bfloat* branch [[buffer(1)]],
    const device bfloat* prev_inj [[buffer(2)]],
    const device float* scale [[buffer(3)]],
    const device bfloat* w_inject [[buffer(4)]],
    device bfloat* stream [[buffer(5)]],
    device bfloat* normed [[buffer(6)]],
    device int8_t* xq [[buffer(7)]],
    device float* x_sa [[buffer(8)]],
    device bfloat* inject_out [[buffer(9)]],
    constant Qwen4HcPrefillPrologueParams& p [[buffer(10)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sgi [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg_pos.z;
  if (row >= p.M_pad) {
    return;
  }
  const uint H = p.hidden;
  const uint W = 4u * H;
  const uint num_sgs = p.num_sgs;
  const uint tg_threads = num_sgs * 32u;
  const uint tid = sgi * 32u + lane;
  device char4* xq4 = reinterpret_cast<device char4*>(xq);
  device uint* sa_out = reinterpret_cast<device uint*>(x_sa);

  // Zero-pad tail rows [p.rows .. p.M_pad) for INT8 NAX GEMM 32-row alignment.
  if (row >= p.rows) {
    if (p.has_quant != 0u) {
      const ulong row_base4 = (ulong(row) * ulong(W)) >> 2u;
      const uint total_v4 = W >> 2u;
      for (uint i = tid; i < total_v4; i += tg_threads) {
        xq4[row_base4 + i] = char4(0);
      }
      const uint total_g64 = W >> 6u;
      for (uint g64 = tid; g64 < total_g64; g64 += tg_threads) {
        sa_out[ulong(g64) * ulong(p.M_pad) + ulong(row)] = 0u;
      }
    }
    return;
  }

  threadgroup float local_sums[4][32];
  threadgroup float tg_inj[16][4];
  const uint num_slices = H >> 7u;

  // Fully unrolled zero-spill fast paths for H=2048 (16 slices) and H=2560 (20 slices).
  if (num_sgs == 16u && num_slices == 16u) {
    q4_hc_prologue_unrolled_s16<4u>(
        residual, branch, prev_inj, scale, w_inject, stream, normed, xq, x_sa,
        inject_out, local_sums, tg_inj, p, row, sgi, lane);
    return;
  }
  if (num_sgs == 16u && num_slices == 20u) {
    q4_hc_prologue_unrolled_s16<5u>(
        residual, branch, prev_inj, scale, w_inject, stream, normed, xq, x_sa,
        inject_out, local_sums, tg_inj, p, row, sgi, lane);
    return;
  }

  const uint sgs_per_stream = num_sgs >> 2u;
  const uint stream_s = sgi / sgs_per_stream;
  const uint local_sg = sgi - stream_s * sgs_per_stream;
  if (local_sg == 0u && lane >= num_slices) {
    local_sums[stream_s][lane] = 0.0f;
  }

  const ulong base4 = (ulong(row) * ulong(W) + ulong(stream_s) * ulong(H)) >> 2u;
  const ulong branch_base4 = (ulong(row) * ulong(H)) >> 2u;
  const ulong scale_base4 = (ulong(stream_s) * ulong(H)) >> 2u;
  const ulong W4 = ulong(W) >> 2u;
  const device bfloat4* residual4 = reinterpret_cast<const device bfloat4*>(residual);
  const device bfloat4* branch4 = reinterpret_cast<const device bfloat4*>(branch);
  const device float4* scale4 = reinterpret_cast<const device float4*>(scale);
  const device bfloat4* w_inj4 = reinterpret_cast<const device bfloat4*>(w_inject);
  device bfloat4* stream4 = reinterpret_cast<device bfloat4*>(stream);
  device bfloat4* normed4 = reinterpret_cast<device bfloat4*>(normed);
  const uint g64_stream_base = stream_s * (H >> 6u);

  const bool has_branch = (p.has_branch != 0u);
  const bool has_inject = (p.has_inject != 0u);
  const bool has_quant = (p.has_quant != 0u);
  const bfloat4 inj4 =
      bfloat4(has_branch ? prev_inj[ulong(row) * 4ul + ulong(stream_s)] : bfloat(0.0f));

  bfloat4 kept[8];
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    uint si = 0u;
    for (uint g = local_sg; g < num_slices; g += sgs_per_stream, ++si) {
      const uint lid = g * 32u + lane;
      bfloat4 r = residual4[base4 + lid];
      if (has_branch) {
        const bfloat4 sp = branch4[branch_base4 + lid] * inj4;
        r = r + sp;
        stream4[base4 + lid] = r;
      }
      if (si < 8u) {
        kept[si] = r;
      }
      const float4 xf = float4(r);
      const float4 sq = xf * xf;
      float acc = 0.0f;
      acc = sq.x + acc;
      acc = sq.y + acc;
      acc = sq.z + acc;
      acc = sq.w + acc;
      acc = simd_sum(acc);
      if (lane == 0u) {
        local_sums[stream_s][g] = acc;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float denom;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    const float total = simd_sum(local_sums[stream_s][lane]);
    const float mean = total * (1.0f / float(H));
    denom = metal::precise::sqrt(mean + p.eps);
  }

  float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
  uint si = 0u;
  for (uint g = local_sg; g < num_slices; g += sgs_per_stream, ++si) {
    const uint lid = g * 32u + lane;
    const bfloat4 rv = (si < 8u)
        ? kept[si]
        : (has_branch ? stream4[base4 + lid] : residual4[base4 + lid]);
    const float4 sc = scale4[scale_base4 + lid];
    bfloat4 n4;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      const float4 n = float4(rv) / denom;
      n4 = bfloat4(n * sc);
    }
    normed4[base4 + lid] = n4;
    if (has_quant) {
      char4 q4;
      uint sa_bits;
      q4_dec_quantize_halfwarp_bf4(n4, q4, sa_bits);
      xq4[base4 + lid] = q4;
      if ((lane & 15u) == 0u) {
        const uint g64 = g64_stream_base + g * 2u + (lane >> 4u);
        sa_out[ulong(g64) * ulong(p.M_pad) + ulong(row)] = sa_bits;
      }
    }
    if (has_inject) {
      const float4 fn = float4(n4);
      const ulong w_col = scale_base4 + ulong(lid);
      inj0 += dot(fn, float4(w_inj4[0ul * W4 + w_col]));
      inj1 += dot(fn, float4(w_inj4[1ul * W4 + w_col]));
      inj2 += dot(fn, float4(w_inj4[2ul * W4 + w_col]));
      inj3 += dot(fn, float4(w_inj4[3ul * W4 + w_col]));
    }
  }

  if (has_inject) {
    const float s0 = simd_sum(inj0);
    const float s1 = simd_sum(inj1);
    const float s2 = simd_sum(inj2);
    const float s3 = simd_sum(inj3);
    if (lane == 0u) {
      tg_inj[sgi][0] = s0;
      tg_inj[sgi][1] = s1;
      tg_inj[sgi][2] = s2;
      tg_inj[sgi][3] = s3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u && lane < 4u) {
      float total = 0.0f;
      for (uint s = 0u; s < num_sgs; ++s) {
        total += tg_inj[s][lane];
      }
      inject_out[ulong(row) * 4ul + ulong(lane)] =
          q4_dec_inject_scale_bf16(total, p.inv_hc);
    }
  }
}
