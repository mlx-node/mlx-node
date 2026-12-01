// AOT Fused Symmetric Q8_0 (`SYM_F16`) `lm_head` + 2-Stage GPU Argmax
// for Qwen3.8-Flash-Next (qwen4_exp, M = 1..=16, V = 248320, K = 2560).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Uses the exact `SYM_F16` Q8_0 wire math from `common/sym_q8_bf16_linear.h`
// (`as_type<char4>(w_u32 ^ 0x80808080u)` + F16 per-32-group scales, zero bias,
// exact 8-lane k-order reduction -> 0-ULP batch-size invariance across M=1..16),
// skipping materialization of the `[M, 248320]` logits tensor!
//
// Kernels:
//   1. `qwen4_lm_head_q8_argmax_stage1_simd` (M <= 4 on NAX, ALL M=1..=16 non-NAX)
//   2. `qwen4_lm_head_q8_argmax_stage1_nax`  (M = 5..=16 on Apple10+ NAX)
//   3. `qwen4_lm_head_argmax_stage2`         (dynamic tg_threads <= 1024)

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;
using namespace mpp::tensor_ops;

struct Qwen4LmHeadParams {
  uint32_t rows;            // M (1..=16)
  uint32_t out_dim;         // V (e.g. 248320)
  uint32_t in_dim;          // K (e.g. 2560, multiple of 32)
  uint32_t num_splits;      // Stage 1 TG count
  uint32_t flags;           // bit 0 = round_bf16 (cast logit to bfloat before argmax)
  uint32_t stage2_threads;  // dynamic power-of-2 threads for stage2 (<= 1024)
  uint32_t _pad0;
  uint32_t _pad1;
};

inline float q4_lm_reduce8(float v) {
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline float q4_lm_dot32_x(
    float4 w0, float4 w1, float4 w2, float4 w3,
    float4 w4, float4 w5, float4 w6, float4 w7,
    const device uint4* xp) {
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

inline void q4_lm_argmax_sg_reduce4(thread float& bv, thread int32_t& bi) {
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

inline void q4_lm_stage_sym_q8_32_bf16(uint4 p0, uint4 p1, threadgroup bfloat* dst) {
  threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(dst);
  dst4[0] = bfloat4(as_type<char4>(p0.x ^ 0x80808080u));
  dst4[1] = bfloat4(as_type<char4>(p0.y ^ 0x80808080u));
  dst4[2] = bfloat4(as_type<char4>(p0.z ^ 0x80808080u));
  dst4[3] = bfloat4(as_type<char4>(p0.w ^ 0x80808080u));
  dst4[4] = bfloat4(as_type<char4>(p1.x ^ 0x80808080u));
  dst4[5] = bfloat4(as_type<char4>(p1.y ^ 0x80808080u));
  dst4[6] = bfloat4(as_type<char4>(p1.z ^ 0x80808080u));
  dst4[7] = bfloat4(as_type<char4>(p1.w ^ 0x80808080u));
}

inline void q4_lm_stage_zero_32_bf16(threadgroup bfloat* dst) {
  threadgroup bfloat4* dst4 = reinterpret_cast<threadgroup bfloat4*>(dst);
  const bfloat4 z = bfloat4(bfloat(0.0f));
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    dst4[i] = z;
  }
}

// ============================================================================
// 1. Stage 1 SIMD (`qwen4_lm_head_q8_argmax_stage1_simd`)
//    Zero NAX instructions — works on M1-M5+ for ALL M = 1..=16!
//    Grid: (num_splits = ceil(V / 32), 1, 1), TG: (128, 1, 1) -> 4 SGs, NR = 32.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q8_argmax_stage1_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device int32_t* partial_idxs [[buffer(4)]],
    constant Qwen4LmHeadParams& params [[buffer(5)]],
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
  const ulong x_row_u4 = ulong(n_groups) * 4ul;
  const bool round_bf16 = (params.flags & 1u) != 0u;

  const uint start = split * 32u;
  const uint end = min(start + 32u, V);
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3

  threadgroup float tg_v[16][4];
  threadgroup int32_t tg_i[16][4];

  if (M == 1u) {
    float best_v = -INFINITY;
    int32_t best_i = -1;
    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        const device uint4* w_row = w_u4 + ulong(v) * row_u4_stride;
        const device half* s_row = scales + ulong(v) * ulong(n_groups);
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
          acc = fma(
              sca,
              q4_lm_dot32_x(
                  float4(as_type<char4>(p0a.x ^ 0x80808080u)),
                  float4(as_type<char4>(p0a.y ^ 0x80808080u)),
                  float4(as_type<char4>(p0a.z ^ 0x80808080u)),
                  float4(as_type<char4>(p0a.w ^ 0x80808080u)),
                  float4(as_type<char4>(p1a.x ^ 0x80808080u)),
                  float4(as_type<char4>(p1a.y ^ 0x80808080u)),
                  float4(as_type<char4>(p1a.z ^ 0x80808080u)),
                  float4(as_type<char4>(p1a.w ^ 0x80808080u)),
                  x_u4 + ulong(g) * 4ul),
              acc);
          acc = fma(
              scb,
              q4_lm_dot32_x(
                  float4(as_type<char4>(p0b.x ^ 0x80808080u)),
                  float4(as_type<char4>(p0b.y ^ 0x80808080u)),
                  float4(as_type<char4>(p0b.z ^ 0x80808080u)),
                  float4(as_type<char4>(p0b.w ^ 0x80808080u)),
                  float4(as_type<char4>(p1b.x ^ 0x80808080u)),
                  float4(as_type<char4>(p1b.y ^ 0x80808080u)),
                  float4(as_type<char4>(p1b.z ^ 0x80808080u)),
                  float4(as_type<char4>(p1b.w ^ 0x80808080u)),
                  x_u4 + ulong(g1) * 4ul),
              acc);
        }
        if (g < n_groups) {
          const uint4 p0 = w_row[g * 2u + 0u];
          const uint4 p1 = w_row[g * 2u + 1u];
          const float sc = float(s_row[g]);
          acc = fma(
              sc,
              q4_lm_dot32_x(
                  float4(as_type<char4>(p0.x ^ 0x80808080u)),
                  float4(as_type<char4>(p0.y ^ 0x80808080u)),
                  float4(as_type<char4>(p0.z ^ 0x80808080u)),
                  float4(as_type<char4>(p0.w ^ 0x80808080u)),
                  float4(as_type<char4>(p1.x ^ 0x80808080u)),
                  float4(as_type<char4>(p1.y ^ 0x80808080u)),
                  float4(as_type<char4>(p1.z ^ 0x80808080u)),
                  float4(as_type<char4>(p1.w ^ 0x80808080u)),
                  x_u4 + ulong(g) * 4ul),
              acc);
        }
        const float dot_v = q4_lm_reduce8(acc);
        if (k_lane == 0u) {
          const float val = round_bf16 ? float(bfloat(dot_v)) : dot_v;
          const int32_t ci = int32_t(v);
          if (best_i < 0 || val > best_v || (val == best_v && ci < best_i)) {
            best_v = val;
            best_i = ci;
          }
        }
      }
    }
    q4_lm_argmax_sg_reduce4(best_v, best_i);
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

  // Batched M = 2..=16: process in 4-row tiles sharing weight loads across rows.
  for (uint r0 = 0u; r0 < M; r0 += 4u) {
    const uint nr = min(4u, M - r0);
    float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t best_i[4] = {-1, -1, -1, -1};

    for (uint v_base = start; v_base < end; v_base += 16u) {
      const uint v = v_base + sg * 4u + r_id;
      if (v < end) {
        const device uint4* w_row = w_u4 + ulong(v) * row_u4_stride;
        const device half* s_row = scales + ulong(v) * ulong(n_groups);
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
          for (uint i = 0u; i < nr; ++i) {
            acc[i] = fma(
                sc,
                q4_lm_dot32_x(
                    w0, w1, w2, w3, w4, w5, w6, w7,
                    x_u4 + ulong(r0 + i) * x_row_u4 + ulong(g) * 4ul),
                acc[i]);
          }
        }
        for (uint i = 0u; i < nr; ++i) {
          const float dot_v = q4_lm_reduce8(acc[i]);
          if (k_lane == 0u) {
            const float val = round_bf16 ? float(bfloat(dot_v)) : dot_v;
            const int32_t ci = int32_t(v);
            if (best_i[i] < 0 || val > best_v[i] ||
                (val == best_v[i] && ci < best_i[i])) {
              best_v[i] = val;
              best_i[i] = ci;
            }
          }
        }
      }
    }
    for (uint i = 0u; i < nr; ++i) {
      q4_lm_argmax_sg_reduce4(best_v[i], best_i[i]);
      if (lane == 0u) {
        tg_v[r0 + i][sg] = best_v[i];
        tg_i[r0 + i][sg] = best_i[i];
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
}

// ============================================================================
// 2. Stage 1 NAX (`qwen4_lm_head_q8_argmax_stage1_nax`)
//    Apple10+ NAX MPP `matmul2d(16, 32, 32, mode::multiply)` + KS = 4 (4 SGs).
//    Grid: (num_splits = ceil(V / 64), 1, 1), TG: (128, 1, 1) -> 64 cols/TG.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q8_argmax_stage1_nax(
    const device bfloat* x [[buffer(0)]],
    const device uint4* w_u4 [[buffer(1)]],
    const device half* scales [[buffer(2)]],
    device float* partial_vals [[buffer(3)]],
    device int32_t* partial_idxs [[buffer(4)]],
    constant Qwen4LmHeadParams& params [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSM = 16;
  constexpr int TSN = 32;
  constexpr int BK = 32;
  constexpr int KS = 4;
  constexpr int TILES_PER_TG = 2; // 64 vocab rows per TG
  constexpr int STAGE_STRIDE = 136;

  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const int M = int(params.rows);
  const int V = int(params.out_dim);
  const int K = int(params.in_dim);
  const uint n_groups = params.in_dim >> 5u;
  const int base_n = int(split) * (TSN * TILES_PER_TG);
  if (base_n >= V || M <= 0) {
    return;
  }
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const bool round_bf16 = (params.flags & 1u) != 0u;

  constexpr auto desc_mul = matmul2d_descriptor(
      TSM, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_mul, metal::execution_simdgroup> op_mul;

  device bfloat* A = const_cast<device bfloat*>(x);
  dev_b_t tA(A, extents_t(K, M), strides_t{1, K});

  // Shared buffer holds either `stage[32 * 136]` bf16 (8,704 B) or
  // `partials[(KS - 1) * 16 * 32]` f32 (6,144 B).
  alignas(16) threadgroup float smem_buf[(TSN * STAGE_STRIDE + 1) / 2];
  threadgroup float stage_s[KS][TSN];
  threadgroup bfloat* stage = reinterpret_cast<threadgroup bfloat*>(smem_buf);

  tg_b_t tB(stage + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STAGE_STRIDE});
  auto a_chunk = [&](int k) { return tA.template slice<BK, TSM>(k, 0); };
  auto b_chunk = tB.template slice<BK, TSN>(0, 0);
  using a_chunk_t = decltype(a_chunk(0));
  using b_chunk_t = decltype(b_chunk);

  const uint r = tid >> 2u;   // 0..31
  const uint g4 = tid & 3u;   // 0..3
  const uint dst_off = r * uint(STAGE_STRIDE) + g4 * 32u;
  const bool full_m = (M == TSM);

  float best_v[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t best_i[4] = {-1, -1, -1, -1};

  for (int tile = 0; tile < TILES_PER_TG; ++tile) {
    const int n_off = base_n + tile * TSN;
    if (n_off >= V) {
      break;
    }
    const int cols = min(TSN, V - n_off);
    const uint row_idx = uint(n_off) + r;
    const bool valid_row = row_idx < params.out_dim;
    const device uint4* w_row = w_u4 + ulong(row_idx) * row_u4_stride;
    const device half* s_row = scales + ulong(row_idx) * ulong(n_groups);

    auto Dacc = op_mul.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
    auto Dtmp = op_mul.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dacc[i] = 0.0f;
    }

    for (uint g_base = 0u; g_base < n_groups; g_base += 4u) {
      const uint g_load = g_base + g4;
      if (valid_row && g_load < n_groups) {
        const uint4 p0 = w_row[g_load * 2u + 0u];
        const uint4 p1 = w_row[g_load * 2u + 1u];
        q4_lm_stage_sym_q8_32_bf16(p0, p1, stage + dst_off);
        stage_s[g4][r] = float(s_row[g_load]);
      } else {
        q4_lm_stage_zero_32_bf16(stage + dst_off);
        stage_s[g4][r] = 0.0f;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint g_sg = g_base + sg;
      if (g_sg < n_groups) {
        const int k = int(g_sg * 32u);
        if (full_m) {
          auto a = a_chunk(k);
          op_mul.run(a, b_chunk, Dtmp);
        } else {
          dev_b_t vA(A + k, extents_t(BK, M), strides_t{1, K});
          op_mul.run(vA, b_chunk, Dtmp);
        }
        const threadgroup float* sc_ptr = stage_s[sg];
#pragma unroll
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          const auto idx = Dtmp.get_multidimensional_index(i);
          Dacc[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc[i]);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int kBlockSize = TSM * TSN; // 512 floats
    if (sg > 0u) {
      tg_f_t tP(smem_buf + (sg - 1u) * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
#pragma unroll
      for (uint g = 0u; g < uint(KS - 1); ++g) {
        tg_f_t tP(smem_buf + g * kBlockSize, extents_t(TSN, TSM), strides_t{1, TSN});
        auto part = op_mul.template get_destination_cooperative_tensor<a_chunk_t, b_chunk_t, float>();
        part.load(tP);
#pragma unroll
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          Dacc[i] += part[i];
        }
      }
      tg_f_t tOut(smem_buf, extents_t(TSN, TSM), strides_t{1, TSN});
      Dacc.store(tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = 0u, r_m = sg; r_m < uint(M); r_m += 4u, ++idx) {
      float tv = -INFINITY;
      int32_t ti = -1;
      if (lane < uint(cols)) {
        float val = smem_buf[r_m * uint(TSN) + lane];
        if (round_bf16) {
          val = float(bfloat(val));
        }
        tv = val;
        ti = int32_t(n_off + int(lane));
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
        if (best_i[idx] < 0 || tv > best_v[idx] ||
            (tv == best_v[idx] && ti < best_i[idx])) {
          best_v[idx] = tv;
          best_i[idx] = ti;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0u) {
    for (uint idx = 0u, r_m = sg; r_m < uint(M); r_m += 4u, ++idx) {
      const ulong out_slot = ulong(r_m) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = best_v[idx];
      partial_idxs[out_slot] = best_i[idx];
    }
  }
}

// ============================================================================
// 3. Stage 2 Argmax Reduction (`qwen4_lm_head_argmax_stage2`)
//    Grid: (M, 1, 1), TG: (stage2_threads, 1, 1) (power of 2 <= 1024).
// ============================================================================
[[kernel]] void qwen4_lm_head_argmax_stage2(
    const device float* partial_vals [[buffer(0)]],
    const device int32_t* partial_idxs [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    constant Qwen4LmHeadParams& params [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= params.rows) {
    return;
  }
  const uint tg_threads = params.stage2_threads;
  const uint num_sgs = tg_threads >> 5u;
  const ulong base = ulong(row) * ulong(params.num_splits);

  float best_v = -INFINITY;
  int32_t best_i = -1;
  for (uint s = tid; s < params.num_splits; s += tg_threads) {
    const float v = partial_vals[base + s];
    const int32_t i = partial_idxs[base + s];
    if (i >= 0 && (best_i < 0 || v > best_v || (v == best_v && i < best_i))) {
      best_v = v;
      best_i = i;
    }
  }

#pragma unroll
  for (ushort mask = 16; mask > 0; mask >>= 1) {
    const float ov = simd_shuffle_xor(best_v, mask);
    const int32_t oi = simd_shuffle_xor(best_i, mask);
    if (oi >= 0 && (best_i < 0 || ov > best_v || (ov == best_v && oi < best_i))) {
      best_v = ov;
      best_i = oi;
    }
  }

  threadgroup float tg_v[32];
  threadgroup int32_t tg_i[32];
  if (lane == 0u) {
    tg_v[sg] = best_v;
    tg_i[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float v = (lane < num_sgs) ? tg_v[lane] : -INFINITY;
    int32_t i = (lane < num_sgs) ? tg_i[lane] : -1;
#pragma unroll
    for (ushort mask = 16; mask > 0; mask >>= 1) {
      const float ov = simd_shuffle_xor(v, mask);
      const int32_t oi = simd_shuffle_xor(i, mask);
      if (oi >= 0 && (i < 0 || ov > v || (ov == v && oi < i))) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0u) {
      out_ids[row] = i;
    }
  }
}
