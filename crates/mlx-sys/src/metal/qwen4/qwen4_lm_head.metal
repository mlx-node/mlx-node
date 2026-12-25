// AOT Fused `lm_head` + 2-Stage GPU Argmax for Qwen3.8-Flash-Next (qwen4_exp,
// M = 1..=16, V = 248320, K = 2048 / 2560).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Kernels:
//   1. `qwen4_lm_head_q8_argmax_stage1_simd`      (Q8_0 SYM_F16, M<=4 NAX / M=1..16 non-NAX)
//   2. `qwen4_lm_head_q8_argmax_stage1_nax`       (Q8_0 SYM_F16, M=5..=16 Apple10+ NAX)
//   3. `qwen4_lm_head_argmax_stage2`              (shared stage2, dynamic tg_threads <= 1024)
//   4. `qwen4_lm_head_q6k_t64_argmax_stage1_simd` (Q6_K Tiled64, M<=4 NAX / M=1..16 non-NAX)
//   5. `qwen4_lm_head_q6k_t64_argmax_stage1_nax`  (Q6_K Tiled64, M=5..=16 Apple10+ NAX)

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;
using namespace mpp::tensor_ops;

struct Qwen4LmHeadParams {
  uint32_t rows;            // M (1..=32)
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

  threadgroup float tg_v[32][4];
  threadgroup int32_t tg_i[32][4];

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
// 2. Stage 1 NAX (`qwen4_lm_head_q8_argmax_stage1_nax{_m8,,_m24,_m32}`)
//    Apple10+ NAX MPP `matmul2d(TSM, 32, 32, mode::multiply)` + KS = 4 (4 SGs).
//    Grid: (num_splits = ceil(V / 64), 1, 1), TG: (128, 1, 1) -> 64 cols/TG.
//    - `_m8`:  M <= 8   (TSM=8,  single accumulator -> 3x fewer NAX acc/tmp regs!)
//    - ``:     M <= 16  (TSM=16, single accumulator -> zero Dacc1 regs!)
//    - `_m24`: M = 17..24 (TSM_LO=16 + TSM_HI=8 -> halves hi NAX work & reduce!)
//    - `_m32`: M = 25..32 (TSM_LO=16 + TSM_HI=16)
// ============================================================================
template <int TSM>
inline void q4_lm_q8_argmax_stage1_nax_single_impl(
    const device bfloat* x,
    const device uint4* w_u4,
    const device half* scales,
    device float* partial_vals,
    device int32_t* partial_idxs,
    constant Qwen4LmHeadParams& params,
    threadgroup float* smem_buf,
    threadgroup float (*stage_s)[32],
    uint tgid_x,
    uint tid,
    uint lane,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSN = 32;
  constexpr int BK = 32;
  constexpr int KS = 4;
  constexpr int TILES_PER_TG = 2; // 64 vocab rows per TG
  constexpr int STAGE_STRIDE = 136;
  constexpr uint kMaxSlots = uint(TSM / 4);

  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const int M = min(int(params.rows), TSM);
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

  float best_v[kMaxSlots];
  int32_t best_i[kMaxSlots];
#pragma unroll
  for (uint i = 0u; i < kMaxSlots; ++i) {
    best_v[i] = -INFINITY;
    best_i[i] = -1;
  }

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

    constexpr int kBlockSize = TSM * TSN;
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
    if (tile + 1 < TILES_PER_TG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane == 0u) {
    for (uint idx = 0u, r_m = sg; r_m < uint(M); r_m += 4u, ++idx) {
      const ulong out_slot = ulong(r_m) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = best_v[idx];
      partial_idxs[out_slot] = best_i[idx];
    }
  }
}

template <int TSM_HI>
inline void q4_lm_q8_argmax_stage1_nax_dual_impl(
    const device bfloat* x,
    const device uint4* w_u4,
    const device half* scales,
    device float* partial_vals,
    device int32_t* partial_idxs,
    constant Qwen4LmHeadParams& params,
    threadgroup float* smem_buf,
    threadgroup float (*stage_s)[32],
    uint tgid_x,
    uint tid,
    uint lane,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_b_t = metal::tensor<threadgroup bfloat, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int TSM_LO = 16;
  constexpr int TSN = 32;
  constexpr int BK = 32;
  constexpr int KS = 4;
  constexpr int TILES_PER_TG = 2; // 64 vocab rows per TG
  constexpr int STAGE_STRIDE = 136;
  constexpr uint kMaxSlots = uint((TSM_LO + TSM_HI) / 4);

  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const int M = min(int(params.rows), TSM_LO + TSM_HI);
  const int V = int(params.out_dim);
  const int K = int(params.in_dim);
  const uint n_groups = params.in_dim >> 5u;
  const int base_n = int(split) * (TSN * TILES_PER_TG);
  if (base_n >= V || M <= 0) {
    return;
  }
  const ulong row_u4_stride = ulong(n_groups) * 2ul;
  const bool round_bf16 = (params.flags & 1u) != 0u;

  constexpr auto desc_lo = matmul2d_descriptor(
      TSM_LO, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto desc_hi = matmul2d_descriptor(
      TSM_HI, TSN, BK, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc_lo, metal::execution_simdgroup> op_lo;
  matmul2d<desc_hi, metal::execution_simdgroup> op_hi;

  device bfloat* A = const_cast<device bfloat*>(x);
  dev_b_t tA(A, extents_t(K, M), strides_t{1, K});

  threadgroup bfloat* stage = reinterpret_cast<threadgroup bfloat*>(smem_buf);

  tg_b_t tB(stage + int(sg) * BK, extents_t(BK, TSN), strides_t{1, STAGE_STRIDE});
  auto a_lo_chunk = [&](int k) { return tA.template slice<BK, TSM_LO>(k, 0); };
  auto a_hi_chunk = [&](int k) { return tA.template slice<BK, TSM_HI>(k, TSM_LO); };
  auto b_chunk = tB.template slice<BK, TSN>(0, 0);
  using a_lo_chunk_t = decltype(a_lo_chunk(0));
  using a_hi_chunk_t = decltype(a_hi_chunk(0));
  using b_chunk_t = decltype(b_chunk);

  const uint r = tid >> 2u;   // 0..31
  const uint g4 = tid & 3u;   // 0..3
  const uint dst_off = r * uint(STAGE_STRIDE) + g4 * 32u;
  const int M_lo = min(M, TSM_LO);
  const int M_hi = max(0, M - TSM_LO);
  const bool full_lo = (M_lo == TSM_LO);
  const bool full_hi = (M_hi == TSM_HI);

  float best_v[kMaxSlots];
  int32_t best_i[kMaxSlots];
#pragma unroll
  for (uint i = 0u; i < kMaxSlots; ++i) {
    best_v[i] = -INFINITY;
    best_i[i] = -1;
  }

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

    auto Dacc = op_lo.template get_destination_cooperative_tensor<a_lo_chunk_t, b_chunk_t, float>();
    auto Dacc1 = op_hi.template get_destination_cooperative_tensor<a_hi_chunk_t, b_chunk_t, float>();
#pragma unroll
    for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
      Dacc[i] = 0.0f;
    }
#pragma unroll
    for (uint16_t i = 0; i < Dacc1.get_capacity(); ++i) {
      Dacc1[i] = 0.0f;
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
        const threadgroup float* sc_ptr = stage_s[sg];
        {
          auto Dtmp = op_lo.template get_destination_cooperative_tensor<a_lo_chunk_t, b_chunk_t, float>();
          if (full_lo) {
            auto a = a_lo_chunk(k);
            op_lo.run(a, b_chunk, Dtmp);
          } else {
            dev_b_t vA(A + k, extents_t(BK, M_lo), strides_t{1, K});
            op_lo.run(vA, b_chunk, Dtmp);
          }
#pragma unroll
          for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
            const auto idx = Dtmp.get_multidimensional_index(i);
            Dacc[i] = fma(Dtmp[i], sc_ptr[idx[0]], Dacc[i]);
          }
        }
        if (M_hi > 0) {
          auto Dtmp1 = op_hi.template get_destination_cooperative_tensor<a_hi_chunk_t, b_chunk_t, float>();
          if (full_hi) {
            auto a1 = a_hi_chunk(k);
            op_hi.run(a1, b_chunk, Dtmp1);
          } else {
            dev_b_t vA1(A + ulong(TSM_LO) * ulong(K) + ulong(k), extents_t(BK, M_hi), strides_t{1, K});
            op_hi.run(vA1, b_chunk, Dtmp1);
          }
#pragma unroll
          for (uint16_t i = 0; i < Dacc1.get_capacity(); ++i) {
            const auto idx = Dtmp1.get_multidimensional_index(i);
            Dacc1[i] = fma(Dtmp1[i], sc_ptr[idx[0]], Dacc1[i]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    constexpr int kBlockSizeLo = TSM_LO * TSN; // 512 floats
    if (sg > 0u) {
      tg_f_t tP(smem_buf + (sg - 1u) * kBlockSizeLo, extents_t(TSN, TSM_LO), strides_t{1, TSN});
      Dacc.store(tP);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
#pragma unroll
      for (uint g = 0u; g < uint(KS - 1); ++g) {
        tg_f_t tP(smem_buf + g * kBlockSizeLo, extents_t(TSN, TSM_LO), strides_t{1, TSN});
        auto part = op_lo.template get_destination_cooperative_tensor<a_lo_chunk_t, b_chunk_t, float>();
        part.load(tP);
#pragma unroll
        for (uint16_t i = 0; i < Dacc.get_capacity(); ++i) {
          Dacc[i] += part[i];
        }
      }
      tg_f_t tOut(smem_buf, extents_t(TSN, TSM_LO), strides_t{1, TSN});
      Dacc.store(tOut);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = 0u, r_m = sg; r_m < uint(M_lo); r_m += 4u, ++idx) {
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

    if (M_hi > 0) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      constexpr int kBlockSizeHi = TSM_HI * TSN;
      if (sg > 0u) {
        tg_f_t tP(smem_buf + (sg - 1u) * kBlockSizeHi, extents_t(TSN, TSM_HI), strides_t{1, TSN});
        Dacc1.store(tP);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      if (sg == 0u) {
#pragma unroll
        for (uint g = 0u; g < uint(KS - 1); ++g) {
          tg_f_t tP(smem_buf + g * kBlockSizeHi, extents_t(TSN, TSM_HI), strides_t{1, TSN});
          auto part = op_hi.template get_destination_cooperative_tensor<a_hi_chunk_t, b_chunk_t, float>();
          part.load(tP);
#pragma unroll
          for (uint16_t i = 0; i < Dacc1.get_capacity(); ++i) {
            Dacc1[i] += part[i];
          }
        }
        tg_f_t tOut(smem_buf, extents_t(TSN, TSM_HI), strides_t{1, TSN});
        Dacc1.store(tOut);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      for (uint idx = 4u, r_local = sg; r_local < uint(M_hi); r_local += 4u, ++idx) {
        float tv = -INFINITY;
        int32_t ti = -1;
        if (lane < uint(cols)) {
          float val = smem_buf[r_local * uint(TSN) + lane];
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
    }
    if (tile + 1 < TILES_PER_TG) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane == 0u) {
    for (uint idx = 0u, r_m = sg; r_m < uint(M); r_m += 4u, ++idx) {
      const ulong out_slot = ulong(r_m) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = best_v[idx];
      partial_idxs[out_slot] = best_i[idx];
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q8_argmax_stage1_nax_m8(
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
  alignas(16) threadgroup float smem_buf[(32 * 136 + 1) / 2];
  threadgroup float stage_s[4][32];
  q4_lm_q8_argmax_stage1_nax_single_impl<8>(
      x, w_u4, scales, partial_vals, partial_idxs, params,
      smem_buf, stage_s, tgid_x, tid, lane, sg);
}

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
  alignas(16) threadgroup float smem_buf[(32 * 136 + 1) / 2];
  threadgroup float stage_s[4][32];
  q4_lm_q8_argmax_stage1_nax_single_impl<16>(
      x, w_u4, scales, partial_vals, partial_idxs, params,
      smem_buf, stage_s, tgid_x, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q8_argmax_stage1_nax_m24(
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
  alignas(16) threadgroup float smem_buf[(32 * 136 + 1) / 2];
  threadgroup float stage_s[4][32];
  q4_lm_q8_argmax_stage1_nax_dual_impl<8>(
      x, w_u4, scales, partial_vals, partial_idxs, params,
      smem_buf, stage_s, tgid_x, tid, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q8_argmax_stage1_nax_m32(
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
  alignas(16) threadgroup float smem_buf[(32 * 136 + 1) / 2];
  threadgroup float stage_s[4][32];
  q4_lm_q8_argmax_stage1_nax_dual_impl<16>(
      x, w_u4, scales, partial_vals, partial_idxs, params,
      smem_buf, stage_s, tgid_x, tid, lane, sg);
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

// ============================================================================
// Q6_K Tiled64 (`q6k@t64`) Helpers
// Exact layout from `kquant_m8_nax.h`:
//   w_u32:  uint32 [V/64][K/32][64][6]   (uint2 x 3 per 32-code unit)
//   scales: int8   [V/64][K/256][64][16] (uint4 = all 16 int8 sub-scales)
//   biases: half   [V/64][K/256][64][1]  (half d per 256 super-block)
// ============================================================================

inline uint2 q4_lm_q6k_bytes8(uint4 wa, uint2 wb, ushort q) {
  uint lo, hi;
  if (q == 0u) {
    lo = wa.x;
    hi = wa.y;
  } else if (q == 1u) {
    lo = (wa.y >> 16u) | (wa.z << 16u);
    hi = wa.z >> 16u;
  } else if (q == 2u) {
    lo = wa.w;
    hi = wb.x;
  } else {
    lo = (wb.x >> 16u) | (wb.y << 16u);
    hi = wb.y >> 16u;
  }
  const uint even = (lo & 0x3Fu) | ((lo >> 4u) & 0x3F00u) |
      ((lo >> 8u) & 0x3F0000u) | ((hi << 20u) & 0x3F000000u);
  const uint odd = ((lo >> 6u) & 0x3Fu) | ((lo >> 10u) & 0x3F00u) |
      ((lo >> 14u) & 0x030000u) | ((hi & 15u) << 18u) |
      ((hi << 14u) & 0x3F000000u);
  return uint2(even, odd);
}

inline float q4_lm_q6k_dot16_x(
    float4 w0e, float4 w0o, float4 w1e, float4 w1o, const device uint4* xp) {
  const uint4 q0 = xp[0];
  const uint4 q1 = xp[1];
  const bfloat4 x0 = as_type<bfloat4>(q0.xy);
  const bfloat4 x1 = as_type<bfloat4>(q0.zw);
  const bfloat4 x2 = as_type<bfloat4>(q1.xy);
  const bfloat4 x3 = as_type<bfloat4>(q1.zw);
  float4 d = w0e * float4(x0.x, x0.z, x1.x, x1.z);
  d = fma(w0o, float4(x0.y, x0.w, x1.y, x1.w), d);
  d = fma(w1e, float4(x2.x, x2.z, x3.x, x3.z), d);
  d = fma(w1o, float4(x2.y, x2.w, x3.y, x3.w), d);
  return (d.x + d.y) + (d.z + d.w);
}

inline float q4_lm_q6k_load_x16_eo(
    const device uint4* xp,
    thread float4& xe0,
    thread float4& xo0,
    thread float4& xe1,
    thread float4& xo1) {
  const uint4 q0 = xp[0];
  const uint4 q1 = xp[1];
  const bfloat4 x0 = as_type<bfloat4>(q0.xy);
  const bfloat4 x1 = as_type<bfloat4>(q0.zw);
  const bfloat4 x2 = as_type<bfloat4>(q1.xy);
  const bfloat4 x3 = as_type<bfloat4>(q1.zw);
  xe0 = float4(x0.x, x0.z, x1.x, x1.z);
  xo0 = float4(x0.y, x0.w, x1.y, x1.w);
  xe1 = float4(x2.x, x2.z, x3.x, x3.z);
  xo1 = float4(x2.y, x2.w, x3.y, x3.w);
  const float4 xs = (xe0 + xo0) + (xe1 + xo1);
  return (xs.x + xs.y) + (xs.z + xs.w);
}

inline float q4_lm_q6k_dot16_u_bias(
    uint2 b0,
    uint2 b1,
    float4 xe0,
    float4 xo0,
    float4 xe1,
    float4 xo1,
    float xsum) {
  float4 d = float4(as_type<uchar4>(b0.x)) * xe0;
  d = fma(float4(as_type<uchar4>(b0.y)), xo0, d);
  d = fma(float4(as_type<uchar4>(b1.x)), xe1, d);
  d = fma(float4(as_type<uchar4>(b1.y)), xo1, d);
  return ((d.x + d.y) + (d.z + d.w)) - 32.0f * xsum;
}

inline void q4_lm_stage_q6k_32_half(
    uint4 wa, uint2 wb, float s0, float m0, float s1, float m1,
    threadgroup half* dst) {
#pragma unroll
  for (ushort q = 0u; q < 4u; ++q) {
    const uint2 b = q4_lm_q6k_bytes8(wa, wb, q);
    const float s = (q < 2u) ? s0 : s1;
    const float m = (q < 2u) ? m0 : m1;
    const half4 e = half4(fma(float4(as_type<uchar4>(b.x)), float4(s), float4(m)));
    const half4 o = half4(fma(float4(as_type<uchar4>(b.y)), float4(s), float4(m)));
    *reinterpret_cast<threadgroup half4*>(dst + 8u * q) = half4(e.x, o.x, e.y, o.y);
    *reinterpret_cast<threadgroup half4*>(dst + 8u * q + 4u) = half4(e.z, o.z, e.w, o.w);
  }
}

// ============================================================================
// 4. Q6_K Tiled64 Stage 1 SIMD (`qwen4_lm_head_q6k_t64_argmax_stage1_simd`)
//    Zero NAX instructions — works on M1-M5+ for ALL M = 1..=16!
//    Grid: (num_splits = V / 64, 1, 1), TG: (128, 1, 1) -> 4 SGs split K,
//    lane 0..31 = 32 contiguous rows per half-tile (100% coalesced 768B/512B/64B).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_lm_head_q6k_t64_argmax_stage1_simd(
    const device uint4* x_u4 [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device int32_t* partial_idxs [[buffer(5)]],
    constant Qwen4LmHeadParams& params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = tgid_x;
  if (split >= params.num_splits) {
    return;
  }
  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint U = params.in_dim >> 5u;      // K / 32 (multiple of 8)
  const uint n_sb = params.in_dim >> 8u;   // K / 256
  const ulong x_row_u4 = ulong(U) * 4ul;
  const bool round_bf16 = (params.flags & 1u) != 0u;
  const uint base_v = split * 64u;
  if (base_v >= V || M == 0u) {
    return;
  }

  const uint first_u = (sg * U) / 4u;
  const uint last_u = ((sg + 1u) * U) / 4u;
  const device uint4* sc_u4 = reinterpret_cast<const device uint4*>(scales);

  threadgroup float tg_acc[4][4][32];

  if (M == 1u) {
    // Fused dual-half-tile K-loop: loads x and computes xsum0/xsum1 ONCE per u
    // across BOTH half_tile=0 (row lane) and half_tile=1 (row 32+lane),
    // software-pipelines `wp` loads across the two half-tiles and K-iterations,
    // replaces 16x (float4(u) - 32.0f) with `dot(u, x) - 32.0f * xsum`, and
    // finishes with a SINGLE threadgroup barrier!
    const uint v0 = base_v + lane;
    const uint v1 = base_v + 32u + lane;
    const bool valid0 = v0 < V;
    const bool valid1 = v1 < V;
    const device uint32_t* w_base0 =
        w_u32 + (ulong(split) * ulong(U) * 64ul + ulong(lane)) * 6ul;
    const device uint32_t* w_base1 =
        w_u32 + (ulong(split) * ulong(U) * 64ul + ulong(32u + lane)) * 6ul;
    const ulong sb_base0 = ulong(split) * ulong(n_sb) * 64ul + ulong(lane);
    const ulong sb_base1 = ulong(split) * ulong(n_sb) * 64ul + ulong(32u + lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (first_u < last_u) {
      uint cur_sb = first_u >> 3u;
      uint4 sc0 = valid0 ? sc_u4[sb_base0 + ulong(cur_sb) * 64ul] : uint4(0u);
      float dd0 = valid0 ? float(biases[sb_base0 + ulong(cur_sb) * 64ul]) : 0.0f;
      uint4 sc1 = valid1 ? sc_u4[sb_base1 + ulong(cur_sb) * 64ul] : uint4(0u);
      float dd1 = valid1 ? float(biases[sb_base1 + ulong(cur_sb) * 64ul]) : 0.0f;

      uint4 wa0 = uint4(0u);
      uint2 wb0 = uint2(0u);
      if (valid0) {
        const device uint2* wp0 =
            reinterpret_cast<const device uint2*>(w_base0 + ulong(first_u) * 384ul);
        wa0 = uint4(wp0[0], wp0[1]);
        wb0 = wp0[2];
      }

      for (uint u = first_u; u < last_u; ++u) {
        // Issue half_tile=1 weight loads and x loads while half_tile=0 weights are ready.
        uint4 wa1 = uint4(0u);
        uint2 wb1 = uint2(0u);
        if (valid1) {
          const device uint2* wp1 =
              reinterpret_cast<const device uint2*>(w_base1 + ulong(u) * 384ul);
          wa1 = uint4(wp1[0], wp1[1]);
          wb1 = wp1[2];
        }
        const device uint4* xp = x_u4 + ulong(u) * 4ul;
        float4 xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
        const float xsum0 = q4_lm_q6k_load_x16_eo(xp, xe0, xo0, xe1, xo1);
        const float xsum1 = q4_lm_q6k_load_x16_eo(xp + 2ul, xe2, xo2, xe3, xo3);

        const uint j = u & 7u;
        const uint u_next = u + 1u;
        const bool has_next = u_next < last_u;
        const uint next_sb = u_next >> 3u;

        // Compute half_tile=0 using already-loaded wa0/wb0 while wa1/wb1 arrive.
        if (valid0) {
          const uint pair0 = (sc0[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu;
          const float s0 = dd0 * float(as_type<char>(uchar(pair0 & 0xFFu)));
          const float s1 = dd0 * float(as_type<char>(uchar(pair0 >> 8u)));
          const uint2 b0 = q4_lm_q6k_bytes8(wa0, wb0, 0u);
          const uint2 b1 = q4_lm_q6k_bytes8(wa0, wb0, 1u);
          const uint2 b2 = q4_lm_q6k_bytes8(wa0, wb0, 2u);
          const uint2 b3 = q4_lm_q6k_bytes8(wa0, wb0, 3u);
          const float d0 = q4_lm_q6k_dot16_u_bias(b0, b1, xe0, xo0, xe1, xo1, xsum0);
          const float d1 = q4_lm_q6k_dot16_u_bias(b2, b3, xe2, xo2, xe3, xo3, xsum1);
          acc0 = fma(s1, d1, fma(s0, d0, acc0));
        }

        // Prefetch half_tile=0 for u+1 while computing half_tile=1.
        uint4 n_wa0 = uint4(0u);
        uint2 n_wb0 = uint2(0u);
        if (has_next && valid0) {
          const device uint2* wp0_n =
              reinterpret_cast<const device uint2*>(w_base0 + ulong(u_next) * 384ul);
          n_wa0 = uint4(wp0_n[0], wp0_n[1]);
          n_wb0 = wp0_n[2];
        }

        if (valid1) {
          const uint pair1 = (sc1[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu;
          const float s0 = dd1 * float(as_type<char>(uchar(pair1 & 0xFFu)));
          const float s1 = dd1 * float(as_type<char>(uchar(pair1 >> 8u)));
          const uint2 b0 = q4_lm_q6k_bytes8(wa1, wb1, 0u);
          const uint2 b1 = q4_lm_q6k_bytes8(wa1, wb1, 1u);
          const uint2 b2 = q4_lm_q6k_bytes8(wa1, wb1, 2u);
          const uint2 b3 = q4_lm_q6k_bytes8(wa1, wb1, 3u);
          const float d0 = q4_lm_q6k_dot16_u_bias(b0, b1, xe0, xo0, xe1, xo1, xsum0);
          const float d1 = q4_lm_q6k_dot16_u_bias(b2, b3, xe2, xo2, xe3, xo3, xsum1);
          acc1 = fma(s1, d1, fma(s0, d0, acc1));
        }

        wa0 = n_wa0;
        wb0 = n_wb0;
        if (has_next && next_sb != cur_sb) {
          cur_sb = next_sb;
          if (valid0) {
            const ulong sb_idx0 = sb_base0 + ulong(cur_sb) * 64ul;
            sc0 = sc_u4[sb_idx0];
            dd0 = float(biases[sb_idx0]);
          }
          if (valid1) {
            const ulong sb_idx1 = sb_base1 + ulong(cur_sb) * 64ul;
            sc1 = sc_u4[sb_idx1];
            dd1 = float(biases[sb_idx1]);
          }
        }
      }
    }

    tg_acc[sg][0][lane] = acc0;
    tg_acc[sg][1][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float tv = -INFINITY;
      int32_t ti = -1;
      if (valid0) {
        float val0 = (tg_acc[0][0][lane] + tg_acc[1][0][lane]) +
            (tg_acc[2][0][lane] + tg_acc[3][0][lane]);
        if (round_bf16) {
          val0 = float(bfloat(val0));
        }
        tv = val0;
        ti = int32_t(v0);
      }
      if (valid1) {
        float val1 = (tg_acc[0][1][lane] + tg_acc[1][1][lane]) +
            (tg_acc[2][1][lane] + tg_acc[3][1][lane]);
        if (round_bf16) {
          val1 = float(bfloat(val1));
        }
        const int32_t ci1 = int32_t(v1);
        if (ti < 0 || val1 > tv || (val1 == tv && ci1 < ti)) {
          tv = val1;
          ti = ci1;
        }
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
      if (lane == 0u) {
        partial_vals[split] = tv;
        partial_idxs[split] = ti;
      }
    }
    return;
  }

  // General M = 2..=32 path: each SG owns rows r_m = sg + 4*slot (up to 8 rows).
  float best_v[8] = {
      -INFINITY, -INFINITY, -INFINITY, -INFINITY,
      -INFINITY, -INFINITY, -INFINITY, -INFINITY};
  int32_t best_i[8] = {-1, -1, -1, -1, -1, -1, -1, -1};

  for (uint half_tile = 0u; half_tile < 2u; ++half_tile) {
    const uint row_in_tile = half_tile * 32u + lane;
    const uint v = base_v + row_in_tile;
    float acc[32];
    for (uint m = 0u; m < M; ++m) {
      acc[m] = 0.0f;
    }
    if (v < V) {
      const device uint32_t* w_base =
          w_u32 + (ulong(split) * ulong(U) * 64ul + ulong(row_in_tile)) * 6ul;
      const ulong sb_base = ulong(split) * ulong(n_sb) * 64ul + ulong(row_in_tile);
      uint cur_sb = ~0u;
      uint4 sc = uint4(0u);
      float dd = 0.0f;
      for (uint u = first_u; u < last_u; ++u) {
        const uint sb = u >> 3u;
        if (sb != cur_sb) {
          cur_sb = sb;
          const ulong sb_idx = sb_base + ulong(sb) * 64ul;
          sc = sc_u4[sb_idx];
          dd = float(biases[sb_idx]);
        }
        const device uint2* wp =
            reinterpret_cast<const device uint2*>(w_base + ulong(u) * 384ul);
        const uint4 wa = uint4(wp[0], wp[1]);
        const uint2 wb = wp[2];
        const uint j = u & 7u;
        const uint pair = (sc[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu;
        const float s0 = dd * float(as_type<char>(uchar(pair & 0xFFu)));
        const float s1 = dd * float(as_type<char>(uchar(pair >> 8u)));

        const uint2 b0 = q4_lm_q6k_bytes8(wa, wb, 0u);
        const uint2 b1 = q4_lm_q6k_bytes8(wa, wb, 1u);
        const uint2 b2 = q4_lm_q6k_bytes8(wa, wb, 2u);
        const uint2 b3 = q4_lm_q6k_bytes8(wa, wb, 3u);
        for (uint m = 0u; m < M; ++m) {
          const device uint4* xp = x_u4 + ulong(m) * x_row_u4 + ulong(u) * 4ul;
          float4 xe0, xo0, xe1, xo1, xe2, xo2, xe3, xo3;
          const float xsum0 = q4_lm_q6k_load_x16_eo(xp, xe0, xo0, xe1, xo1);
          const float xsum1 = q4_lm_q6k_load_x16_eo(xp + 2ul, xe2, xo2, xe3, xo3);
          const float d0 = q4_lm_q6k_dot16_u_bias(b0, b1, xe0, xo0, xe1, xo1, xsum0);
          const float d1 = q4_lm_q6k_dot16_u_bias(b2, b3, xe2, xo2, xe3, xo3, xsum1);
          acc[m] = fma(s1, d1, fma(s0, d0, acc[m]));
        }
      }
    }

    for (uint m_base = 0u, slot = 0u; m_base < M; m_base += 4u, ++slot) {
      const uint batch = min(4u, M - m_base);
      for (uint k = 0u; k < batch; ++k) {
        tg_acc[sg][k][lane] = acc[m_base + k];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint r_m = m_base + sg;
      if (r_m < M) {
        float tv = -INFINITY;
        int32_t ti = -1;
        if (v < V) {
          float val = (tg_acc[0][sg][lane] + tg_acc[1][sg][lane]) +
              (tg_acc[2][sg][lane] + tg_acc[3][sg][lane]);
          if (round_bf16) {
            val = float(bfloat(val));
          }
          tv = val;
          ti = int32_t(v);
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
          if (best_i[slot] < 0 || tv > best_v[slot] ||
              (tv == best_v[slot] && ti < best_i[slot])) {
            best_v[slot] = tv;
            best_i[slot] = ti;
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (lane == 0u) {
    for (uint slot = 0u, r_m = sg; r_m < M; r_m += 4u, ++slot) {
      const ulong out_slot = ulong(r_m) * ulong(params.num_splits) + ulong(split);
      partial_vals[out_slot] = best_v[slot];
      partial_idxs[out_slot] = best_i[slot];
    }
  }
}

// ============================================================================
// 5. Q6_K Tiled64 Stage 1 NAX (`qwen4_lm_head_q6k_t64_argmax_stage1_nax`)
//    Apple10+ NAX MPP `matmul2d(8/16, 32, 32, mode::multiply_accumulate)`:
//    reads activations directly via device tensor (zero astage, zero TG barriers
//    in the K loop, single 4 KB `bstage` aliased with `out_smem`, `simdgroup_barrier` only).
//    Grid: (num_splits = V / 64, 1, 1), TG: (64, 1, 1) -> 2 SGs x 32 cols = 64 cols/TG.
// ============================================================================
template <int kRows>
inline void q4_lm_q6k_t64_nax_impl(
    const device bfloat* x,
    const device uint32_t* w_u32,
    const device int8_t* scales,
    const device half* biases,
    device float* partial_vals,
    device int32_t* partial_idxs,
    constant Qwen4LmHeadParams& params,
    threadgroup half (*bstage)[32 * 32],
    threadgroup float (*sg_best_v)[32],
    threadgroup int32_t (*sg_best_i)[32],
    uint split,
    uint lane,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_h_t = metal::tensor<threadgroup half, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int kCols = 32;
  constexpr int kStep = 32;

  const uint M = params.rows;
  const uint V = params.out_dim;
  const uint K = params.in_dim;
  const uint U = K >> 5u;
  const uint n_sb = K >> 8u;
  const uint base_v = split * 64u;
  const bool round_bf16 = (params.flags & 1u) != 0u;
  const bool full_m = (M == uint(kRows));

  constexpr auto desc = matmul2d_descriptor(
      kRows, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, metal::execution_simdgroup> op;

  device bfloat* A = const_cast<device bfloat*>(x);
  const strides_t a_strides{1, int(K)};
  tg_h_t bt(bstage[sg], extents_t(kStep, kCols), strides_t{1, kStep});
  auto b_slice = bt.template slice<kStep, kCols>(0, 0);
  auto a_proto = tensor(A, extents<int, kStep, kRows>(), a_strides);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a_proto), decltype(b_slice), float>();
#pragma unroll
  for (uint16_t i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint row_in_tile = sg * 32u + lane;
  const uint v = base_v + row_in_tile;
  const bool valid = v < V;
  const device uint32_t* w_base =
      w_u32 + (ulong(split) * ulong(U) * 64ul + ulong(row_in_tile)) * 6ul;
  const ulong sb_base = ulong(split) * ulong(n_sb) * 64ul + ulong(row_in_tile);
  const device uint4* sc_u4 = reinterpret_cast<const device uint4*>(scales);

  uint4 sc = uint4(0u);
  float dd = 0.0f;
  uint4 wa = uint4(0u);
  uint2 wb = uint2(0u);
  if (valid) {
    sc = sc_u4[sb_base];
    dd = float(biases[sb_base]);
    const device uint2* wp0 = reinterpret_cast<const device uint2*>(w_base);
    wa = uint4(wp0[0], wp0[1]);
    wb = wp0[2];
  } else {
    threadgroup half4* dst4 =
        reinterpret_cast<threadgroup half4*>(bstage[sg] + lane * uint(kStep));
    const half4 z4 = half4(half(0.0f));
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = z4;
    }
  }

  for (uint u = 0u; u < U; ++u) {
    if (valid) {
      const uint j = u & 7u;
      const uint pair = (sc[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu;
      const float s0 = dd * float(as_type<char>(uchar(pair & 0xFFu)));
      const float s1 = dd * float(as_type<char>(uchar(pair >> 8u)));
      q4_lm_stage_q6k_32_half(
          wa, wb, s0, -32.0f * s0, s1, -32.0f * s1, bstage[sg] + lane * uint(kStep));
    }

    const uint u_next = u + 1u;
    if (valid && u_next < U) {
      if ((u_next & 7u) == 0u) {
        const ulong sb_idx = sb_base + ulong(u_next >> 3u) * 64ul;
        sc = sc_u4[sb_idx];
        dd = float(biases[sb_idx]);
      }
      const device uint2* wpn =
          reinterpret_cast<const device uint2*>(w_base + ulong(u_next) * 384ul);
      wa = uint4(wpn[0], wpn[1]);
      wb = wpn[2];
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (full_m) {
      auto a = tensor(A + ulong(u) * 32ul, extents<int, kStep, kRows>(), a_strides);
      op.run(a, b_slice, acc);
    } else {
      dev_b_t a(A + ulong(u) * 32ul, extents_t(kStep, int(M)), a_strides);
      op.run(a, b_slice, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Reuse `bstage[sg]` (2048 B) as `out_smem` (kRows * 32 * 4 <= 2048 B).
  threadgroup float* out_smem = reinterpret_cast<threadgroup float*>(bstage[sg]);
  tg_f_t tOut(out_smem, extents_t(kCols, kRows), strides_t{1, kCols});
  acc.store(tOut);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = 0u; m < M; ++m) {
    float tv = valid ? out_smem[m * uint(kCols) + lane] : -INFINITY;
    if (valid && round_bf16) {
      tv = float(bfloat(tv));
    }
    int32_t ti = valid ? int32_t(v) : -1;
#pragma unroll
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(tv, off);
      const int32_t oi = simd_shuffle_down(ti, off);
      if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) {
        tv = ov;
        ti = oi;
      }
    }
    if (lane == 0u) {
      sg_best_v[sg][m] = tv;
      sg_best_i[sg][m] = ti;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < M) {
    float bv = sg_best_v[0][lane];
    int32_t bi = sg_best_i[0][lane];
    const float ov = sg_best_v[1][lane];
    const int32_t oi = sg_best_i[1][lane];
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
    const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
    partial_vals[out_slot] = bv;
    partial_idxs[out_slot] = bi;
  }
}

// Dual-accumulator M = 17..=32 Q6_K Tiled64 NAX path: shares dequantized `bstage`
// weights across rows 0..15 (`matmul2d(16,32,32)`) and 16..M-1 (`matmul2d(kRowsHi,32,32)`).
template <int kRowsHi>
inline void q4_lm_q6k_t64_nax_m32_impl(
    const device bfloat* x,
    const device uint32_t* w_u32,
    const device int8_t* scales,
    const device half* biases,
    device float* partial_vals,
    device int32_t* partial_idxs,
    constant Qwen4LmHeadParams& params,
    threadgroup half (*bstage)[32 * 32],
    threadgroup float (*sg_best_v)[32],
    threadgroup int32_t (*sg_best_i)[32],
    uint split,
    uint lane,
    uint sg) {
  using extents_t = metal::dextents<int32_t, 2>;
  using strides_t = metal::array<int32_t, 2>;
  using dev_b_t = metal::tensor<device bfloat, extents_t, metal::tensor_inline>;
  using tg_h_t = metal::tensor<threadgroup half, extents_t, metal::tensor_inline>;
  using tg_f_t = metal::tensor<threadgroup float, extents_t, metal::tensor_inline>;

  constexpr int kRows = 16;
  constexpr int kCols = 32;
  constexpr int kStep = 32;

  const uint M = params.rows;
  const uint M_hi = M - 16u;
  const uint V = params.out_dim;
  const uint K = params.in_dim;
  const uint U = K >> 5u;
  const uint n_sb = K >> 8u;
  const uint base_v = split * 64u;
  const bool round_bf16 = (params.flags & 1u) != 0u;
  const bool full_hi = (M_hi == uint(kRowsHi));

  constexpr auto desc0 = matmul2d_descriptor(
      kRows, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc1 = matmul2d_descriptor(
      kRowsHi, kCols, kStep, false, true, false,
      matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc0, metal::execution_simdgroup> op0;
  matmul2d<desc1, metal::execution_simdgroup> op1;

  device bfloat* A0 = const_cast<device bfloat*>(x);
  device bfloat* A1 = A0 + 16ul * ulong(K);
  const strides_t a_strides{1, int(K)};
  tg_h_t bt(bstage[sg], extents_t(kStep, kCols), strides_t{1, kStep});
  auto b_slice = bt.template slice<kStep, kCols>(0, 0);
  auto a_proto0 = tensor(A0, extents<int, kStep, kRows>(), a_strides);
  auto a_proto1 = tensor(A1, extents<int, kStep, kRowsHi>(), a_strides);
  auto acc0 = op0.template get_destination_cooperative_tensor<
      decltype(a_proto0), decltype(b_slice), float>();
  auto acc1 = op1.template get_destination_cooperative_tensor<
      decltype(a_proto1), decltype(b_slice), float>();
#pragma unroll
  for (uint16_t i = 0; i < acc0.get_capacity(); ++i) {
    acc0[i] = 0.0f;
  }
#pragma unroll
  for (uint16_t i = 0; i < acc1.get_capacity(); ++i) {
    acc1[i] = 0.0f;
  }

  const uint row_in_tile = sg * 32u + lane;
  const uint v = base_v + row_in_tile;
  const bool valid = v < V;
  const device uint32_t* w_base =
      w_u32 + (ulong(split) * ulong(U) * 64ul + ulong(row_in_tile)) * 6ul;
  const ulong sb_base = ulong(split) * ulong(n_sb) * 64ul + ulong(row_in_tile);
  const device uint4* sc_u4 = reinterpret_cast<const device uint4*>(scales);

  uint4 sc = uint4(0u);
  float dd = 0.0f;
  uint4 wa = uint4(0u);
  uint2 wb = uint2(0u);
  if (valid) {
    sc = sc_u4[sb_base];
    dd = float(biases[sb_base]);
    const device uint2* wp0 = reinterpret_cast<const device uint2*>(w_base);
    wa = uint4(wp0[0], wp0[1]);
    wb = wp0[2];
  } else {
    threadgroup half4* dst4 =
        reinterpret_cast<threadgroup half4*>(bstage[sg] + lane * uint(kStep));
    const half4 z4 = half4(half(0.0f));
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      dst4[i] = z4;
    }
  }

  for (uint u = 0u; u < U; ++u) {
    if (valid) {
      const uint j = u & 7u;
      const uint pair = (sc[j >> 1u] >> (16u * (j & 1u))) & 0xFFFFu;
      const float s0 = dd * float(as_type<char>(uchar(pair & 0xFFu)));
      const float s1 = dd * float(as_type<char>(uchar(pair >> 8u)));
      q4_lm_stage_q6k_32_half(
          wa, wb, s0, -32.0f * s0, s1, -32.0f * s1, bstage[sg] + lane * uint(kStep));
    }

    const uint u_next = u + 1u;
    if (valid && u_next < U) {
      if ((u_next & 7u) == 0u) {
        const ulong sb_idx = sb_base + ulong(u_next >> 3u) * 64ul;
        sc = sc_u4[sb_idx];
        dd = float(biases[sb_idx]);
      }
      const device uint2* wpn =
          reinterpret_cast<const device uint2*>(w_base + ulong(u_next) * 384ul);
      wa = uint4(wpn[0], wpn[1]);
      wb = wpn[2];
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto a0 = tensor(A0 + ulong(u) * 32ul, extents<int, kStep, kRows>(), a_strides);
    op0.run(a0, b_slice, acc0);
    if (full_hi) {
      auto a1 = tensor(A1 + ulong(u) * 32ul, extents<int, kStep, kRowsHi>(), a_strides);
      op1.run(a1, b_slice, acc1);
    } else {
      dev_b_t a1(A1 + ulong(u) * 32ul, extents_t(kStep, int(M_hi)), a_strides);
      op1.run(a1, b_slice, acc1);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* out_smem = reinterpret_cast<threadgroup float*>(bstage[sg]);
  tg_f_t tOut0(out_smem, extents_t(kCols, kRows), strides_t{1, kCols});
  acc0.store(tOut0);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = 0u; m < 16u; ++m) {
    float tv = valid ? out_smem[m * uint(kCols) + lane] : -INFINITY;
    if (valid && round_bf16) {
      tv = float(bfloat(tv));
    }
    int32_t ti = valid ? int32_t(v) : -1;
#pragma unroll
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(tv, off);
      const int32_t oi = simd_shuffle_down(ti, off);
      if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) {
        tv = ov;
        ti = oi;
      }
    }
    if (lane == 0u) {
      sg_best_v[sg][m] = tv;
      sg_best_i[sg][m] = ti;
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  tg_f_t tOut1(out_smem, extents_t(kCols, kRowsHi), strides_t{1, kCols});
  acc1.store(tOut1);
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint m = 0u; m < M_hi; ++m) {
    float tv = valid ? out_smem[m * uint(kCols) + lane] : -INFINITY;
    if (valid && round_bf16) {
      tv = float(bfloat(tv));
    }
    int32_t ti = valid ? int32_t(v) : -1;
#pragma unroll
    for (ushort off = 16; off >= 1; off >>= 1) {
      const float ov = simd_shuffle_down(tv, off);
      const int32_t oi = simd_shuffle_down(ti, off);
      if (oi >= 0 && (ti < 0 || ov > tv || (ov == tv && oi < ti))) {
        tv = ov;
        ti = oi;
      }
    }
    if (lane == 0u) {
      sg_best_v[sg][16u + m] = tv;
      sg_best_i[sg][16u + m] = ti;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane < M) {
    float bv = sg_best_v[0][lane];
    int32_t bi = sg_best_i[0][lane];
    const float ov = sg_best_v[1][lane];
    const int32_t oi = sg_best_i[1][lane];
    if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
    const ulong out_slot = ulong(lane) * ulong(params.num_splits) + ulong(split);
    partial_vals[out_slot] = bv;
    partial_idxs[out_slot] = bi;
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void
qwen4_lm_head_q6k_t64_argmax_stage1_nax(
    const device bfloat* x [[buffer(0)]],
    const device uint32_t* w_u32 [[buffer(1)]],
    const device int8_t* scales [[buffer(2)]],
    const device half* biases [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device int32_t* partial_idxs [[buffer(5)]],
    constant Qwen4LmHeadParams& params [[buffer(6)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = tgid_x;
  if (split >= params.num_splits || split * 64u >= params.out_dim || params.rows == 0u) {
    return;
  }
  alignas(16) threadgroup half bstage[2][32 * 32];
  threadgroup float sg_best_v[2][32];
  threadgroup int32_t sg_best_i[2][32];
  if (params.rows <= 8u) {
    q4_lm_q6k_t64_nax_impl<8>(
        x, w_u32, scales, biases, partial_vals, partial_idxs, params,
        bstage, sg_best_v, sg_best_i, split, lane, sg);
  } else if (params.rows <= 16u) {
    q4_lm_q6k_t64_nax_impl<16>(
        x, w_u32, scales, biases, partial_vals, partial_idxs, params,
        bstage, sg_best_v, sg_best_i, split, lane, sg);
  } else if (params.rows <= 24u) {
    q4_lm_q6k_t64_nax_m32_impl<8>(
        x, w_u32, scales, biases, partial_vals, partial_idxs, params,
        bstage, sg_best_v, sg_best_i, split, lane, sg);
  } else {
    q4_lm_q6k_t64_nax_m32_impl<16>(
        x, w_u32, scales, biases, partial_vals, partial_idxs, params,
        bstage, sg_best_v, sg_best_i, split, lane, sg);
  }
}
