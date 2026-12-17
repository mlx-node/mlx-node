// AOT Metal 4 NAX Bidirectional FlashAttention for Qwen-Image VAE MidBlock (D=384, D=768, D=1152)
// Compiled into `paged_attn.metallib` with `-x metal -std=metal4.0 -O3 -mmacosx-version-min=<target>` (0 JIT).
// Standalone pure Metal 4 (zero MLX headers); gated on Apple10+ NAX at runtime.
//
// Kernels:
//   - `qwen_image_sdpa_d384_nax_bf16`:
//     Bidirectional FlashAttention, D = 384 (v1 VAE MidBlock),
//     Grid: (ceil(Q_len / 32), H, B), TG: (192, 1, 1) (6 SGs = 2 Q-groups x 3 D-groups, BQ=32, BK=32, 12 KiB TG).
//   - `qwen_image_sdpa_d768_nax_bf16`:
//     Bidirectional FlashAttention, D = 768 (v2.1 VAE encoder MidBlock),
//     Grid: (ceil(Q_len / 16), H, B), TG: (192, 1, 1) (6 SGs = 1 Q-group x 6 D-groups, BQ=16, BK=32, 12 KiB TG).
//   - `qwen_image_sdpa_d1152_nax_bf16`:
//     Bidirectional FlashAttention, D = 1152 (v2.1 VAE decoder MidBlock),
//     Grid: (ceil(Q_len / 16), H, B), TG: (288, 1, 1) (9 SGs = 1 Q-group x 9 D-groups, BQ=16, BK=32, 18 KiB TG).
//
// All variants take BF16 Q/K/V in BHSD [B, H(_kv), S, D], write BHSD [B, H, Q_len, D]
// (out_bshd == 0) or BSHD [B, Q_len, H * D] (out_bshd != 0), split D across kDGroups
// simdgroups (128 cols each) so every SG keeps O in 64 floats/lane with zero register spills
// and bank-conflict-free S_tg cross-SG reduction.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Parameter ABI (sizeof = 32 bytes; must match mlx_qwen_image_metal.cpp)
// ============================================================================

struct QwenImageSdpaNaxParams {
  uint  B;           // batch size (>= 1)
  uint  H;           // query head count (>= 1)
  uint  H_kv;        // KV head count (>= 1, H % H_kv == 0)
  uint  Q_len;       // query sequence length (>= 1)
  uint  KV_len;      // key/value sequence length (>= 1)
  uint  out_bshd;    // 0 = BHSD [B, H, Q_len, D], non-zero = BSHD [B, Q_len, H * D]
  float scale_log2e; // precomputed (scale * log2(e)), e.g. (1 / sqrt(D)) * 1.4426950408889634f
  uint  _pad0;       // reserved (0)
};

namespace {

constant constexpr float kSdpaNegInf = -3.402823466e+38f;

template <int kD, uint kQGroups, uint kDGroups>
__attribute__((always_inline)) inline void qwen_image_sdpa_nax_impl(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device bfloat* O,
    constant QwenImageSdpaNaxParams& p,
    threadgroup float* S_tg,
    uint3 tgid,
    uint sg,
    uint lane) {
  static_assert(kD == int(kDGroups * 128u), "kD must equal kDGroups * 128");
  constexpr int kSgQ = 16;
  constexpr int kBQ = int(kQGroups) * kSgQ;
  constexpr int kBK = 32;

  const uint q_tg_base = tgid.x * uint(kBQ);
  const uint h = tgid.y;
  const uint b = tgid.z;
  if (p.Q_len == 0u || p.KV_len == 0u || q_tg_base >= p.Q_len || h >= p.H || b >= p.B) {
    return;
  }

  const uint qm = (kQGroups == 1u) ? 0u : (sg / kDGroups);
  const uint dm = (kQGroups == 1u) ? sg : (sg - qm * kDGroups);
  const uint q_base = q_tg_base + qm * uint(kSgQ);
  const bool active_q = (q_base < p.Q_len);
  const uint q_rows = active_q ? min(uint(kSgQ), p.Q_len - q_base) : 0u;
  const bool full_q = (q_rows == uint(kSgQ));
  const uint d_off = dm * 128u;

  const uint kv_h = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
  const ulong q_head_off = (ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.Q_len) * ulong(kD);
  const ulong q_off = active_q ? (q_head_off + ulong(q_base) * ulong(kD) + ulong(d_off)) : 0ul;
  const ulong kv_off =
      (ulong(b) * ulong(p.H_kv) + ulong(kv_h)) * ulong(p.KV_len) * ulong(kD) + ulong(d_off);
  device bfloat* Q_ptr = const_cast<device bfloat*>(Q + q_off);
  device bfloat* K_ptr = const_cast<device bfloat*>(K + kv_off);
  device bfloat* V_ptr = const_cast<device bfloat*>(V + kv_off);

  constexpr auto qk_set_d = matmul2d_descriptor(
      kSgQ, kBK, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_d = matmul2d_descriptor(
      kSgQ, kBK, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_d = matmul2d_descriptor(
      kSgQ, 32, kBK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_set_d, execution_simdgroup> qk_set;
  matmul2d<qk_acc_d, execution_simdgroup> qk_acc;
  matmul2d<pv_d, execution_simdgroup> pv_op;

  auto qp_proto = tensor(Q_ptr, extents<int, 32, kSgQ>(), array<int, 2>{1, kD});
  auto kp_proto = tensor(K_ptr, extents<int, 32, kBK>(), array<int, 2>{1, kD});
  auto s0 = qk_set.template get_destination_cooperative_tensor<decltype(qp_proto), decltype(kp_proto), float>();
  auto sb0 = qk_set.template get_destination_cooperative_tensor<decltype(qp_proto), decltype(kp_proto), bfloat>();
  auto p_proto = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(kp_proto), float>();
  auto o1 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(kp_proto), float>();
  auto o2 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(kp_proto), float>();
  auto o3 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(kp_proto), float>();
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    o0[i] = 0.0f;
    o1[i] = 0.0f;
    o2[i] = 0.0f;
    o3[i] = 0.0f;
  }

  float m_raw[2] = {kSdpaNegInf, kSdpaNegInf};
  float l_row[2] = {0.0f, 0.0f};
  const float scale2 = p.scale_log2e;
  const uint nk_aligned = p.KV_len / uint(kBK);
  const uint kv_rem = p.KV_len - nk_aligned * uint(kBK);
  const uint qm_base = qm * (kDGroups * 512u);
  const uint sg_base = qm_base + dm * 512u;

  for (uint kb = 0u; kb < nk_aligned; ++kb) {
    const ulong step_off = ulong(kb) * ulong(kBK) * ulong(kD);
    if (active_q) {
      device bfloat* Kb = K_ptr + step_off;
      auto k0 = tensor(Kb + 0, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto k1 = tensor(Kb + 32, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto k2 = tensor(Kb + 64, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto k3 = tensor(Kb + 96, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      if (full_q) {
        auto qt0 = tensor(Q_ptr + 0, extents<int, 32, kSgQ>(), array<int, 2>{1, kD});
        auto qt1 = tensor(Q_ptr + 32, extents<int, 32, kSgQ>(), array<int, 2>{1, kD});
        auto qt2 = tensor(Q_ptr + 64, extents<int, 32, kSgQ>(), array<int, 2>{1, kD});
        auto qt3 = tensor(Q_ptr + 96, extents<int, 32, kSgQ>(), array<int, 2>{1, kD});
        qk_set.run(qt0, k0, s0);
        qk_acc.run(qt1, k1, s0);
        qk_acc.run(qt2, k2, s0);
        qk_acc.run(qt3, k3, s0);
      } else {
        auto qt0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 0, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
        auto qt1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 32, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
        auto qt2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 64, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
        auto qt3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 96, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
        qk_set.run(qt0, k0, s0);
        qk_acc.run(qt1, k1, s0);
        qk_acc.run(qt2, k2, s0);
        qk_acc.run(qt3, k3, s0);
      }
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        S_tg[sg_base + uint(i) * 32u + lane] = s0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_q) {
      float tmax[2] = {kSdpaNegInf, kSdpaNegInf};
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        const uint off = uint(i) * 32u + lane;
        float sv = S_tg[qm_base + off];
#pragma unroll
        for (uint d = 1u; d < kDGroups; ++d) {
          sv += S_tg[qm_base + d * 512u + off];
        }
        s0[i] = sv;
        const uint rs = (uint(i) >> 2u) & 1u;
        tmax[rs] = max(tmax[rs], sv);
      }
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        tmax[r] = max(tmax[r], simd_shuffle_xor(tmax[r], ushort(1)));
        tmax[r] = max(tmax[r], simd_shuffle_xor(tmax[r], ushort(8)));
      }

      float neg_nm_s[2];
      float alpha[2];
      bool need_rescale = false;
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        const float nm = max(m_raw[r], tmax[r]);
        neg_nm_s[r] = -nm * scale2;
        if (nm != m_raw[r]) {
          alpha[r] = fast::exp2((m_raw[r] - nm) * scale2);
          need_rescale = true;
        } else {
          alpha[r] = 1.0f;
        }
        m_raw[r] = nm;
      }

      float lsum[2] = {0.0f, 0.0f};
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        const uint rs = (uint(i) >> 2u) & 1u;
        const float e = fast::exp2(fma(s0[i], scale2, neg_nm_s[rs]));
        sb0[i] = bfloat(e);
        lsum[rs] += e;
      }
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        lsum[r] += simd_shuffle_xor(lsum[r], ushort(1));
        lsum[r] += simd_shuffle_xor(lsum[r], ushort(8));
        l_row[r] = fma(l_row[r], alpha[r], lsum[r]);
      }

      if (simd_any(need_rescale)) {
#pragma unroll
        for (ushort i = 0; i < 16; ++i) {
          const float a = alpha[(uint(i) >> 2u) & 1u];
          o0[i] *= a;
          o1[i] *= a;
          o2[i] *= a;
          o3[i] *= a;
        }
      }

      auto p0 = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(sb0);
      device bfloat* Vb = V_ptr + step_off;
      auto v0 = tensor(Vb + 0, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto v1 = tensor(Vb + 32, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto v2 = tensor(Vb + 64, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      auto v3 = tensor(Vb + 96, extents<int, 32, kBK>(), array<int, 2>{1, kD});
      pv_op.run(p0, v0, o0);
      pv_op.run(p0, v1, o1);
      pv_op.run(p0, v2, o2);
      pv_op.run(p0, v3, o3);
    }
    // Unconditional barrier across all simdgroups: guarantees S_tg reads completed
    // before the next kb iteration (or peeled kv_rem tail) overwrites S_tg.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Peeled tail for KV_len % 32 != 0.
  if (kv_rem > 0u) {
    const int kr = int(kv_rem);
    const ulong step_off = ulong(nk_aligned) * ulong(kBK) * ulong(kD);
    if (active_q) {
      device bfloat* Kb = K_ptr + step_off;
      auto qt0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 0, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
      auto qt1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 32, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
      auto qt2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 64, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
      auto qt3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 96, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, kD});
      auto k0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 0, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto k1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 32, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto k2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 64, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto k3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 96, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      qk_set.run(qt0, k0, s0);
      qk_acc.run(qt1, k1, s0);
      qk_acc.run(qt2, k2, s0);
      qk_acc.run(qt3, k3, s0);
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        S_tg[sg_base + uint(i) * 32u + lane] = s0[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active_q) {
      float tmax[2] = {kSdpaNegInf, kSdpaNegInf};
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        const uint off = uint(i) * 32u + lane;
        const bool oob = uint(s0.get_multidimensional_index(i)[0]) >= kv_rem;
        float sv = kSdpaNegInf;
        if (!oob) {
          sv = S_tg[qm_base + off];
#pragma unroll
          for (uint d = 1u; d < kDGroups; ++d) {
            sv += S_tg[qm_base + d * 512u + off];
          }
        }
        s0[i] = sv;
        const uint rs = (uint(i) >> 2u) & 1u;
        tmax[rs] = max(tmax[rs], sv);
      }
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        tmax[r] = max(tmax[r], simd_shuffle_xor(tmax[r], ushort(1)));
        tmax[r] = max(tmax[r], simd_shuffle_xor(tmax[r], ushort(8)));
      }

      float neg_nm_s[2];
      float alpha[2];
      bool need_rescale = false;
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        const float nm = max(m_raw[r], tmax[r]);
        neg_nm_s[r] = -nm * scale2;
        if (nm != m_raw[r]) {
          alpha[r] = fast::exp2((m_raw[r] - nm) * scale2);
          need_rescale = true;
        } else {
          alpha[r] = 1.0f;
        }
        m_raw[r] = nm;
      }

      float lsum[2] = {0.0f, 0.0f};
#pragma unroll
      for (ushort i = 0; i < 16; ++i) {
        const uint rs = (uint(i) >> 2u) & 1u;
        const bool oob = uint(s0.get_multidimensional_index(i)[0]) >= kv_rem;
        const float e = oob ? 0.0f : fast::exp2(fma(s0[i], scale2, neg_nm_s[rs]));
        sb0[i] = bfloat(e);
        lsum[rs] += e;
      }
#pragma unroll
      for (uint r = 0u; r < 2u; ++r) {
        lsum[r] += simd_shuffle_xor(lsum[r], ushort(1));
        lsum[r] += simd_shuffle_xor(lsum[r], ushort(8));
        l_row[r] = fma(l_row[r], alpha[r], lsum[r]);
      }

      if (simd_any(need_rescale)) {
#pragma unroll
        for (ushort i = 0; i < 16; ++i) {
          const float a = alpha[(uint(i) >> 2u) & 1u];
          o0[i] *= a;
          o1[i] *= a;
          o2[i] *= a;
          o3[i] *= a;
        }
      }

      auto p0 = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(sb0);
      device bfloat* Vb = V_ptr + step_off;
      auto v0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 0, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto v1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 32, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto v2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 64, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      auto v3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 96, dextents<int, 2>{32, kr}, array<int, 2>{1, kD});
      pv_op.run(p0, v0, o0);
      pv_op.run(p0, v1, o1);
      pv_op.run(p0, v2, o2);
      pv_op.run(p0, v3, o3);
    }
  }

  if (!active_q) {
    return;
  }
  const float inv_l[2] = {
      (l_row[0] > 0.0f) ? (1.0f / l_row[0]) : 0.0f,
      (l_row[1] > 0.0f) ? (1.0f / l_row[1]) : 0.0f,
  };
  const ulong b_stride = ulong(p.Q_len) * ulong(p.H) * ulong(kD);
  const ulong s_stride = ulong(p.H) * ulong(kD);
  device bfloat* O_base = (p.out_bshd != 0u)
      ? (O + ulong(b) * b_stride + ulong(q_base) * s_stride + ulong(h) * ulong(kD) + ulong(d_off))
      : (O + q_off);
  const ulong r_stride = (p.out_bshd != 0u) ? s_stride : ulong(kD);

#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    const auto idx = o0.get_multidimensional_index(i);
    const uint r = uint(idx[1]);
    if (r < q_rows) {
      const uint c = uint(idx[0]);
      const float il = inv_l[r >> 3u];
      const ulong row_off = ulong(r) * r_stride;
      O_base[row_off + ulong(c + 0u)] = bfloat(o0[i] * il);
      O_base[row_off + ulong(c + 32u)] = bfloat(o1[i] * il);
      O_base[row_off + ulong(c + 64u)] = bfloat(o2[i] * il);
      O_base[row_off + ulong(c + 96u)] = bfloat(o3[i] * il);
    }
  }
}

} // namespace

// ============================================================================
// Bidirectional Metal 4 NAX FlashAttention — D = 384 (v1 VAE MidBlock)
// Grid: (ceil(Q_len / 32), H, B), TG: (192, 1, 1) (6 SGs = 2 Q-groups x 3 D-groups)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_sdpa_d384_nax_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant QwenImageSdpaNaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // 2 Q-groups x 3 D-groups x 512 floats = 12,288 B.
  threadgroup float S_tg[2u * 3u * 512u];
  qwen_image_sdpa_nax_impl<384, 2u, 3u>(Q, K, V, O, p, S_tg, tgid, sg, lane);
}

// ============================================================================
// Bidirectional Metal 4 NAX FlashAttention — D = 768 (v2.1 VAE Encoder MidBlock)
// Grid: (ceil(Q_len / 16), H, B), TG: (192, 1, 1) (6 SGs = 1 Q-group x 6 D-groups)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_sdpa_d768_nax_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant QwenImageSdpaNaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // 1 Q-group x 6 D-groups x 512 floats = 12,288 B.
  threadgroup float S_tg[1u * 6u * 512u];
  qwen_image_sdpa_nax_impl<768, 1u, 6u>(Q, K, V, O, p, S_tg, tgid, sg, lane);
}

// ============================================================================
// Bidirectional Metal 4 NAX FlashAttention — D = 1152 (v2.1 VAE Decoder MidBlock)
// Grid: (ceil(Q_len / 16), H, B), TG: (288, 1, 1) (9 SGs = 1 Q-group x 9 D-groups)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(288)]] void
qwen_image_sdpa_d1152_nax_bf16(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    device bfloat* O [[buffer(3)]],
    constant QwenImageSdpaNaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // 1 Q-group x 9 D-groups x 512 floats = 18,432 B.
  threadgroup float S_tg[1u * 9u * 512u];
  qwen_image_sdpa_nax_impl<1152, 1u, 9u>(Q, K, V, O, p, S_tg, tgid, sg, lane);
}
