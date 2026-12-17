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
// Parameter ABI (sizeof = 48 bytes; must match mlx_qwen_image_metal.cpp)
// ============================================================================

struct QwenImageSdpaNaxParams {
  uint  B;            // batch size (>= 1)
  uint  H;            // query head count (>= 1)
  uint  H_kv;         // KV head count (>= 1, H % H_kv == 0)
  uint  Q_len;        // query sequence length (>= 1)
  uint  KV_len;       // key/value sequence length (>= 1)
  uint  out_bshd;     // 0 = BHSD [B, H, Q_len, D], non-zero = BSHD [B, Q_len, H * D]
  float scale_log2e;  // precomputed (scale * log2(e)), e.g. (1 / sqrt(D)) * 1.4426950408889634f
  uint  q_row_stride; // elements between consecutive Q rows (>= D; 0 -> D)
  uint  k_row_stride; // elements between consecutive K rows (>= D; 0 -> D)
  uint  v_row_stride; // elements between consecutive V rows (>= D; 0 -> D)
  uint  _pad0;        // reserved (0)
  uint  _pad1;        // reserved (0)
};

namespace {

constant constexpr float kSdpaNegInf = -3.402823466e+38f;

// Exact lane coordinate for 16x32 execution_simdgroup NAX output fragment:
// `sc.x` is the 4-aligned column offset in `{0, 4, 8, 12}` (with second half at `sc.x + 16`),
// `sc.y` is row `r0` in `0..7` (with second row `r1 = r0 + 8`).
__attribute__((always_inline)) inline ushort2 qwen_sdpa_nax_sc16(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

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

  const uint q_stride_u = (p.q_row_stride != 0u) ? p.q_row_stride : uint(kD);
  const uint k_stride_u = (p.k_row_stride != 0u) ? p.k_row_stride : uint(kD);
  const uint v_stride_u = (p.v_row_stride != 0u) ? p.v_row_stride : uint(kD);
  const int q_stride = int(q_stride_u);
  const int k_stride = int(k_stride_u);
  const int v_stride = int(v_stride_u);

  const uint kv_h = (p.H_kv == p.H) ? h : (h / (p.H / p.H_kv));
  const ulong q_head_off = (ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.Q_len) * ulong(q_stride_u);
  const ulong q_off = active_q ? (q_head_off + ulong(q_base) * ulong(q_stride_u) + ulong(d_off)) : 0ul;
  const ulong kv_head_idx = ulong(b) * ulong(p.H_kv) + ulong(kv_h);
  const ulong k_off = kv_head_idx * ulong(p.KV_len) * ulong(k_stride_u) + ulong(d_off);
  const ulong v_off = kv_head_idx * ulong(p.KV_len) * ulong(v_stride_u) + ulong(d_off);
  device bfloat* Q_ptr = const_cast<device bfloat*>(Q + q_off);
  device bfloat* K_ptr = const_cast<device bfloat*>(K + k_off);
  device bfloat* V_ptr = const_cast<device bfloat*>(V + v_off);

  constexpr auto qk_set_d = matmul2d_descriptor(
      kSgQ, kBK, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_d = matmul2d_descriptor(
      kSgQ, kBK, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_d = matmul2d_descriptor(
      kSgQ, 32, kBK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_set_d, execution_simdgroup> qk_set;
  matmul2d<qk_acc_d, execution_simdgroup> qk_acc;
  matmul2d<pv_d, execution_simdgroup> pv_op;

  auto qp_proto = tensor(Q_ptr, extents<int, 32, kSgQ>(), array<int, 2>{1, q_stride});
  auto kp_proto = tensor(K_ptr, extents<int, 32, kBK>(), array<int, 2>{1, k_stride});
  auto vp_proto = tensor(V_ptr, extents<int, 32, kBK>(), array<int, 2>{1, v_stride});
  auto s0 = qk_set.template get_destination_cooperative_tensor<decltype(qp_proto), decltype(kp_proto), float>();
  auto sb0 = qk_set.template get_destination_cooperative_tensor<decltype(qp_proto), decltype(kp_proto), bfloat>();
  auto p_proto = pv_op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto o0 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(vp_proto), float>();
  auto o1 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(vp_proto), float>();
  auto o2 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(vp_proto), float>();
  auto o3 = pv_op.template get_destination_cooperative_tensor<decltype(p_proto), decltype(vp_proto), float>();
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
    const ulong k_step_off = ulong(kb) * ulong(kBK) * ulong(k_stride_u);
    if (active_q) {
      device bfloat* Kb = K_ptr + k_step_off;
      auto k0 = tensor(Kb + 0, extents<int, 32, kBK>(), array<int, 2>{1, k_stride});
      auto k1 = tensor(Kb + 32, extents<int, 32, kBK>(), array<int, 2>{1, k_stride});
      auto k2 = tensor(Kb + 64, extents<int, 32, kBK>(), array<int, 2>{1, k_stride});
      auto k3 = tensor(Kb + 96, extents<int, 32, kBK>(), array<int, 2>{1, k_stride});
      if (full_q) {
        auto qt0 = tensor(Q_ptr + 0, extents<int, 32, kSgQ>(), array<int, 2>{1, q_stride});
        auto qt1 = tensor(Q_ptr + 32, extents<int, 32, kSgQ>(), array<int, 2>{1, q_stride});
        auto qt2 = tensor(Q_ptr + 64, extents<int, 32, kSgQ>(), array<int, 2>{1, q_stride});
        auto qt3 = tensor(Q_ptr + 96, extents<int, 32, kSgQ>(), array<int, 2>{1, q_stride});
        qk_set.run(qt0, k0, s0);
        qk_acc.run(qt1, k1, s0);
        qk_acc.run(qt2, k2, s0);
        qk_acc.run(qt3, k3, s0);
      } else {
        auto qt0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 0, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
        auto qt1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 32, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
        auto qt2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 64, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
        auto qt3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
            Q_ptr + 96, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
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
      const ulong v_step_off = ulong(kb) * ulong(kBK) * ulong(v_stride_u);
      device bfloat* Vb = V_ptr + v_step_off;
      auto v0 = tensor(Vb + 0, extents<int, 32, kBK>(), array<int, 2>{1, v_stride});
      auto v1 = tensor(Vb + 32, extents<int, 32, kBK>(), array<int, 2>{1, v_stride});
      auto v2 = tensor(Vb + 64, extents<int, 32, kBK>(), array<int, 2>{1, v_stride});
      auto v3 = tensor(Vb + 96, extents<int, 32, kBK>(), array<int, 2>{1, v_stride});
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
    const ulong k_step_off = ulong(nk_aligned) * ulong(kBK) * ulong(k_stride_u);
    if (active_q) {
      device bfloat* Kb = K_ptr + k_step_off;
      auto qt0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 0, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
      auto qt1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 32, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
      auto qt2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 64, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
      auto qt3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Q_ptr + 96, dextents<int, 2>{32, int(q_rows)}, array<int, 2>{1, q_stride});
      auto k0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 0, dextents<int, 2>{32, kr}, array<int, 2>{1, k_stride});
      auto k1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 32, dextents<int, 2>{32, kr}, array<int, 2>{1, k_stride});
      auto k2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 64, dextents<int, 2>{32, kr}, array<int, 2>{1, k_stride});
      auto k3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Kb + 96, dextents<int, 2>{32, kr}, array<int, 2>{1, k_stride});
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
      const ulong v_step_off = ulong(nk_aligned) * ulong(kBK) * ulong(v_stride_u);
      device bfloat* Vb = V_ptr + v_step_off;
      auto v0 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 0, dextents<int, 2>{32, kr}, array<int, 2>{1, v_stride});
      auto v1 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 32, dextents<int, 2>{32, kr}, array<int, 2>{1, v_stride});
      auto v2 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 64, dextents<int, 2>{32, kr}, array<int, 2>{1, v_stride});
      auto v3 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
          Vb + 96, dextents<int, 2>{32, kr}, array<int, 2>{1, v_stride});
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
  const ulong o_bhsd_off =
      (ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.Q_len) * ulong(kD) +
      ulong(q_base) * ulong(kD) + ulong(d_off);
  device bfloat* O_base = (p.out_bshd != 0u)
      ? (O + ulong(b) * b_stride + ulong(q_base) * s_stride + ulong(h) * ulong(kD) + ulong(d_off))
      : (O + o_bhsd_off);
  const ulong r_stride = (p.out_bshd != 0u) ? s_stride : ulong(kD);

  // Coalesced register-direct bfloat4 stores (16 x 8-byte stores/lane instead of 64 scalar stores).
  // `kD in {384, 768, 1152}`, `d_off`, `r_stride`, `c0`, and `c1` are all multiples of 4 elements.
  const ushort2 sc = qwen_sdpa_nax_sc16(ushort(lane));
  const uint r0 = uint(sc.y);
  const uint r1 = r0 + 8u;
  const uint c0 = uint(sc.x);
  const uint c1 = c0 + 16u;

  if (r0 < q_rows) {
    const float il0 = inv_l[0];
    device bfloat* row0 = O_base + ulong(r0) * r_stride;
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c0 + 0u)) =
        bfloat4(float4(o0[0], o0[1], o0[2], o0[3]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c1 + 0u)) =
        bfloat4(float4(o0[8], o0[9], o0[10], o0[11]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c0 + 32u)) =
        bfloat4(float4(o1[0], o1[1], o1[2], o1[3]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c1 + 32u)) =
        bfloat4(float4(o1[8], o1[9], o1[10], o1[11]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c0 + 64u)) =
        bfloat4(float4(o2[0], o2[1], o2[2], o2[3]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c1 + 64u)) =
        bfloat4(float4(o2[8], o2[9], o2[10], o2[11]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c0 + 96u)) =
        bfloat4(float4(o3[0], o3[1], o3[2], o3[3]) * il0);
    *reinterpret_cast<device bfloat4*>(row0 + ulong(c1 + 96u)) =
        bfloat4(float4(o3[8], o3[9], o3[10], o3[11]) * il0);
  }
  if (r1 < q_rows) {
    const float il1 = inv_l[1];
    device bfloat* row1 = O_base + ulong(r1) * r_stride;
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c0 + 0u)) =
        bfloat4(float4(o0[4], o0[5], o0[6], o0[7]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c1 + 0u)) =
        bfloat4(float4(o0[12], o0[13], o0[14], o0[15]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c0 + 32u)) =
        bfloat4(float4(o1[4], o1[5], o1[6], o1[7]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c1 + 32u)) =
        bfloat4(float4(o1[12], o1[13], o1[14], o1[15]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c0 + 64u)) =
        bfloat4(float4(o2[4], o2[5], o2[6], o2[7]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c1 + 64u)) =
        bfloat4(float4(o2[12], o2[13], o2[14], o2[15]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c0 + 96u)) =
        bfloat4(float4(o3[4], o3[5], o3[6], o3[7]) * il1);
    *reinterpret_cast<device bfloat4*>(row1 + ulong(c1 + 96u)) =
        bfloat4(float4(o3[12], o3[13], o3[14], o3[15]) * il1);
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
