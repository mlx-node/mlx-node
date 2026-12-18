R"cuda(
#include <cuda_bf16.h>

__device__ __forceinline__ unsigned int qwen_vae_sdpa_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

// IEEE-754 maxNum that propagates NaN (unlike fmaxf, which suppresses NaN).
__device__ __forceinline__ float qwen_vae_sdpa_fmax_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

// Bank-conflict-free bijection mapping (row in 0..15, sub in 0..1) of a 16x16
// BF16 tile (32 chunks of 16 bytes = 4 full 128-byte SMEM lines) to chunk index
// 0..31. Guarantees 0-way bank conflicts for cp.async (2 lanes/row), ldmatrix.x4
// (K), and ldmatrix.x4.trans (V) with zero SMEM padding overhead.
__device__ __forceinline__ int qwen_vae_sdpa_slot(int r, int sub) {
  return ((r & 8) << 1) | (sub << 3) | ((r & 7) ^ (sub << 2));
}

template <int K_TILES, int WARPS_Q>
__device__ __forceinline__ void qwen_vae_sdpa_load_kv_coop(
    nv_bfloat16* dst_dw,
    const nv_bfloat16* base,
    long long row_stride,
    int row_start,
    int max_rows,
    bool full_tile,
    int d_warp_off,
    int qw,
    int lane) {
  const int cp_r = lane >> 1;
  const int cp_sub = lane & 1;
  const int cp_chunk = qwen_vae_sdpa_slot(cp_r, cp_sub);
  if (full_tile) {
    const nv_bfloat16* row_ptr =
        base + (static_cast<long long>(row_start) + cp_r) * row_stride + d_warp_off +
        cp_sub * 8;
#pragma unroll
    for (int kt = qw; kt < K_TILES; kt += WARPS_Q) {
      ptx_cp_async16_ca(dst_dw + kt * 256 + cp_chunk * 8, row_ptr + kt * 16);
    }
  } else {
    const long long gr = static_cast<long long>(row_start) + cp_r;
    const bool ok = (gr < max_rows);
    const nv_bfloat16* row_ptr = ok
        ? (base + gr * row_stride + d_warp_off + cp_sub * 8)
        : base;
#pragma unroll
    for (int kt = qw; kt < K_TILES; kt += WARPS_Q) {
      ptx_cp_async16_cg_zfill(
          dst_dw + kt * 256 + cp_chunk * 8,
          ok ? (row_ptr + kt * 16) : base,
          ok);
    }
  }
  ptx_cp_commit();
}

// High-performance BF16 Tensor-Core FlashAttention kernel for Qwen-Image(-2.1)
// VAE mid-block bidirectional self-attention (HEAD_DIM in {384, 768, 1152}).
//
// 2D Warp-Tiled Architecture (uniform 256 threads = 8 warps, 0 register spills):
//   - HEAD_DIM = 384:  WARPS_Q = 4, WARPS_D = 2 -> BQ = 64, BK = 16, D_WARP = 192
//                      Double-buffered sK + sV (24 KiB) + sS (8 KiB) = 32 KiB static SMEM.
//   - HEAD_DIM = 768:  WARPS_Q = 2, WARPS_D = 4 -> BQ = 32, BK = 16, D_WARP = 192
//                      Single-buffered sKV (24 KiB) + sS (8 KiB) = 32 KiB static SMEM.
//   - HEAD_DIM = 1152: WARPS_Q = 2, WARPS_D = 4 -> BQ = 32, BK = 16, D_WARP = 288
//                      Single-buffered sKV (36 KiB) + sS (8 KiB) = 44 KiB static SMEM.
//   - WARPS_Q warps along Q share each sK/sV tile (2x-4x higher arithmetic intensity),
//     while WARPS_D warps split HEAD_DIM so Q and FP32 O accumulators stay 100%
//     in registers with zero local-memory spills.
//   - Exact FP32 expf online softmax; P packed directly to BF16x2 MMA A-fragments
//     in registers (no P SMEM buffer).
//
// Launch configuration:
//   - BQ = (HEAD_DIM == 384) ? 64 : 32
//   - Grid:  ((N_q + BQ - 1) / BQ, H, B)
//   - Block: (256, 1, 1)
//   - Dynamic SMEM: 0 bytes (all variants <= 44 KiB static SMEM)
//
// Tensor contracts:
//   - Q: [B, H, N_q, HEAD_DIM] bf16 (last dim contiguous; base & outer strides 16B aligned).
//   - K, V: [B, H_kv, N_kv, HEAD_DIM] bf16 (H % H_kv == 0; last dim contiguous; 16B aligned).
//   - O: [B, H, N_q, HEAD_DIM] bf16 (OUT_BSHD == false), or
//        [B, N_q, H * HEAD_DIM] bf16 (OUT_BSHD == true).
//   - scale: float (e.g. 1.0f / sqrtf(HEAD_DIM)).
template <int HEAD_DIM, bool OUT_BSHD = false>
__global__ __launch_bounds__(256, 1)
void qwen_image_vae_sdpa_bf16(
    const nv_bfloat16* __restrict__ Q,
    const nv_bfloat16* __restrict__ K,
    const nv_bfloat16* __restrict__ V,
    nv_bfloat16* __restrict__ O,
    int H,
    int H_kv,
    int N_q,
    int N_kv,
    long long q_sb, long long q_sh, long long q_ss,
    long long k_sb, long long k_sh, long long k_ss,
    long long v_sb, long long v_sh, long long v_ss,
    float scale) {
  static_assert(
      HEAD_DIM == 384 || HEAD_DIM == 768 || HEAD_DIM == 1152,
      "HEAD_DIM must be 384, 768, or 1152");
  constexpr int WARPS_Q = (HEAD_DIM == 384) ? 4 : 2;
  constexpr int WARPS_D = (HEAD_DIM == 384) ? 2 : 4;
  constexpr bool DOUBLE_BUF_KV = (HEAD_DIM == 384);
  constexpr int BQ = 16 * WARPS_Q;
  constexpr int BK = 16;
  constexpr int D_WARP = HEAD_DIM / WARPS_D;
  constexpr int K_TILES = D_WARP / 16;
  constexpr int N_TILES = D_WARP / 8;

  const long long q_block_start = static_cast<long long>(blockIdx.x) * BQ;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (q_block_start >= N_q || N_kv <= 0) {
    return;
  }

  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int qw = warp / WARPS_D;
  const int dw = warp - qw * WARPS_D;
  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int d_warp_off = dw * D_WARP;
  const long long q_warp_start = q_block_start + qw * 16;

  constexpr int KV_BUFS = DOUBLE_BUF_KV ? 2 : 1;
  __shared__ alignas(128) nv_bfloat16 sKV[KV_BUFS][WARPS_D][K_TILES][256];
  __shared__ alignas(128) float sS[WARPS_Q][WARPS_D][8][32];

  nv_bfloat16* sK_dw = &sKV[0][dw][0][0];
  nv_bfloat16* sV_dw = &sKV[DOUBLE_BUF_KV ? 1 : 0][dw][0][0];

  // Load Q tile [16, D_WARP] directly into m16n8k16 A-fragment registers.
  unsigned int q_reg[K_TILES][4];
  {
    const nv_bfloat16* Q_base =
        Q + static_cast<long long>(b) * q_sb + static_cast<long long>(h) * q_sh +
        d_warp_off + 2 * tid_in_grp;
    const long long r0 = q_warp_start + group_id;
    const long long r1 = r0 + 8;
    const nv_bfloat16* Q_r0 = (r0 < N_q) ? (Q_base + r0 * q_ss) : nullptr;
    const nv_bfloat16* Q_r1 = (r1 < N_q) ? (Q_base + r1 * q_ss) : nullptr;
#pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
      q_reg[kt][0] = Q_r0 ? __ldg(reinterpret_cast<const unsigned int*>(Q_r0 + kt * 16)) : 0u;
      q_reg[kt][1] = Q_r1 ? __ldg(reinterpret_cast<const unsigned int*>(Q_r1 + kt * 16)) : 0u;
      q_reg[kt][2] = Q_r0 ? __ldg(reinterpret_cast<const unsigned int*>(Q_r0 + kt * 16 + 8)) : 0u;
      q_reg[kt][3] = Q_r1 ? __ldg(reinterpret_cast<const unsigned int*>(Q_r1 + kt * 16 + 8)) : 0u;
    }
  }

  const int kv_h = (H_kv == H) ? h : (h / (H / H_kv));
  const nv_bfloat16* K_base = K + (long long)b * k_sb + (long long)kv_h * k_sh;
  const nv_bfloat16* V_base = V + (long long)b * v_sb + (long long)kv_h * v_sh;

  // Prefetch tile 0 of K cooperatively across the WARPS_Q warps sharing dw.
  qwen_vae_sdpa_load_kv_coop<K_TILES, WARPS_Q>(
      sK_dw, K_base, k_ss, 0, N_kv, BK <= N_kv, d_warp_off, qw, lane);

  float accO[N_TILES][4];
#pragma unroll
  for (int t = 0; t < N_TILES; ++t) {
    accO[t][0] = 0.0f;
    accO[t][1] = 0.0f;
    accO[t][2] = 0.0f;
    accO[t][3] = 0.0f;
  }
  const float NEG_INF = __int_as_float(0xff800000);
  float m_row0 = NEG_INF;
  float m_row1 = NEG_INF;
  float l_row0 = 0.0f;
  float l_row1 = 0.0f;
  const int num_tiles = static_cast<int>((static_cast<long long>(N_kv) + BK - 1) / BK);
)cuda"
R"cuda(
  for (int tile = 0; tile < num_tiles; ++tile) {
    const int k_start = tile * BK;
    const bool full_tile = (static_cast<long long>(k_start) + BK <= N_kv);

    // Wait for K[tile] in sK (and for DOUBLE_BUF_KV, prior tile's PV reads from sV).
    ptx_cp_wait<0>();
    __syncthreads();

    if constexpr (DOUBLE_BUF_KV) {
      qwen_vae_sdpa_load_kv_coop<K_TILES, WARPS_Q>(
          sV_dw, V_base, v_ss, k_start, N_kv, full_tile, d_warp_off, qw, lane);
    }

    // Partial Q @ K[tile]^T over this warp's D_WARP slice -> s_acc[2][4] (16x16).
    {
      const int k_chunk = qwen_vae_sdpa_slot(
          ((lane >> 4) << 3) | (lane & 7), (lane >> 3) & 1);
      float s_acc[2][4] = {};
#pragma unroll
      for (int kt = 0; kt < K_TILES; ++kt) {
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, sK_dw + kt * 256 + k_chunk * 8);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
            b0, b1,
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3],
            b2, b3,
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      }

      sS[qw][dw][0][lane] = s_acc[0][0];
      sS[qw][dw][1][lane] = s_acc[0][1];
      sS[qw][dw][2][lane] = s_acc[0][2];
      sS[qw][dw][3][lane] = s_acc[0][3];
      sS[qw][dw][4][lane] = s_acc[1][0];
      sS[qw][dw][5][lane] = s_acc[1][1];
      sS[qw][dw][6][lane] = s_acc[1][2];
      sS[qw][dw][7][lane] = s_acc[1][3];
    }
    __syncthreads();

    // For single-buffered KV, overlap V[tile] cp.async with S reduction + softmax.
    if constexpr (!DOUBLE_BUF_KV) {
      qwen_vae_sdpa_load_kv_coop<K_TILES, WARPS_Q>(
          sV_dw, V_base, v_ss, k_start, N_kv, full_tile, d_warp_off, qw, lane);
    }

    // Reduce partial dot products across WARPS_D warps and run exact FP32 online softmax.
    unsigned int p_frag[4];
    {
      float sv[8];
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        if constexpr (WARPS_D == 2) {
          sv[j] = sS[qw][0][j][lane] + sS[qw][1][j][lane];
        } else {
          const float lo = sS[qw][0][j][lane] + sS[qw][1][j][lane];
          const float hi = sS[qw][2][j][lane] + sS[qw][3][j][lane];
          sv[j] = lo + hi;
        }
      }

      if (full_tile) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          sv[j] *= scale;
        }
      } else {
        const long long c0 = static_cast<long long>(k_start) + 2 * tid_in_grp;
        sv[0] = (c0 < N_kv) ? (sv[0] * scale) : NEG_INF;
        sv[1] = (c0 + 1 < N_kv) ? (sv[1] * scale) : NEG_INF;
        sv[2] = (c0 < N_kv) ? (sv[2] * scale) : NEG_INF;
        sv[3] = (c0 + 1 < N_kv) ? (sv[3] * scale) : NEG_INF;
        sv[4] = (c0 + 8 < N_kv) ? (sv[4] * scale) : NEG_INF;
        sv[5] = (c0 + 9 < N_kv) ? (sv[5] * scale) : NEG_INF;
        sv[6] = (c0 + 8 < N_kv) ? (sv[6] * scale) : NEG_INF;
        sv[7] = (c0 + 9 < N_kv) ? (sv[7] * scale) : NEG_INF;
      }

      float local_max0 = qwen_vae_sdpa_fmax_nan(
          qwen_vae_sdpa_fmax_nan(sv[0], sv[1]),
          qwen_vae_sdpa_fmax_nan(sv[4], sv[5]));
      float local_max1 = qwen_vae_sdpa_fmax_nan(
          qwen_vae_sdpa_fmax_nan(sv[2], sv[3]),
          qwen_vae_sdpa_fmax_nan(sv[6], sv[7]));
      local_max0 = qwen_vae_sdpa_fmax_nan(
          local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 1));
      local_max0 = qwen_vae_sdpa_fmax_nan(
          local_max0, __shfl_xor_sync(0xffffffffu, local_max0, 2));
      local_max1 = qwen_vae_sdpa_fmax_nan(
          local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 1));
      local_max1 = qwen_vae_sdpa_fmax_nan(
          local_max1, __shfl_xor_sync(0xffffffffu, local_max1, 2));

      const float new_m0 = qwen_vae_sdpa_fmax_nan(m_row0, local_max0);
      const float new_m1 = qwen_vae_sdpa_fmax_nan(m_row1, local_max1);
      const bool m0_nan = isnan(new_m0);
      const bool m1_nan = isnan(new_m1);
      const float alpha0 = m0_nan
          ? new_m0
          : ((m_row0 > NEG_INF && new_m0 > NEG_INF)
                 ? ((new_m0 == m_row0) ? 1.0f : expf(m_row0 - new_m0))
                 : 0.0f);
      const float alpha1 = m1_nan
          ? new_m1
          : ((m_row1 > NEG_INF && new_m1 > NEG_INF)
                 ? ((new_m1 == m_row1) ? 1.0f : expf(m_row1 - new_m1))
                 : 0.0f);
      m_row0 = new_m0;
      m_row1 = new_m1;

      sv[0] = (sv[0] > NEG_INF || m0_nan) ? expf(sv[0] - m_row0) : 0.0f;
      sv[1] = (sv[1] > NEG_INF || m0_nan) ? expf(sv[1] - m_row0) : 0.0f;
      sv[2] = (sv[2] > NEG_INF || m1_nan) ? expf(sv[2] - m_row1) : 0.0f;
      sv[3] = (sv[3] > NEG_INF || m1_nan) ? expf(sv[3] - m_row1) : 0.0f;
      sv[4] = (sv[4] > NEG_INF || m0_nan) ? expf(sv[4] - m_row0) : 0.0f;
      sv[5] = (sv[5] > NEG_INF || m0_nan) ? expf(sv[5] - m_row0) : 0.0f;
      sv[6] = (sv[6] > NEG_INF || m1_nan) ? expf(sv[6] - m_row1) : 0.0f;
      sv[7] = (sv[7] > NEG_INF || m1_nan) ? expf(sv[7] - m_row1) : 0.0f;

      p_frag[0] = qwen_vae_sdpa_pack_bf16x2(sv[0], sv[1]);
      p_frag[1] = qwen_vae_sdpa_pack_bf16x2(sv[2], sv[3]);
      p_frag[2] = qwen_vae_sdpa_pack_bf16x2(sv[4], sv[5]);
      p_frag[3] = qwen_vae_sdpa_pack_bf16x2(sv[6], sv[7]);

      float local_sum0 = (sv[0] + sv[1]) + (sv[4] + sv[5]);
      float local_sum1 = (sv[2] + sv[3]) + (sv[6] + sv[7]);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xffffffffu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xffffffffu, local_sum1, 2);

      if (__any_sync(0xffffffffu, alpha0 != 1.0f || alpha1 != 1.0f)) {
#pragma unroll
        for (int t = 0; t < N_TILES; ++t) {
          accO[t][0] *= alpha0;
          accO[t][1] *= alpha0;
          accO[t][2] *= alpha1;
          accO[t][3] *= alpha1;
        }
      }
      l_row0 = l_row0 * alpha0 + local_sum0;
      l_row1 = l_row1 * alpha1 + local_sum1;
    }

    // Wait for V[tile] in sV (and guarantee all warps finished reading sS).
    ptx_cp_wait<0>();
    __syncthreads();

    if constexpr (DOUBLE_BUF_KV) {
      if (tile + 1 < num_tiles) {
        const int next_start = (tile + 1) * BK;
        qwen_vae_sdpa_load_kv_coop<K_TILES, WARPS_Q>(
            sK_dw, K_base, k_ss, next_start, N_kv,
            static_cast<long long>(next_start) + BK <= N_kv,
            d_warp_off, qw, lane);
      }
    }

    // Accumulate P @ V[tile] into FP32 accO[N_TILES][4].
    {
      const int v_chunk = qwen_vae_sdpa_slot(lane & 15, (lane >> 4) & 1);
#pragma unroll
      for (int kt = 0; kt < K_TILES; ++kt) {
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4_trans(b0, b1, b2, b3, sV_dw + kt * 256 + v_chunk * 8);
        const int t0 = kt * 2;
        const int t1 = kt * 2 + 1;
        ptx_mma_m16n8k16_bf16_c_v(
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3],
            p_frag[0], p_frag[1], p_frag[2], p_frag[3],
            b0, b1,
            accO[t0][0], accO[t0][1], accO[t0][2], accO[t0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3],
            p_frag[0], p_frag[1], p_frag[2], p_frag[3],
            b2, b3,
            accO[t1][0], accO[t1][1], accO[t1][2], accO[t1][3]);
      }
    }

    if constexpr (!DOUBLE_BUF_KV) {
      if (tile + 1 < num_tiles) {
        __syncthreads();
        const int next_start = (tile + 1) * BK;
        qwen_vae_sdpa_load_kv_coop<K_TILES, WARPS_Q>(
            sK_dw, K_base, k_ss, next_start, N_kv,
            static_cast<long long>(next_start) + BK <= N_kv,
            d_warp_off, qw, lane);
      }
    }
  }

  // Normalize and store O[16, D_WARP] in BHSD or BSHD layout.
  const float inv_l0 = (l_row0 > 0.0f) ? (1.0f / l_row0) : __int_as_float(0x7fc00000);
  const float inv_l1 = (l_row1 > 0.0f) ? (1.0f / l_row1) : __int_as_float(0x7fc00000);
  const long long row0_abs = q_warp_start + group_id;
  const long long row1_abs = row0_abs + 8;

  nv_bfloat16* O_head;
  long long o_row_stride;
  if constexpr (!OUT_BSHD) {
    O_head = O + (((long long)b * H + h) * N_q) * HEAD_DIM + d_warp_off;
    o_row_stride = HEAD_DIM;
  } else {
    const long long HD = (long long)H * HEAD_DIM;
    O_head = O + (long long)b * N_q * HD + (long long)h * HEAD_DIM + d_warp_off;
    o_row_stride = HD;
  }

  if (row0_abs < N_q) {
    nv_bfloat16* dst0 = O_head + row0_abs * o_row_stride;
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
      *reinterpret_cast<unsigned int*>(&dst0[t * 8 + 2 * tid_in_grp]) =
          qwen_vae_sdpa_pack_bf16x2(accO[t][0] * inv_l0, accO[t][1] * inv_l0);
    }
  }
  if (row1_abs < N_q) {
    nv_bfloat16* dst1 = O_head + row1_abs * o_row_stride;
#pragma unroll
    for (int t = 0; t < N_TILES; ++t) {
      *reinterpret_cast<unsigned int*>(&dst1[t * 8 + 2 * tid_in_grp]) =
          qwen_vae_sdpa_pack_bf16x2(accO[t][2] * inv_l1, accO[t][3] * inv_l1);
    }
  }
}
)cuda"
