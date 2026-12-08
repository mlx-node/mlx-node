R"cuda(
// ============================================================================
// Hy4-Flash DFly2-B6 Fused CUDA Kernels
//   1. hy4_dfly2_mla_prep_q_kv_cuda    (q_a_norm + kv_a_norm + GPT-J RoPE -> bf16 qr, f16 blk_kv)
//   2. hy4_dfly2_mla_split_512_64      (N-lane batched Split-K BF16 TC MMA sharing KV across B queries)
//   3. hy4_dfly2_mla_reduce            (Split-K merge + local blk_kv + sink -> bf16 [N*B, H, 512])
//   4. hy4_dfly2_acorr_reduce_merge    (Split-K ctx merge + causal gated block attn -> bf16 [N, H, 512])
// ============================================================================

__device__ __forceinline__ int hy4_dfly2_swiz576(int row, int c8) {
  return row * 576 + ((c8 ^ (row & 7)) << 3);
}

__device__ __forceinline__ uint4 hy4_dfly2_f16x8_to_bf16x8(const uint4& hv) {
  const __half2* hp = reinterpret_cast<const __half2*>(&hv);
  const float2 f0 = __half22float2(hp[0]);
  const float2 f1 = __half22float2(hp[1]);
  const float2 f2 = __half22float2(hp[2]);
  const float2 f3 = __half22float2(hp[3]);
  uint4 out;
  out.x = hy4_pack_bf16x2(f0.x, f0.y);
  out.y = hy4_pack_bf16x2(f1.x, f1.y);
  out.z = hy4_pack_bf16x2(f2.x, f2.y);
  out.w = hy4_pack_bf16x2(f3.x, f3.y);
  return out;
}

// ----------------------------------------------------------------------------
// Kernel 1: hy4_dfly2_mla_prep_q_kv_cuda
//   q_a_kv:     bf16 [M, >= q_lora + kv_lora + rope_dim] (row stride = in_stride)
//   q_a_norm:   f32 [q_lora] (unused when !HAS_Q)
//   kv_a_norm:  f32 [kv_lora]
//   inv_freq:   f32 [half_rope]
//   rope_pos:   i64 [M]
//   out_qr:     bf16 [M, max(q_lora, 1)]
//   out_blk_kv: f16 [M, kv_lora + rope_dim]
// Grid: dim3(M, 1, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
template <bool HAS_Q>
__global__ __launch_bounds__(256, 4) void hy4_dfly2_mla_prep_q_kv_cuda(
    const nv_bfloat16* __restrict__ q_a_kv,
    const float* __restrict__ q_a_norm,
    const float* __restrict__ kv_a_norm,
    const float* __restrict__ inv_freq,
    const long long* __restrict__ rope_pos,
    nv_bfloat16* __restrict__ out_qr,
    __half* __restrict__ out_blk_kv,
    int M,
    int q_lora,
    int kv_lora,
    int half_rope,
    long long in_stride,
    float norm_eps) {
  const int m = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (m >= M) {
    return;
  }

  const int rope_dim = half_rope * 2;
  const int kv_row = kv_lora + rope_dim;
  const nv_bfloat16* row_src = q_a_kv + static_cast<size_t>(m) * static_cast<size_t>(in_stride);
  const nv_bfloat16* kv_src = row_src + q_lora;

  __shared__ float s_red[16];

  float sq_q = 0.0f;
  (void)sq_q;
  if constexpr (HAS_Q) {
    for (int j = tid; j < q_lora; j += 256) {
      const float v = __bfloat162float(row_src[j]);
      sq_q = fmaf(v, v, sq_q);
    }
    sq_q = hy4_warp_sum(sq_q);
  }

  float sq_kv = 0.0f;
  for (int j = tid; j < kv_lora; j += 256) {
    const float v = __bfloat162float(kv_src[j]);
    sq_kv = fmaf(v, v, sq_kv);
  }
  sq_kv = hy4_warp_sum(sq_kv);

  if (lane == 0) {
    s_red[warp] = sq_kv;
    if constexpr (HAS_Q) {
      s_red[8 + warp] = sq_q;
    }
  }
  __syncthreads();

  float tot_kv = 0.0f;
  float tot_q = 0.0f;
  (void)tot_q;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    tot_kv += s_red[w];
    if constexpr (HAS_Q) {
      tot_q += s_red[8 + w];
    }
  }

  if constexpr (HAS_Q) {
    const float rs_q = rsqrtf(tot_q / static_cast<float>(q_lora) + norm_eps);
    nv_bfloat16* q_dst = out_qr + static_cast<size_t>(m) * static_cast<size_t>(q_lora);
    for (int j = tid; j < q_lora; j += 256) {
      const float v = __bfloat162float(row_src[j]) * rs_q * q_a_norm[j];
      q_dst[j] = __float2bfloat16(v);
    }
  } else {
    if (tid == 0) {
      out_qr[m] = __float2bfloat16(0.0f);
    }
  }

  __half* kv_dst = out_blk_kv + static_cast<size_t>(m) * static_cast<size_t>(kv_row);
  const float rs_kv = rsqrtf(tot_kv / static_cast<float>(kv_lora) + norm_eps);
  for (int j = tid; j < kv_lora; j += 256) {
    const float v = __bfloat162float(kv_src[j]) * rs_kv * kv_a_norm[j];
    kv_dst[j] = __float2half(v);
  }

  const float pos_f = static_cast<float>(rope_pos[m]);
  for (int p = tid; p < half_rope; p += 256) {
    float s_v, c_v;
    sincosf(pos_f * inv_freq[p], &s_v, &c_v);
    const float x0 = __bfloat162float(kv_src[kv_lora + 2 * p]);
    const float x1 = __bfloat162float(kv_src[kv_lora + 2 * p + 1]);
    kv_dst[kv_lora + 2 * p] = __float2half(x0 * c_v - x1 * s_v);
    kv_dst[kv_lora + 2 * p + 1] = __float2half(x0 * s_v + x1 * c_v);
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2a: hy4_dfly2_mla_split_512_64
//   Batched N-lane Split-K BF16 TC MMA over target KV (D_v=512, D_qk=576).
//   Each CTA handles 8 heads and ALL B queries (1 <= B <= 8, packed as
//   NUM_PAIRS = (B + 1) / 2 pairs into m16n8k16 M=16 rows) for lane j,
//   loading each BK=16 KV tile from global memory ONCE for all B queries.
//   Writes unnormalized (partial_o, partial_m, partial_l) for hy4_dfly2_mla_reduce.
// Grid: dim3(num_splits, (H + 7) / 8, N), Block: dim3(32, 8, 1)
// ----------------------------------------------------------------------------
template <bool SPLIT_KV, int NUM_PAIRS>
__global__ __launch_bounds__(256, (NUM_PAIRS == 1) ? 2 : 1) void hy4_dfly2_mla_split_512_64(
    const nv_bfloat16* __restrict__ q,
    const __half* __restrict__ kv_buf,
    const __half* __restrict__ k1_buf,
    const int* __restrict__ idx,
    float* __restrict__ partial_o,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    int N,
    int B,
    int H,
    int cap,
    int kmax,
    float scale,
    int num_splits) {
  (void)k1_buf;
  constexpr int D_V = 512;
  constexpr int D_QK = 576;
  constexpr int BK = 16;
  constexpr bool PRELOAD_Q = (NUM_PAIRS <= 3);

  const int split = static_cast<int>(blockIdx.x);
  const int h_base = static_cast<int>(blockIdx.y) * 8;
  const int lane_j = static_cast<int>(blockIdx.z);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  if (lane_j >= N || h_base >= H) {
    return;
  }

  const int group_id = lane >> 2;
  const int tid_in_grp = lane & 3;
  const int row0 = group_id;
  const int row1 = group_id + 8;
  const int h = h_base + group_id;

  const nv_bfloat16* q_ptr0[NUM_PAIRS];
  const nv_bfloat16* q_ptr1[NUM_PAIRS];
#pragma unroll
  for (int p = 0; p < NUM_PAIRS; ++p) {
    const int b0 = p * 2;
    const int b1 = b0 + 1;
    const size_t m0 = static_cast<size_t>(lane_j) * static_cast<size_t>(B) + static_cast<size_t>(b0);
    const size_t m1 = m0 + 1u;
    q_ptr0[p] = (h < H && b0 < B)
        ? (q + (m0 * static_cast<size_t>(H) + static_cast<size_t>(h)) * D_QK)
        : nullptr;
    q_ptr1[p] = (h < H && b1 < B)
        ? (q + (m1 * static_cast<size_t>(H) + static_cast<size_t>(h)) * D_QK)
        : nullptr;
  }

  unsigned int q_reg_all[PRELOAD_Q ? NUM_PAIRS : 1][5][4];
  (void)q_reg_all;
  if constexpr (PRELOAD_Q) {
#pragma unroll
    for (int p = 0; p < NUM_PAIRS; ++p) {
      const nv_bfloat16* qp0 = q_ptr0[p];
      const nv_bfloat16* qp1 = q_ptr1[p];
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int k = warp * 64 + kt * 16;
        q_reg_all[p][kt][0] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][kt][2] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 8 + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][kt][1] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][kt][3] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 8 + 2 * tid_in_grp)) : 0u;
      }
      if (warp < 4) {
        const int k = 512 + warp * 16;
        q_reg_all[p][4][0] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][4][2] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 8 + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][4][1] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 2 * tid_in_grp)) : 0u;
        q_reg_all[p][4][3] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 8 + 2 * tid_in_grp)) : 0u;
      } else {
        q_reg_all[p][4][0] = 0u;
        q_reg_all[p][4][1] = 0u;
        q_reg_all[p][4][2] = 0u;
        q_reg_all[p][4][3] = 0u;
      }
    }
  }

  __shared__ __align__(128) nv_bfloat16 sK[2][BK * D_QK];
  __shared__ __align__(16) float sS[8][16][BK];
  __shared__ int s_phys[3][BK];
  __shared__ int s_any_valid[3];

  const int n_tiles = (kmax + BK - 1) / BK;
  const int tiles_per_split = (n_tiles + num_splits - 1) / num_splits;
  const int tile_start = split * tiles_per_split;
  const int tile_end = min(tile_start + tiles_per_split, n_tiles);
  const int* idx_row = idx + static_cast<size_t>(lane_j) * static_cast<size_t>(kmax);
  const float scale_log2e = scale * 1.4426950408889634f;

  float accO[NUM_PAIRS][8][4];
  float m_row0[NUM_PAIRS];
  float m_row1[NUM_PAIRS];
  float l_row0[NUM_PAIRS];
  float l_row1[NUM_PAIRS];
#pragma unroll
  for (int p = 0; p < NUM_PAIRS; ++p) {
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      accO[p][nt][0] = 0.0f;
      accO[p][nt][1] = 0.0f;
      accO[p][nt][2] = 0.0f;
      accO[p][nt][3] = 0.0f;
    }
    m_row0[p] = -1e30f;
    m_row1[p] = -1e30f;
    l_row0[p] = 0.0f;
    l_row1[p] = 0.0f;
  }

  const int k_ld_r0 = ((lane >> 4) * 8) + (lane & 7);
  const int k_ld_c8_base = (lane >> 3) & 1;
  const int v_ld_r0 = lane & 15;
  const int v_ld_c8_base = warp * 8 + ((lane >> 4) & 1);

  int pbuf = 0;
  int npbuf = 1;
  if (tile_start < tile_end) {
    if (warp == 0) {
      const int item = tile_start * BK + lane;
      int phys = -1;
      if (lane < BK && item < kmax) {
        const int kp = idx_row[item];
        if (kp >= 0 && kp < cap) phys = kp;
      }
      if (lane < BK) s_phys[0][lane] = phys;
      const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, (lane < BK) && (phys >= 0));
      if (lane == 0) s_any_valid[0] = (vmask != 0u) ? 1 : 0;
    }
    __syncthreads();
  }

  for (int ti = tile_start; ti < tile_end; ++ti) {
    const int buf = (ti - tile_start) & 1;

    if (s_any_valid[pbuf] == 0) {
      if (ti + 1 < tile_end && warp == 0) {
        const int item = (ti + 1) * BK + lane;
        int phys = -1;
        if (lane < BK && item < kmax) {
          const int kp = idx_row[item];
          if (kp >= 0 && kp < cap) phys = kp;
        }
        if (lane < BK) s_phys[npbuf][lane] = phys;
        const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, (lane < BK) && (phys >= 0));
        if (lane == 0) s_any_valid[npbuf] = (vmask != 0u) ? 1 : 0;
      }
      __syncthreads();
      pbuf = npbuf;
      npbuf = (npbuf == 2) ? 0 : (npbuf + 1);
      continue;
    }

    for (int i = tid; i < BK * 72; i += 256) {
      const int r = i / 72;
      const int c8 = i - r * 72;
      const int phys = s_phys[pbuf][r];
      uint4 bfv = make_uint4(0u, 0u, 0u, 0u);
      if (phys >= 0) {
        uint4 hv;
        if constexpr (SPLIT_KV) {
          constexpr size_t HALF_QK = 288u;
          const __half* src_ptr = (c8 < 36)
              ? (kv_buf + static_cast<size_t>(phys) * HALF_QK + c8 * 8)
              : (k1_buf + static_cast<size_t>(phys) * HALF_QK + (c8 - 36) * 8);
          hv = __ldg(reinterpret_cast<const uint4*>(src_ptr));
        } else {
          hv = __ldg(reinterpret_cast<const uint4*>(
              kv_buf + static_cast<size_t>(phys) * D_QK + c8 * 8));
        }
        bfv = hy4_dfly2_f16x8_to_bf16x8(hv);
      }
      *reinterpret_cast<uint4*>(&sK[buf][hy4_dfly2_swiz576(r, c8)]) = bfv;
    }
    __syncthreads();
)cuda"
R"cuda(
    if (ti + 1 < tile_end && warp == 0) {
      const int item = (ti + 1) * BK + lane;
      int phys = -1;
      if (lane < BK && item < kmax) {
        const int kp = idx_row[item];
        if (kp >= 0 && kp < cap) phys = kp;
      }
      if (lane < BK) s_phys[npbuf][lane] = phys;
      const unsigned int vmask = __ballot_sync(0xFFFFFFFFu, (lane < BK) && (phys >= 0));
      if (lane == 0) s_any_valid[npbuf] = (vmask != 0u) ? 1 : 0;
    }

    const bool v00 = (s_phys[pbuf][2 * tid_in_grp] >= 0);
    const bool v01 = (s_phys[pbuf][2 * tid_in_grp + 1] >= 0);
    const bool v02 = (s_phys[pbuf][8 + 2 * tid_in_grp] >= 0);
    const bool v03 = (s_phys[pbuf][8 + 2 * tid_in_grp + 1] >= 0);

#pragma unroll
    for (int p = 0; p < NUM_PAIRS; ++p) {
      if (p > 0) {
        __syncthreads();
      }
      unsigned int q_cur[5][4];
      if constexpr (PRELOAD_Q) {
#pragma unroll
        for (int kt = 0; kt < 5; ++kt) {
          q_cur[kt][0] = q_reg_all[p][kt][0];
          q_cur[kt][1] = q_reg_all[p][kt][1];
          q_cur[kt][2] = q_reg_all[p][kt][2];
          q_cur[kt][3] = q_reg_all[p][kt][3];
        }
      } else {
        const nv_bfloat16* qp0 = q_ptr0[p];
        const nv_bfloat16* qp1 = q_ptr1[p];
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
          const int k = warp * 64 + kt * 16;
          q_cur[kt][0] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 2 * tid_in_grp)) : 0u;
          q_cur[kt][2] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 8 + 2 * tid_in_grp)) : 0u;
          q_cur[kt][1] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 2 * tid_in_grp)) : 0u;
          q_cur[kt][3] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 8 + 2 * tid_in_grp)) : 0u;
        }
        if (warp < 4) {
          const int k = 512 + warp * 16;
          q_cur[4][0] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 2 * tid_in_grp)) : 0u;
          q_cur[4][2] = qp0 ? __ldg(reinterpret_cast<const unsigned int*>(qp0 + k + 8 + 2 * tid_in_grp)) : 0u;
          q_cur[4][1] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 2 * tid_in_grp)) : 0u;
          q_cur[4][3] = qp1 ? __ldg(reinterpret_cast<const unsigned int*>(qp1 + k + 8 + 2 * tid_in_grp)) : 0u;
        } else {
          q_cur[4][0] = 0u;
          q_cur[4][1] = 0u;
          q_cur[4][2] = 0u;
          q_cur[4][3] = 0u;
        }
      }

      float s_acc[2][4] = {};
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        const int c8 = warp * 8 + kt * 2 + k_ld_c8_base;
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[buf][hy4_dfly2_swiz576(k_ld_r0, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_cur[kt][0], q_cur[kt][1], q_cur[kt][2], q_cur[kt][3],
            b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_cur[kt][0], q_cur[kt][1], q_cur[kt][2], q_cur[kt][3],
            b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      }
      if (warp < 4) {
        const int c8 = 64 + warp * 2 + k_ld_c8_base;
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[buf][hy4_dfly2_swiz576(k_ld_r0, c8)]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3],
            q_cur[4][0], q_cur[4][1], q_cur[4][2], q_cur[4][3],
            b0, b1, s_acc[0][0], s_acc[0][1], s_acc[0][2], s_acc[0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3],
            q_cur[4][0], q_cur[4][1], q_cur[4][2], q_cur[4][3],
            b2, b3, s_acc[1][0], s_acc[1][1], s_acc[1][2], s_acc[1][3]);
      }

#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c0 = nt * 8 + 2 * tid_in_grp;
        sS[warp][row0][c0] = s_acc[nt][0];
        sS[warp][row0][c0 + 1] = s_acc[nt][1];
        sS[warp][row1][c0] = s_acc[nt][2];
        sS[warp][row1][c0 + 1] = s_acc[nt][3];
      }
      __syncthreads();

      float local_max0 = -3.4028234663852886e38f;
      float local_max1 = -3.4028234663852886e38f;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c0 = nt * 8 + 2 * tid_in_grp;
        const int c1 = c0 + 1;
        const bool v0 = (nt == 0) ? v00 : v02;
        const bool v1 = (nt == 0) ? v01 : v03;
        float r00 = 0.0f, r01 = 0.0f, r10 = 0.0f, r11 = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
          r00 += sS[w][row0][c0];
          r01 += sS[w][row0][c1];
          r10 += sS[w][row1][c0];
          r11 += sS[w][row1][c1];
        }
        s_acc[nt][0] = v0 ? (r00 * scale_log2e) : -1e30f;
        s_acc[nt][1] = v1 ? (r01 * scale_log2e) : -1e30f;
        s_acc[nt][2] = v0 ? (r10 * scale_log2e) : -1e30f;
        s_acc[nt][3] = v1 ? (r11 * scale_log2e) : -1e30f;
        if (v0) {
          local_max0 = fmaxf(local_max0, s_acc[nt][0]);
          local_max1 = fmaxf(local_max1, s_acc[nt][2]);
        }
        if (v1) {
          local_max0 = fmaxf(local_max0, s_acc[nt][1]);
          local_max1 = fmaxf(local_max1, s_acc[nt][3]);
        }
      }
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 1));
      local_max0 = fmaxf(local_max0, __shfl_xor_sync(0xFFFFFFFFu, local_max0, 2));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 1));
      local_max1 = fmaxf(local_max1, __shfl_xor_sync(0xFFFFFFFFu, local_max1, 2));

      const float new_m0 = (l_row0[p] == 0.0f) ? local_max0 : fmaxf(m_row0[p], local_max0);
      const float new_m1 = (l_row1[p] == 0.0f) ? local_max1 : fmaxf(m_row1[p], local_max1);
      const float alpha0 = (l_row0[p] == 0.0f) ? 0.0f : ptx_ex2_approx_ftz(m_row0[p] - new_m0);
      const float alpha1 = (l_row1[p] == 0.0f) ? 0.0f : ptx_ex2_approx_ftz(m_row1[p] - new_m1);

      const float p00 = v00 ? ptx_ex2_approx_ftz(s_acc[0][0] - new_m0) : 0.0f;
      const float p01 = v01 ? ptx_ex2_approx_ftz(s_acc[0][1] - new_m0) : 0.0f;
      const float p10 = v00 ? ptx_ex2_approx_ftz(s_acc[0][2] - new_m1) : 0.0f;
      const float p11 = v01 ? ptx_ex2_approx_ftz(s_acc[0][3] - new_m1) : 0.0f;
      const float p02 = v02 ? ptx_ex2_approx_ftz(s_acc[1][0] - new_m0) : 0.0f;
      const float p03 = v03 ? ptx_ex2_approx_ftz(s_acc[1][1] - new_m0) : 0.0f;
      const float p12 = v02 ? ptx_ex2_approx_ftz(s_acc[1][2] - new_m1) : 0.0f;
      const float p13 = v03 ? ptx_ex2_approx_ftz(s_acc[1][3] - new_m1) : 0.0f;

      float local_sum0 = (p00 + p01) + (p02 + p03);
      float local_sum1 = (p10 + p11) + (p12 + p13);
      local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 1);
      local_sum0 += __shfl_xor_sync(0xFFFFFFFFu, local_sum0, 2);
      local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 1);
      local_sum1 += __shfl_xor_sync(0xFFFFFFFFu, local_sum1, 2);

      const unsigned int pf0 = hy4_pack_bf16x2(p00, p01);
      const unsigned int pf1 = hy4_pack_bf16x2(p10, p11);
      const unsigned int pf2 = hy4_pack_bf16x2(p02, p03);
      const unsigned int pf3 = hy4_pack_bf16x2(p12, p13);

#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
        accO[p][nt][0] *= alpha0;
        accO[p][nt][1] *= alpha0;
        accO[p][nt][2] *= alpha1;
        accO[p][nt][3] *= alpha1;
      }
      l_row0[p] = l_row0[p] * alpha0 + local_sum0;
      l_row1[p] = l_row1[p] * alpha1 + local_sum1;
      m_row0[p] = new_m0;
      m_row1[p] = new_m1;

#pragma unroll
      for (int dt = 0; dt < 4; ++dt) {
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sK[buf][hy4_dfly2_swiz576(v_ld_r0, v_ld_c8_base + dt * 2)]);
        const int nt0 = dt * 2;
        const int nt1 = dt * 2 + 1;
        ptx_mma_m16n8k16_bf16_c_v(
            accO[p][nt0][0], accO[p][nt0][1], accO[p][nt0][2], accO[p][nt0][3],
            pf0, pf1, pf2, pf3, b0, b1,
            accO[p][nt0][0], accO[p][nt0][1], accO[p][nt0][2], accO[p][nt0][3]);
        ptx_mma_m16n8k16_bf16_c_v(
            accO[p][nt1][0], accO[p][nt1][1], accO[p][nt1][2], accO[p][nt1][3],
            pf0, pf1, pf2, pf3, b2, b3,
            accO[p][nt1][0], accO[p][nt1][1], accO[p][nt1][2], accO[p][nt1][3]);
      }
    }

    pbuf = npbuf;
    npbuf = (npbuf == 2) ? 0 : (npbuf + 1);
  }

  if (h < H) {
#pragma unroll
    for (int p = 0; p < NUM_PAIRS; ++p) {
      const int b0 = p * 2;
      const int b1 = b0 + 1;
      if (b0 < B) {
        const size_t m0 = static_cast<size_t>(lane_j) * static_cast<size_t>(B) + static_cast<size_t>(b0);
        const size_t base0 = ((m0 * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                              static_cast<size_t>(num_splits) + static_cast<size_t>(split));
        if (warp == 0 && tid_in_grp == 0) {
          partial_m[base0] = (l_row0[p] > 0.0f) ? (m_row0[p] * 0.6931471805599453f) : -1e30f;
          partial_l[base0] = l_row0[p];
        }
        float* dst0 = partial_o + base0 * D_V + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          *reinterpret_cast<float2*>(dst0 + nt * 8 + 2 * tid_in_grp) =
              make_float2(accO[p][nt][0], accO[p][nt][1]);
        }
      }
      if (b1 < B) {
        const size_t m1 = static_cast<size_t>(lane_j) * static_cast<size_t>(B) + static_cast<size_t>(b1);
        const size_t base1 = ((m1 * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                              static_cast<size_t>(num_splits) + static_cast<size_t>(split));
        if (warp == 0 && tid_in_grp == 0) {
          partial_m[base1] = (l_row1[p] > 0.0f) ? (m_row1[p] * 0.6931471805599453f) : -1e30f;
          partial_l[base1] = l_row1[p];
        }
        float* dst1 = partial_o + base1 * D_V + warp * 64;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
          *reinterpret_cast<float2*>(dst1 + nt * 8 + 2 * tid_in_grp) =
              make_float2(accO[p][nt][2], accO[p][nt][3]);
        }
      }
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2b: hy4_dfly2_mla_reduce
//   Fuses Split-K target partials (num_splits >= 0; 0 means empty target KV)
//   + local block KV rows blk_kv[j*B .. j*B + blk_valid] + per-head sink[h]
//   -> bf16 out[N*B, H, 512].
// Grid: dim3(H, M, 1) where M = N * B, Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void hy4_dfly2_mla_reduce(
    const nv_bfloat16* __restrict__ q,
    const __half* __restrict__ blk_kv,
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ sinks,
    nv_bfloat16* __restrict__ out,
    int M,
    int B,
    int H,
    int num_splits,
    int causal_block,
    float scale) {
  constexpr int D_V = 512;
  constexpr int D_QK = 576;

  const int h = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (m >= M || h >= H) {
    return;
  }

  const int j = m / B;
  const int b = m - j * B;
  const int blk_valid = (causal_block != 0) ? (b + 1) : B;

  const size_t mh = static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const nv_bfloat16* q_row = q + mh * D_QK;
  const float2 q_v2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_row)[tid]);
  const float2 q_r2 = (tid < 32)
      ? __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_row + D_V)[tid])
      : make_float2(0.0f, 0.0f);

  float2 bv[8];
  __shared__ float s_dots[8][8];
  const size_t lane_blk_base = static_cast<size_t>(j) * static_cast<size_t>(B);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < blk_valid) {
      const __half* bk_row = blk_kv + (lane_blk_base + static_cast<size_t>(k)) * D_QK;
      const float2 v2 = __half22float2(reinterpret_cast<const __half2*>(bk_row)[tid]);
      bv[k] = v2;
      float dp = fmaf(q_v2.x, v2.x, q_v2.y * v2.y);
      if (tid < 32) {
        const float2 r2 = __half22float2(reinterpret_cast<const __half2*>(bk_row + D_V)[tid]);
        dp = fmaf(q_r2.x, r2.x, fmaf(q_r2.y, r2.y, dp));
      }
      dp = hy4_warp_sum(dp);
      if (lane == 0) {
        s_dots[k][warp] = dp;
      }
    } else {
      bv[k] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  float blk_score[8];
  float g_max = -1e30f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < blk_valid) {
      const float dot_k =
          ((s_dots[k][0] + s_dots[k][1]) + (s_dots[k][2] + s_dots[k][3])) +
          ((s_dots[k][4] + s_dots[k][5]) + (s_dots[k][6] + s_dots[k][7]));
      const float sc = dot_k * scale;
      blk_score[k] = sc;
      g_max = (k == 0) ? sc : fmaxf(g_max, sc);
    } else {
      blk_score[k] = -1e30f;
    }
  }

  const size_t sp_base = mh * static_cast<size_t>(num_splits);
  for (int s = 0; s < num_splits; ++s) {
    if (partial_l[sp_base + s] > 0.0f) {
      g_max = fmaxf(g_max, partial_m[sp_base + s]);
    }
  }

  const float sink_h = sinks[h];
  const float m_final = fmaxf(fmaxf(g_max, sink_h), -1e30f);

  __shared__ float s_w[32];
  if (num_splits > 0) {
    if (num_splits <= 32 && tid < num_splits) {
      const float ls = partial_l[sp_base + tid];
      s_w[tid] = (ls > 0.0f) ? expf(partial_m[sp_base + tid] - m_final) : 0.0f;
    }
    __syncthreads();
  }

  float total_l = expf(sink_h - m_final);
  float blk_w[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < blk_valid) {
      const float wk = expf(blk_score[k] - m_final);
      blk_w[k] = wk;
      total_l += wk;
    } else {
      blk_w[k] = 0.0f;
    }
  }
  for (int s = 0; s < num_splits; ++s) {
    const float ls = partial_l[sp_base + s];
    if (ls > 0.0f) {
      const float w = (num_splits <= 32) ? s_w[s] : expf(partial_m[sp_base + s] - m_final);
      total_l = fmaf(ls, w, total_l);
    }
  }
  const float inv_den = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;

  float a0 = 0.0f;
  float a1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < blk_valid) {
      a0 = fmaf(blk_w[k], bv[k].x, a0);
      a1 = fmaf(blk_w[k], bv[k].y, a1);
    }
  }
  for (int s = 0; s < num_splits; ++s) {
    const float w = (num_splits <= 32)
        ? s_w[s]
        : ((partial_l[sp_base + s] > 0.0f) ? expf(partial_m[sp_base + s] - m_final) : 0.0f);
    if (w > 0.0f) {
      const float2 ov = reinterpret_cast<const float2*>(
          partial_o + (sp_base + s) * D_V)[tid];
      a0 = fmaf(w, ov.x, a0);
      a1 = fmaf(w, ov.y, a1);
    }
  }

  reinterpret_cast<unsigned int*>(out + mh * D_V)[tid] =
      hy4_pack_bf16x2(a0 * inv_den, a1 * inv_den);
}

// ----------------------------------------------------------------------------
// Kernel 3: hy4_dfly2_acorr_reduce_merge
//   Reduces Split-K target L41 context partials with ctx_sink[h] -> o_ctx,
//   computes causal block attention over blk_kv[n, 0..s_len, 576] with
//   rel_bias[h, 0..s_len] and blk_sink[h] -> o_blk,
//   applies tanh(gate_lin[n, h] + gate_bias[h]) gate,
//   writes bf16(o_ctx + g * o_blk) -> out[N, H, 512].
// Grid: dim3(H, N, 1), Block: dim3(256, 1, 1)
// ----------------------------------------------------------------------------
__global__ __launch_bounds__(256, 4) void hy4_dfly2_acorr_reduce_merge(
    const nv_bfloat16* __restrict__ q,
    const __half* __restrict__ blk_kv,
    const nv_bfloat16* __restrict__ gate_lin,
    const float* __restrict__ gate_bias,
    const float* __restrict__ rel_bias,
    const float* __restrict__ ctx_sink,
    const float* __restrict__ blk_sink,
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    nv_bfloat16* __restrict__ out,
    int N,
    int H,
    int s_len,
    int num_splits,
    float scale) {
  constexpr int D_V = 512;
  constexpr int D_QK = 576;

  const int h = static_cast<int>(blockIdx.x);
  const int n = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  if (n >= N || h >= H) {
    return;
  }

  const size_t nh = static_cast<size_t>(n) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const nv_bfloat16* q_row = q + nh * D_QK;
  const float2 q_v2 = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_row)[tid]);
  const float2 q_r2 = (tid < 32)
      ? __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(q_row + D_V)[tid])
      : make_float2(0.0f, 0.0f);

  float2 bv[8];
  __shared__ float s_dots[8][8];
  const size_t blk_lane_base = static_cast<size_t>(n) * static_cast<size_t>(s_len);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < s_len) {
      const __half* bk_row = blk_kv + (blk_lane_base + static_cast<size_t>(k)) * D_QK;
      const float2 v2 = __half22float2(reinterpret_cast<const __half2*>(bk_row)[tid]);
      bv[k] = v2;
      float dp = fmaf(q_v2.x, v2.x, q_v2.y * v2.y);
      if (tid < 32) {
        const float2 r2 = __half22float2(reinterpret_cast<const __half2*>(bk_row + D_V)[tid]);
        dp = fmaf(q_r2.x, r2.x, fmaf(q_r2.y, r2.y, dp));
      }
      dp = hy4_warp_sum(dp);
      if (lane == 0) {
        s_dots[k][warp] = dp;
      }
    } else {
      bv[k] = make_float2(0.0f, 0.0f);
    }
  }
  __syncthreads();

  const float bsink = blk_sink[h];
  const float* rel_row = rel_bias + static_cast<size_t>(h) * static_cast<size_t>(s_len);
  float logits[8];
  float m_blk = bsink;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < s_len) {
      const float dot_k =
          ((s_dots[k][0] + s_dots[k][1]) + (s_dots[k][2] + s_dots[k][3])) +
          ((s_dots[k][4] + s_dots[k][5]) + (s_dots[k][6] + s_dots[k][7]));
      const float sc = fmaf(dot_k, scale, rel_row[k]);
      logits[k] = sc;
      m_blk = fmaxf(m_blk, sc);
    } else {
      logits[k] = -1e30f;
    }
  }

  float exps[8];
  float den_blk = expf(bsink - m_blk);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < s_len) {
      const float e = expf(logits[k] - m_blk);
      exps[k] = e;
      den_blk += e;
    } else {
      exps[k] = 0.0f;
    }
  }
  const float inv_den_blk = (den_blk > 0.0f) ? (1.0f / den_blk) : 0.0f;

  float blk_o0 = 0.0f;
  float blk_o1 = 0.0f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (k < s_len) {
      const float p = exps[k] * inv_den_blk;
      blk_o0 = fmaf(p, bv[k].x, blk_o0);
      blk_o1 = fmaf(p, bv[k].y, blk_o1);
    }
  }

  const float g_val = tanhf(__bfloat162float(gate_lin[nh]) + gate_bias[h]);

  float ctx_o0 = 0.0f;
  float ctx_o1 = 0.0f;
  if (num_splits > 0) {
    const size_t sp_base = nh * static_cast<size_t>(num_splits);
    float g_max = -1e30f;
    bool any_ctx = false;
    for (int s = 0; s < num_splits; ++s) {
      if (partial_l[sp_base + s] > 0.0f) {
        const float ms = partial_m[sp_base + s];
        g_max = any_ctx ? fmaxf(g_max, ms) : ms;
        any_ctx = true;
      }
    }
    const float csink = any_ctx ? ctx_sink[h] : 0.0f;
    const float m_ctx = any_ctx ? fmaxf(fmaxf(g_max, csink), -1e30f) : 0.0f;

    __shared__ float s_w[32];
    if (num_splits <= 32 && tid < num_splits) {
      const float ls = partial_l[sp_base + tid];
      s_w[tid] = (any_ctx && ls > 0.0f) ? expf(partial_m[sp_base + tid] - m_ctx) : 0.0f;
    }
    __syncthreads();

    if (any_ctx) {
      float total_l = expf(csink - m_ctx);
      for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[sp_base + s];
        if (ls > 0.0f) {
          const float w = (num_splits <= 32) ? s_w[s] : expf(partial_m[sp_base + s] - m_ctx);
          total_l = fmaf(ls, w, total_l);
        }
      }
      const float inv_den_ctx = (total_l > 0.0f) ? (1.0f / total_l) : 0.0f;
      float c0 = 0.0f;
      float c1 = 0.0f;
      for (int s = 0; s < num_splits; ++s) {
        const float w = (num_splits <= 32)
            ? s_w[s]
            : ((partial_l[sp_base + s] > 0.0f) ? expf(partial_m[sp_base + s] - m_ctx) : 0.0f);
        if (w > 0.0f) {
          const float2 ov = reinterpret_cast<const float2*>(
              partial_o + (sp_base + s) * D_V)[tid];
          c0 = fmaf(w, ov.x, c0);
          c1 = fmaf(w, ov.y, c1);
        }
      }
      ctx_o0 = c0 * inv_den_ctx;
      ctx_o1 = c1 * inv_den_ctx;
    }
  }

  const float out0 = fmaf(g_val, blk_o0, ctx_o0);
  const float out1 = fmaf(g_val, blk_o1, ctx_o1);
  reinterpret_cast<unsigned int*>(out + nh * D_V)[tid] = hy4_pack_bf16x2(out0, out1);
}
)cuda"
