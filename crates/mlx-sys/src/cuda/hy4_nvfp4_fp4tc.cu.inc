R"cuda(
// ============================================================================
// Hy4 Blackwell (sm_120a / sm_121a) Native m16n8k64 FP4xFP4 Dense Kernels
//   Requires ptx_helpers.cu.inc and hy4_fp4_helpers.cu.inc prepended.
//   1. hy4_nvfp4_quant_bf16_rowwise:
//        Dynamic per-row BF16 [M, K] -> NVFP4 (xq [M, K/8] u32, xs [M, K/16] u8,
//        x_inv_g [M] f32). True 1-pass in registers for K <= 4096, L1-cached
//        2-pass for K > 4096 (HW cvt.rn.satfinite.e2m1x2.f32 on Blackwell).
//   2. hy4_nvfp4_fp4tc_gemm<BM, BN, SPLIT_K>:
//        Native m16n8k64 FP4xFP4 2-stage BK=256 (128B/row coalesced weights,
//        16B/row cp.async.cg scales, 4 K64 substeps/stage, XOR-swizzled SMEM)
//        dense GEMM with fused per-row x_inv_g * outer_scale / seg_scales epilogue.
//        Handles any K % 64 == 0 safely (zero-filling OOB tail substeps).
//        - <32, 64, false/true>: 4 warps (128 thr), 27.4 KB static SMEM (3 CTAs/SM)
//        - <128, 128, false>:    8 warps (256 thr), 72 KB dynamic SMEM (prefill)
//   3. hy4_fp4tc_splitk_reduce_bf16:
//        Split-K FP32 -> BF16 reduction applying x_inv_g[m] * outer/seg scale.
//   4. hy4_nvfp4_fp4tc_swiglu<BM, SPLIT_K>:
//        Native m16n8k64 FP4xFP4 2-stage BK=256 fused stacked gate_up + SwiGLU.
//        - <32, false/true>:  4 warps (128 thr), BN_OUT=32, 27.1 KB static SMEM (3 CTAs/SM)
//        - <128, false>:      8 warps (256 thr), BN_OUT=64, 72 KB dynamic SMEM (prefill)
//   5. hy4_fp4tc_splitk_reduce_swiglu_bf16:
//        Split-K FP32 (gate, up) -> BF16 SwiGLU reduction.
//   6. hy4_nvfp4_fp4tc_bk512_gemm<M_ITERS> & hy4_nvfp4_fp4tc_bk512_swiglu<M_ITERS>:
//        8-warp BK=512 m16n8k64 FP4xFP4 kernels for M = 17..32 (M_ITERS=2,
//        BN=16 GEMM / BN_OUT=8 SwiGLU, 9.2-9.4 KB SMEM, 0 X-SMEM, 0 split-K).
// ============================================================================

__device__ __forceinline__ float hy4_fp4tc_lookup_outer_scale(
    int n,
    const float* __restrict__ outer_scale,
    const float* __restrict__ seg_scales,
    const int* __restrict__ seg_ends,
    int num_segs) {
  if (num_segs > 0) {
    for (int s = 0; s < num_segs; ++s) {
      if (n < seg_ends[s]) {
        return seg_scales[s];
      }
    }
    return seg_scales[num_segs - 1];
  }
  if (outer_scale != nullptr) {
    return outer_scale[0];
  }
  return 1.0f;
}

__device__ __forceinline__ float hy4_fp4tc_silu_f32(float g) {
  return (g < -80.0f) ? 0.0f : __fdividef(g, 1.0f + __expf(-g));
}

template <bool USE_DYN, typename T>
struct Hy4Fp4TcSmemHolder {
  alignas(128) T buf;
};

template <typename T>
struct Hy4Fp4TcSmemHolder<true, T> {
  alignas(16) unsigned char dummy[16];
};

// ============================================================================
// 1. Per-Row BF16 [M, K] -> NVFP4 Activation Quantizer
//    Grid: dim3(min(M, 65535), 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void hy4_nvfp4_quant_bf16_rowwise(
    const nv_bfloat16* __restrict__ src,
    unsigned int* __restrict__ dst_q,
    unsigned char* __restrict__ dst_s,
    float* __restrict__ dst_inv_g,
    int M,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int k_u4 = K >> 3;
  const int k_g16 = K >> 4;
  __shared__ float s_am[8];

  for (int row = static_cast<int>(blockIdx.x); row < M; row += static_cast<int>(gridDim.x)) {
    const uint4* x_row = reinterpret_cast<const uint4*>(src) + static_cast<size_t>(row) * k_u4;
    uint2* q_row = reinterpret_cast<uint2*>(dst_q) + static_cast<size_t>(row) * k_g16;
    unsigned char* s_row = dst_s + static_cast<size_t>(row) * k_g16;

    if (k_g16 <= 256) {
      // True 1-pass: hold 16 elements/thread in registers (K <= 4096).
      float f[16];
      float lam = 0.0f;
      const bool active = (tid < k_g16);
      if (active) {
        const uint4 v0 = x_row[tid * 2 + 0];
        const uint4 v1 = x_row[tid * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(p0[j]);
          const float2 b = __bfloat1622float2(p1[j]);
          f[2 * j]         = a.x;
          f[2 * j + 1]     = a.y;
          f[8 + 2 * j]     = b.x;
          f[8 + 2 * j + 1] = b.y;
          lam = fmaxf(lam, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                                 fmaxf(fabsf(b.x), fabsf(b.y))));
        }
      }
      float am = hy4_warp_max(lam);
      if (lane == 0) s_am[warp] = am;
      __syncthreads();
      if (warp == 0) {
        float bm = (lane < 8) ? s_am[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        }
        if (lane == 0) s_am[0] = bm;
      }
      __syncthreads();

      const float row_amax = s_am[0];
      const bool valid = (row_amax > 1e-30f) && isfinite(row_amax);
      const float row_g = valid ? (2688.0f / row_amax) : 0.0f;
      if (tid == 0) {
        dst_inv_g[row] = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
      }
      if (active) {
        const unsigned int sf8 = hy4_f32_to_ue4m3_rn((lam * row_g) * (1.0f / 6.0f));
        const float sf = hy4_fast_e4m3_to_f(sf8);
        const float sc = (sf > 0.0f) ? (row_g * __fdiv_rn(1.0f, sf)) : 0.0f;
        const unsigned short pk0 = hy4_pack_f32x4_to_e2m1x4(
            f[0] * sc, f[1] * sc, f[2] * sc, f[3] * sc);
        const unsigned short pk1 = hy4_pack_f32x4_to_e2m1x4(
            f[4] * sc, f[5] * sc, f[6] * sc, f[7] * sc);
        const unsigned short pk2 = hy4_pack_f32x4_to_e2m1x4(
            f[8] * sc, f[9] * sc, f[10] * sc, f[11] * sc);
        const unsigned short pk3 = hy4_pack_f32x4_to_e2m1x4(
            f[12] * sc, f[13] * sc, f[14] * sc, f[15] * sc);
        q_row[tid] = make_uint2(
            static_cast<unsigned int>(pk0) | (static_cast<unsigned int>(pk1) << 16),
            static_cast<unsigned int>(pk2) | (static_cast<unsigned int>(pk3) << 16));
        s_row[tid] = static_cast<unsigned char>(sf8);
      }
    } else {
      // L1-cached 2-pass for K > 4096 (e.g. K = 6656 -> 13.3 KB/row, 100% L1 resident).
      float am = 0.0f;
      for (int u = tid; u < k_u4; u += 256) {
        const uint4 v = x_row[u];
        const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(p[j]);
          am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
      }
      am = hy4_warp_max(am);
      if (lane == 0) s_am[warp] = am;
      __syncthreads();
      if (warp == 0) {
        float bm = (lane < 8) ? s_am[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
          bm = fmaxf(bm, __shfl_xor_sync(0xffffffffu, bm, off));
        }
        if (lane == 0) s_am[0] = bm;
      }
      __syncthreads();

      const float row_amax = s_am[0];
      const bool valid = (row_amax > 1e-30f) && isfinite(row_amax);
      const float row_g = valid ? (2688.0f / row_amax) : 0.0f;
      if (tid == 0) {
        dst_inv_g[row] = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
      }

      for (int g = tid; g < k_g16; g += 256) {
        const uint4 v0 = x_row[g * 2 + 0];
        const uint4 v1 = x_row[g * 2 + 1];
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float f[16];
        float lam = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 a = __bfloat1622float2(p0[j]);
          const float2 b = __bfloat1622float2(p1[j]);
          f[2 * j]         = a.x * row_g;
          f[2 * j + 1]     = a.y * row_g;
          f[8 + 2 * j]     = b.x * row_g;
          f[8 + 2 * j + 1] = b.y * row_g;
          lam = fmaxf(lam, fmaxf(fmaxf(fabsf(f[2 * j]), fabsf(f[2 * j + 1])),
                                 fmaxf(fabsf(f[8 + 2 * j]), fabsf(f[8 + 2 * j + 1]))));
        }
        const unsigned int sf8 = hy4_f32_to_ue4m3_rn(lam * (1.0f / 6.0f));
        const float sf = hy4_fast_e4m3_to_f(sf8);
        const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
        const unsigned short pk0 = hy4_pack_f32x4_to_e2m1x4(
            f[0] * inv_sf, f[1] * inv_sf, f[2] * inv_sf, f[3] * inv_sf);
        const unsigned short pk1 = hy4_pack_f32x4_to_e2m1x4(
            f[4] * inv_sf, f[5] * inv_sf, f[6] * inv_sf, f[7] * inv_sf);
        const unsigned short pk2 = hy4_pack_f32x4_to_e2m1x4(
            f[8] * inv_sf, f[9] * inv_sf, f[10] * inv_sf, f[11] * inv_sf);
        const unsigned short pk3 = hy4_pack_f32x4_to_e2m1x4(
            f[12] * inv_sf, f[13] * inv_sf, f[14] * inv_sf, f[15] * inv_sf);
        q_row[g] = make_uint2(
            static_cast<unsigned int>(pk0) | (static_cast<unsigned int>(pk1) << 16),
            static_cast<unsigned int>(pk2) | (static_cast<unsigned int>(pk3) << 16));
        s_row[g] = static_cast<unsigned char>(sf8);
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. Blackwell Native m16n8k64 FP4xFP4 Dense GEMM (2-stage BK=256 cp.async.cg)
//    - BM=32,  BN=64:  4 warps (128 thr), 27.4 KB static SMEM (3 CTAs/SM)
//    - BM=128, BN=128: 8 warps (256 thr), 72.0 KB dynamic SMEM (1 CTA/SM)
// ============================================================================
template <int BM, int BN, bool SPLIT_K>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 1 : 3)
void hy4_nvfp4_fp4tc_gemm(
    const unsigned int* __restrict__ x_q,
    const unsigned char* __restrict__ x_s,
    const float* __restrict__ x_inv_g,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ w_s,
    void* __restrict__ out,
    int M, int N, int K,
    const float* __restrict__ outer_scale,
    const float* __restrict__ seg_scales,
    const int* __restrict__ seg_ends,
    int num_segs) {
#if HY4_HAS_SM120_FP4_MMA
  constexpr int PSTAGES = 2;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;
  constexpr int BN_PER_WARP = BN / 4;
  constexpr int N_ITERS = BN_PER_WARP / 8; // 2 for BN=64, 4 for BN=128
  constexpr int N_THREADS = (BM == 128) ? 256 : 128;
  constexpr int ROWS_PER_ITER = N_THREADS >> 3; // 16 for 128 thr, 32 for 256 thr
  constexpr int A_ITERS = BM / ROWS_PER_ITER;   // 2 for BM=32, 4 for BM=128
  constexpr int B_ITERS = BN / ROWS_PER_ITER;   // 4 for BN=64 or BN=128
  constexpr bool USE_DYN_SMEM = (BM == 128);

  int m_tile, n_tile;
  if constexpr (BM == 128) {
    const int num_m_tiles = (M + BM - 1) / BM;
    const int num_n_tiles = (N + BN - 1) / BN;
    constexpr int BAND_M = 4;
    const int lin = static_cast<int>(blockIdx.x);
    const int tiles_per_band = BAND_M * num_n_tiles;
    const int band = lin / tiles_per_band;
    const int in_band = lin - band * tiles_per_band;
    const int band_m0 = band * BAND_M;
    const int band_rows = min(BAND_M, num_m_tiles - band_m0);
    n_tile = in_band / band_rows;
    m_tile = band_m0 + (in_band - n_tile * band_rows);
    if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
      return;
    }
  } else {
    n_tile = static_cast<int>(blockIdx.x);
    m_tile = static_cast<int>(blockIdx.y);
  }

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  const int cnt = min(BM, M - m0);
  if (cnt <= 0 || n0 >= N) {
    return;
  }

  const int k_steps_64 = K >> 6;
  const int k_tiles_256 = (k_steps_64 + 3) >> 2;
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.z) : 1;
  const int tile_start = (k_tiles_256 * split_idx) / num_splits;
  const int tile_end = (k_tiles_256 * (split_idx + 1)) / num_splits;
  const int n_tiles = tile_end - tile_start;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Stage {
    alignas(16) uint4 a[BM][8];
    alignas(16) uint4 b[BN][8];
    alignas(16) unsigned int sa[BM][4];
    alignas(16) unsigned int sb[BN][4];
  };
  union SharedBuf {
    alignas(128) Stage st[PSTAGES];
    alignas(16) nv_bfloat16 s_out[BM][BN];
  };
  if constexpr (BM == 128) {
    static_assert(sizeof(SharedBuf) == 73728, "BM=128 SharedBuf size mismatch");
  }
  __shared__ Hy4Fp4TcSmemHolder<USE_DYN_SMEM, SharedBuf> sh_holder;
  extern __shared__ unsigned char smem_dyn[];
  SharedBuf* sh_ptr = nullptr;
  if constexpr (USE_DYN_SMEM) {
    (void)sh_holder;
    sh_ptr = reinterpret_cast<SharedBuf*>(smem_dyn);
  } else {
    sh_ptr = &sh_holder.buf;
  }
  SharedBuf& sh = *sh_ptr;

  __shared__ float s_inv_g[SPLIT_K ? 1 : BM];
  __shared__ float s_out_scale[SPLIT_K ? 1 : BN];
  if constexpr (SPLIT_K) {
    (void)s_inv_g;
    (void)s_out_scale;
  }

  if constexpr (!SPLIT_K) {
    if (tid < BM) {
      s_inv_g[tid] = (tid < cnt) ? __ldg(x_inv_g + m0 + tid) : 0.0f;
    }
    if (tid < BN) {
      const int gn = n0 + tid;
      s_out_scale[tid] = (gn < N)
          ? hy4_fp4tc_lookup_outer_scale(gn, outer_scale, seg_scales, seg_ends, num_segs)
          : 0.0f;
    }
  }

  const size_t k_u4 = static_cast<size_t>(K) >> 5;
  const size_t k_su32 = static_cast<size_t>(K) >> 6;
  const size_t k_su4 = static_cast<size_t>(K) >> 8;
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(x_q);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(x_s);
  const uint4* xs_u4 = reinterpret_cast<const uint4*>(x_s);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(w_s);
  const uint4* ws_u4 = reinterpret_cast<const uint4*>(w_s);

  const bool xs_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(x_s) & 15u) == 0);
  const bool ws_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(w_s) & 15u) == 0);

  const int l_row = tid >> 3;
  const int l_col = tid & 7;
  const int l_swz = l_col ^ (l_row & 7);

  bool a_valid[A_ITERS];
  const uint4* a_base[A_ITERS];
#pragma unroll
  for (int ri = 0; ri < A_ITERS; ++ri) {
    const int ar = ri * ROWS_PER_ITER + l_row;
    a_valid[ri] = (ar < cnt);
    a_base[ri] = a_valid[ri] ? (xq_u4 + static_cast<size_t>(m0 + ar) * k_u4 + l_col) : xq_u4;
  }

  bool b_valid[B_ITERS];
  const uint4* b_base[B_ITERS];
#pragma unroll
  for (int ri = 0; ri < B_ITERS; ++ri) {
    const int br = ri * ROWS_PER_ITER + l_row;
    b_valid[ri] = (n0 + br < N);
    b_base[ri] = b_valid[ri] ? (w_u4 + static_cast<size_t>(n0 + br) * k_u4 + l_col) : w_u4;
  }

  // Balance scale loads across disjoint warps:
  //   BM=32, BN=64:   tid 0..63 -> sb[0..63], tid 64..95 -> sa[0..31]
  //   BM=128, BN=128: tid 0..127 -> sb[0..127], tid 128..255 -> sa[0..127]
  const bool sb_lane = (tid < BN);
  const bool sb_valid = sb_lane && (n0 + tid < N);
  const uint4* sb_u4_base =
      sb_valid ? (ws_u4 + static_cast<size_t>(n0 + tid) * k_su4) : ws_u4;
  const unsigned int* sb_u32_base =
      sb_valid ? (ws_u32 + static_cast<size_t>(n0 + tid) * k_su32) : ws_u32;

  const int sa_idx = tid - BN;
  const bool sa_lane = (sa_idx >= 0) && (sa_idx < BM);
  const bool sa_valid = sa_lane && (sa_idx < cnt);
  const uint4* sa_u4_base =
      sa_valid ? (xs_u4 + static_cast<size_t>(m0 + sa_idx) * k_su4) : xs_u4;
  const unsigned int* sa_u32_base =
      sa_valid ? (xs_u32 + static_cast<size_t>(m0 + sa_idx) * k_su32) : xs_u32;

  auto load_stage = [&](int s_idx, int tile) {
    Stage& p = sh.st[s_idx];
    const int tile_k64 = tile << 2;
    const bool full_tile = (tile_k64 + 4 <= k_steps_64);
    const bool col_ok = full_tile || (tile_k64 + (l_col >> 1) < k_steps_64);
    const size_t u4_off = static_cast<size_t>(tile) * 8;

#pragma unroll
    for (int ri = 0; ri < A_ITERS; ++ri) {
      const bool ok = a_valid[ri] && col_ok;
      hy4_cp_async16_ca_zfill(
          &p.a[ri * ROWS_PER_ITER + l_row][l_swz],
          ok ? (a_base[ri] + u4_off) : xq_u4,
          ok);
    }
#pragma unroll
    for (int ri = 0; ri < B_ITERS; ++ri) {
      const bool ok = b_valid[ri] && col_ok;
      ptx_cp_async16_cg_zfill(
          &p.b[ri * ROWS_PER_ITER + l_row][l_swz],
          ok ? (b_base[ri] + u4_off) : w_u4,
          ok);
    }

    if (sb_lane) {
      if (ws_aligned16 && full_tile) {
        ptx_cp_async16_cg_zfill(
            &p.sb[tid][0], sb_valid ? (sb_u4_base + tile) : ws_u4, sb_valid);
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const bool sok = sb_valid && (tile_k64 + s < k_steps_64);
          hy4_cp_async4_ca_zfill(
              &p.sb[tid][s], sok ? (sb_u32_base + tile_k64 + s) : ws_u32, sok);
        }
      }
    } else if (sa_lane) {
      if (xs_aligned16 && full_tile) {
        hy4_cp_async16_ca_zfill(
            &p.sa[sa_idx][0], sa_valid ? (sa_u4_base + tile) : xs_u4, sa_valid);
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const bool sok = sa_valid && (tile_k64 + s < k_steps_64);
          hy4_cp_async4_ca_zfill(
              &p.sa[sa_idx][s], sok ? (sa_u32_base + tile_k64 + s) : xs_u32, sok);
        }
      }
    }
  };

  if (n_tiles > 0) {
    load_stage(0, tile_start);
  }
  ptx_cp_commit();

  float acc[M_ITERS][N_ITERS][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
    for (int j = 0; j < N_ITERS; ++j) {
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
    }
  }

  const int la_row_off = lane & 15;
  const int la_chk = lane >> 4;
  const int lane_swz = lane & 7;
  const int lb_row_base = wn * BN_PER_WARP + ((lane >> 4) << 3) + lane_swz;
  const int lb_chk = (lane >> 3) & 1;
  const int c_sc = wn * BN_PER_WARP + g;

#pragma unroll 1
  for (int ls = 0; ls < n_tiles; ++ls) {
    ptx_cp_wait<0>();
    __syncthreads();
    if (ls + 1 < n_tiles) {
      load_stage((ls + 1) & 1, tile_start + ls + 1);
    }
    ptx_cp_commit();

    const Stage& p = sh.st[ls & 1];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int lb_col = ((sub << 1) | lb_chk) ^ lane_swz;
      const int la_col = ((sub << 1) | la_chk) ^ lane_swz;
      unsigned int b0, b1, b2, b3;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[lb_row_base][lb_col]);
      const unsigned int sb0 = p.sb[c_sc][sub];
      const unsigned int sb1 = p.sb[c_sc + 8][sub];
      [[maybe_unused]] unsigned int b4 = 0u, b5 = 0u, b6 = 0u, b7 = 0u;
      [[maybe_unused]] unsigned int sb2 = 0u, sb3 = 0u;
      if constexpr (N_ITERS == 4) {
        ptx_ldmatrix_x4(b4, b5, b6, b7, &p.b[lb_row_base + 16][lb_col]);
        sb2 = p.sb[c_sc + 16][sub];
        sb3 = p.sb[c_sc + 24][sub];
      }

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
        const int ra = r0 + la_row_off;
        unsigned int a[4];
        ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_col]);
        const unsigned int sa = p.sa[r0 + g + (t & 1) * 8][sub];
        hy4_mma_fp4(acc[mi][0], a, b0, b1, sa, sb0);
        hy4_mma_fp4(acc[mi][1], a, b2, b3, sa, sb1);
        if constexpr (N_ITERS == 4) {
          hy4_mma_fp4(acc[mi][2], a, b4, b5, sa, sb2);
          hy4_mma_fp4(acc[mi][3], a, b6, b7, sa, sb3);
        }
      }
    }
  }

  ptx_cp_wait<0>();
  __syncthreads();

  if constexpr (SPLIT_K) {
    float* p_out = reinterpret_cast<float*>(out) +
        static_cast<size_t>(split_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = r0 + g + h * 8;
        if (r_loc < cnt) {
          float* row_ptr = p_out + static_cast<size_t>(m0 + r_loc) * static_cast<size_t>(N);
          const int d0 = h * 2;
          const int d1 = d0 + 1;
#pragma unroll
          for (int j = 0; j < N_ITERS; ++j) {
            const int gn = n0 + wn * BN_PER_WARP + j * 8 + 2 * t;
            if (gn + 1 < N && ((reinterpret_cast<unsigned long long>(row_ptr + gn) & 7u) == 0)) {
              *reinterpret_cast<float2*>(row_ptr + gn) =
                  make_float2(acc[mi][j][d0], acc[mi][j][d1]);
            } else {
              if (gn < N) row_ptr[gn] = acc[mi][j][d0];
              if (gn + 1 < N) row_ptr[gn + 1] = acc[mi][j][d1];
            }
          }
        }
      }
    }
  } else {
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = r0 + g + h * 8;
        if (r_loc < cnt) {
          const float inv_g = s_inv_g[r_loc];
          const int d0 = h * 2;
          const int d1 = d0 + 1;
#pragma unroll
          for (int j = 0; j < N_ITERS; ++j) {
            const int c_loc = wn * BN_PER_WARP + j * 8 + 2 * t;
            const float v0 = acc[mi][j][d0] * (inv_g * s_out_scale[c_loc]);
            const float v1 = acc[mi][j][d1] * (inv_g * s_out_scale[c_loc + 1]);
            *reinterpret_cast<__nv_bfloat162*>(&sh.s_out[r_loc][c_loc]) =
                __floats2bfloat162_rn(v0, v1);
          }
        }
      }
    }
    __syncthreads();

    nv_bfloat16* bf_out = reinterpret_cast<nv_bfloat16*>(out);
    if (n0 + BN <= N && (N & 7) == 0) {
      constexpr int ROW_U4 = BN >> 3;
      const int total_u4 = cnt * ROW_U4;
      for (int idx = tid; idx < total_u4; idx += N_THREADS) {
        const int r = idx / ROW_U4;
        const int c8 = idx - r * ROW_U4;
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(bf_out + static_cast<size_t>(m0 + r) * N + n0) + c8,
            reinterpret_cast<const uint4*>(sh.s_out[r])[c8]);
      }
    } else {
      const int total_e = cnt * BN;
      for (int idx = tid; idx < total_e; idx += N_THREADS) {
        const int r = idx / BN;
        const int c = idx - r * BN;
        if (n0 + c < N) {
          bf_out[static_cast<size_t>(m0 + r) * N + n0 + c] = sh.s_out[r][c];
        }
      }
    }
  }
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 3. Split-K FP32 -> BF16 Reduction with Per-Row x_inv_g * Outer/Seg Scale
//    Grid: dim3(ceil(work / 256), 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void hy4_fp4tc_splitk_reduce_bf16(
    const float* __restrict__ partials,
    const float* __restrict__ x_inv_g,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k,
    const float* __restrict__ outer_scale,
    const float* __restrict__ seg_scales,
    const int* __restrict__ seg_ends,
    int num_segs) {
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if ((N & 3) == 0) {
    const size_t n4 = static_cast<size_t>(N >> 2);
    const size_t total4 = static_cast<size_t>(M) * n4;
    if (tid >= total4) {
      return;
    }
    const int m = static_cast<int>(tid / n4);
    const int n0 = static_cast<int>((tid - static_cast<size_t>(m) * n4) << 2);
    const float inv_g = __ldg(x_inv_g + m);
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
      const float4 v = p4[static_cast<size_t>(s) * total4 + tid];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    if (num_segs > 0) {
      acc.x *= inv_g * hy4_fp4tc_lookup_outer_scale(n0 + 0, nullptr, seg_scales, seg_ends, num_segs);
      acc.y *= inv_g * hy4_fp4tc_lookup_outer_scale(n0 + 1, nullptr, seg_scales, seg_ends, num_segs);
      acc.z *= inv_g * hy4_fp4tc_lookup_outer_scale(n0 + 2, nullptr, seg_scales, seg_ends, num_segs);
      acc.w *= inv_g * hy4_fp4tc_lookup_outer_scale(n0 + 3, nullptr, seg_scales, seg_ends, num_segs);
    } else {
      const float sc = inv_g * ((outer_scale != nullptr) ? outer_scale[0] : 1.0f);
      acc.x *= sc;
      acc.y *= sc;
      acc.z *= sc;
      acc.w *= sc;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 pk;
    pk.x = *reinterpret_cast<const unsigned int*>(&b0);
    pk.y = *reinterpret_cast<const unsigned int*>(&b1);
    reinterpret_cast<uint2*>(out)[tid] = pk;
    return;
  }

  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
  if (tid >= total) {
    return;
  }
  const int m = static_cast<int>(tid / static_cast<size_t>(N));
  const int n = static_cast<int>(tid - static_cast<size_t>(m) * static_cast<size_t>(N));
  float acc = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    acc += partials[static_cast<size_t>(s) * total + tid];
  }
  const float os = hy4_fp4tc_lookup_outer_scale(n, outer_scale, seg_scales, seg_ends, num_segs);
  out[tid] = __float2bfloat16_rn(acc * (__ldg(x_inv_g + m) * os));
}

// ============================================================================
// 5. Split-K FP32 (gate, up) -> BF16 SwiGLU Reduction
//    Grid: dim3(ceil(M*N / 256), 1, 1), Block: dim3(256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256, 4) void hy4_fp4tc_splitk_reduce_swiglu_bf16(
    const float2* __restrict__ partials,
    const float* __restrict__ x_inv_g,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k,
    const float* __restrict__ outer_scales) {
  const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
  const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + threadIdx.x;
  if (tid >= total) {
    return;
  }
  const int m = static_cast<int>(tid / static_cast<size_t>(N));
  const float inv_g = __ldg(x_inv_g + m);
  const float s_gate = (outer_scales != nullptr) ? __ldg(outer_scales + 0) : 1.0f;
  const float s_up = (outer_scales != nullptr) ? __ldg(outer_scales + 1) : 1.0f;
  float g = 0.0f;
  float u = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    const float2 v = partials[static_cast<size_t>(s) * total + tid];
    g += v.x;
    u += v.y;
  }
  g *= inv_g * s_gate;
  u *= inv_g * s_up;
  out[tid] = __float2bfloat16_rn(hy4_fp4tc_silu_f32(g) * u);
}
)cuda"
R"cuda(
// ============================================================================
// 4. Blackwell Native m16n8k64 FP4xFP4 Fused Stacked gate_up + SwiGLU (BK=256)
//    - BM=32,  BN_OUT=32: 4 warps (128 thr), 27.1 KB static SMEM (3 CTAs/SM)
//    - BM=128, BN_OUT=64: 8 warps (256 thr), 72.0 KB dynamic SMEM (1 CTA/SM)
// ============================================================================
template <int BM, bool SPLIT_K>
__global__ __launch_bounds__((BM == 128) ? 256 : 128, (BM == 128) ? 1 : 3)
void hy4_nvfp4_fp4tc_swiglu(
    const unsigned int* __restrict__ x_q,
    const unsigned char* __restrict__ x_s,
    const float* __restrict__ x_inv_g,
    const unsigned int* __restrict__ gu_w,
    const unsigned char* __restrict__ gu_s,
    void* __restrict__ out,
    int M, int N, int K,
    const float* __restrict__ outer_scales) {
#if HY4_HAS_SM120_FP4_MMA
  constexpr int PSTAGES = 2;
  constexpr int BN_OUT = (BM == 128) ? 64 : 32;
  constexpr int BN_W = BN_OUT * 2; // 64 for BM=32, 128 for BM=128
  constexpr int BN_PER_WARP = BN_OUT / 4; // 8 for BM=32, 16 for BM=128
  constexpr int N_ITERS = BN_PER_WARP / 8; // 1 for BM=32, 2 for BM=128
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;
  constexpr int N_THREADS = (BM == 128) ? 256 : 128;
  constexpr int ROWS_PER_ITER = N_THREADS >> 3; // 16 for 128 thr, 32 for 256 thr
  constexpr int A_ITERS = BM / ROWS_PER_ITER;   // 2 for BM=32, 4 for BM=128
  constexpr bool USE_DYN_SMEM = (BM == 128);

  int m_tile, n_tile;
  if constexpr (BM == 128) {
    const int num_m_tiles = (M + BM - 1) / BM;
    const int num_n_tiles = (N + BN_OUT - 1) / BN_OUT;
    constexpr int BAND_M = 4;
    const int lin = static_cast<int>(blockIdx.x);
    const int tiles_per_band = BAND_M * num_n_tiles;
    const int band = lin / tiles_per_band;
    const int in_band = lin - band * tiles_per_band;
    const int band_m0 = band * BAND_M;
    const int band_rows = min(BAND_M, num_m_tiles - band_m0);
    n_tile = in_band / band_rows;
    m_tile = band_m0 + (in_band - n_tile * band_rows);
    if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
      return;
    }
  } else {
    n_tile = static_cast<int>(blockIdx.x);
    m_tile = static_cast<int>(blockIdx.y);
  }

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN_OUT;
  const int cnt = min(BM, M - m0);
  if (cnt <= 0 || n0 >= N) {
    return;
  }

  const int k_steps_64 = K >> 6;
  const int k_tiles_256 = (k_steps_64 + 3) >> 2;
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.z) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.z) : 1;
  const int tile_start = (k_tiles_256 * split_idx) / num_splits;
  const int tile_end = (k_tiles_256 * (split_idx + 1)) / num_splits;
  const int n_tiles = tile_end - tile_start;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Stage {
    alignas(16) uint4 a[BM][8];
    alignas(16) uint4 b[BN_W][8]; // 0..BN_OUT-1 = gate, BN_OUT..BN_W-1 = up
    alignas(16) unsigned int sa[BM][4];
    alignas(16) unsigned int sb[BN_W][4];
  };
  union SharedBuf {
    alignas(128) Stage st[PSTAGES];
    alignas(16) nv_bfloat16 s_out[BM][BN_OUT];
  };
  if constexpr (BM == 128) {
    static_assert(sizeof(SharedBuf) == 73728, "BM=128 SwiGLU SharedBuf size mismatch");
  }
  __shared__ Hy4Fp4TcSmemHolder<USE_DYN_SMEM, SharedBuf> sh_holder;
  extern __shared__ unsigned char smem_dyn[];
  SharedBuf* sh_ptr = nullptr;
  if constexpr (USE_DYN_SMEM) {
    (void)sh_holder;
    sh_ptr = reinterpret_cast<SharedBuf*>(smem_dyn);
  } else {
    sh_ptr = &sh_holder.buf;
  }
  SharedBuf& sh = *sh_ptr;

  __shared__ float s_inv_g[SPLIT_K ? 1 : BM];
  if constexpr (SPLIT_K) {
    (void)s_inv_g;
  }

  if constexpr (!SPLIT_K) {
    if (tid < BM) {
      s_inv_g[tid] = (tid < cnt) ? __ldg(x_inv_g + m0 + tid) : 0.0f;
    }
  }

  const size_t k_u4 = static_cast<size_t>(K) >> 5;
  const size_t k_su32 = static_cast<size_t>(K) >> 6;
  const size_t k_su4 = static_cast<size_t>(K) >> 8;
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(x_q);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(x_s);
  const uint4* xs_u4 = reinterpret_cast<const uint4*>(x_s);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(gu_s);
  const uint4* ws_u4 = reinterpret_cast<const uint4*>(gu_s);

  const bool xs_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(x_s) & 15u) == 0);
  const bool ws_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(gu_s) & 15u) == 0);

  const int l_row = tid >> 3;
  const int l_col = tid & 7;
  const int l_swz = l_col ^ (l_row & 7);

  bool a_valid[A_ITERS];
  const uint4* a_base[A_ITERS];
#pragma unroll
  for (int ri = 0; ri < A_ITERS; ++ri) {
    const int ar = ri * ROWS_PER_ITER + l_row;
    a_valid[ri] = (ar < cnt);
    a_base[ri] = a_valid[ri] ? (xq_u4 + static_cast<size_t>(m0 + ar) * k_u4 + l_col) : xq_u4;
  }

  // Gate occupies 2 iterations of ROWS_PER_ITER (= BN_OUT), Up occupies 2 more.
  bool gu_valid[2];
  const uint4* bg_base[2];
  const uint4* bu_base[2];
#pragma unroll
  for (int ri = 0; ri < 2; ++ri) {
    const int col = n0 + ri * ROWS_PER_ITER + l_row;
    gu_valid[ri] = (col < N);
    bg_base[ri] = gu_valid[ri] ? (w_u4 + static_cast<size_t>(col) * k_u4 + l_col) : w_u4;
    bu_base[ri] = gu_valid[ri] ? (w_u4 + static_cast<size_t>(N + col) * k_u4 + l_col) : w_u4;
  }

  // Balance scale loads across disjoint warps:
  //   BM=32:  tid 0..63 -> sb[0..63], tid 64..95 -> sa[0..31]
  //   BM=128: tid 0..127 -> sb[0..127], tid 128..255 -> sa[0..127]
  const bool sb_lane = (tid < BN_W);
  const int sb_is_up = (tid >= BN_OUT) ? 1 : 0;
  const int sb_out_col = n0 + (tid & (BN_OUT - 1));
  const bool sb_valid = sb_lane && (sb_out_col < N);
  const size_t sb_gn = static_cast<size_t>(sb_is_up * N + sb_out_col);
  const uint4* sb_u4_base = sb_valid ? (ws_u4 + sb_gn * k_su4) : ws_u4;
  const unsigned int* sb_u32_base = sb_valid ? (ws_u32 + sb_gn * k_su32) : ws_u32;

  const int sa_idx = tid - BN_W;
  const bool sa_lane = (sa_idx >= 0) && (sa_idx < BM);
  const bool sa_valid = sa_lane && (sa_idx < cnt);
  const uint4* sa_u4_base =
      sa_valid ? (xs_u4 + static_cast<size_t>(m0 + sa_idx) * k_su4) : xs_u4;
  const unsigned int* sa_u32_base =
      sa_valid ? (xs_u32 + static_cast<size_t>(m0 + sa_idx) * k_su32) : xs_u32;

  auto load_stage = [&](int s_idx, int tile) {
    Stage& p = sh.st[s_idx];
    const int tile_k64 = tile << 2;
    const bool full_tile = (tile_k64 + 4 <= k_steps_64);
    const bool col_ok = full_tile || (tile_k64 + (l_col >> 1) < k_steps_64);
    const size_t u4_off = static_cast<size_t>(tile) * 8;

#pragma unroll
    for (int ri = 0; ri < A_ITERS; ++ri) {
      const bool ok = a_valid[ri] && col_ok;
      hy4_cp_async16_ca_zfill(
          &p.a[ri * ROWS_PER_ITER + l_row][l_swz],
          ok ? (a_base[ri] + u4_off) : xq_u4,
          ok);
    }
#pragma unroll
    for (int ri = 0; ri < 2; ++ri) {
      const bool ok = gu_valid[ri] && col_ok;
      const int row_g = ri * ROWS_PER_ITER + l_row;
      ptx_cp_async16_cg_zfill(
          &p.b[row_g][l_swz], ok ? (bg_base[ri] + u4_off) : w_u4, ok);
      ptx_cp_async16_cg_zfill(
          &p.b[BN_OUT + row_g][l_swz], ok ? (bu_base[ri] + u4_off) : w_u4, ok);
    }

    if (sb_lane) {
      if (ws_aligned16 && full_tile) {
        ptx_cp_async16_cg_zfill(
            &p.sb[tid][0], sb_valid ? (sb_u4_base + tile) : ws_u4, sb_valid);
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const bool sok = sb_valid && (tile_k64 + s < k_steps_64);
          hy4_cp_async4_ca_zfill(
              &p.sb[tid][s], sok ? (sb_u32_base + tile_k64 + s) : ws_u32, sok);
        }
      }
    } else if (sa_lane) {
      if (xs_aligned16 && full_tile) {
        hy4_cp_async16_ca_zfill(
            &p.sa[sa_idx][0], sa_valid ? (sa_u4_base + tile) : xs_u4, sa_valid);
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const bool sok = sa_valid && (tile_k64 + s < k_steps_64);
          hy4_cp_async4_ca_zfill(
              &p.sa[sa_idx][s], sok ? (sa_u32_base + tile_k64 + s) : xs_u32, sok);
        }
      }
    }
  };

  if (n_tiles > 0) {
    load_stage(0, tile_start);
  }
  ptx_cp_commit();
)cuda"
R"cuda(
  float acc_g[M_ITERS][N_ITERS][4];
  float acc_u[M_ITERS][N_ITERS][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
    for (int j = 0; j < N_ITERS; ++j) {
      acc_g[mi][j][0] = acc_g[mi][j][1] = acc_g[mi][j][2] = acc_g[mi][j][3] = 0.0f;
      acc_u[mi][j][0] = acc_u[mi][j][1] = acc_u[mi][j][2] = acc_u[mi][j][3] = 0.0f;
    }
  }

  const int la_row_off = lane & 15;
  const int la_chk = lane >> 4;
  const int lane_swz = lane & 7;
  const int lb_chk = (lane >> 3) & 1;
  const int c_sc = wn * BN_PER_WARP + g;
  // For BM=32 (BN_OUT=32): 1 ldmatrix_x4 loads gate (lanes 0..15) + up (lanes 16..31)
  // For BM=128 (BN_OUT=64): 2 ldmatrix_x4 load 16 gate rows + 16 up rows
  [[maybe_unused]] const int lb_row_32 = ((lane >> 4) ? BN_OUT : 0) + wn * 8 + lane_swz;
  [[maybe_unused]] const int lb_row_g128 = wn * 16 + ((lane >> 4) << 3) + lane_swz;
  [[maybe_unused]] const int lb_row_u128 = lb_row_g128 + BN_OUT;

#pragma unroll 1
  for (int ls = 0; ls < n_tiles; ++ls) {
    ptx_cp_wait<0>();
    __syncthreads();
    if (ls + 1 < n_tiles) {
      load_stage((ls + 1) & 1, tile_start + ls + 1);
    }
    ptx_cp_commit();

    const Stage& p = sh.st[ls & 1];
#pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
      const int lb_col = ((sub << 1) | lb_chk) ^ lane_swz;
      const int la_col = ((sub << 1) | la_chk) ^ lane_swz;

      if constexpr (BM == 32) {
        unsigned int bg0, bg1, bu0, bu1;
        ptx_ldmatrix_x4(bg0, bg1, bu0, bu1, &p.b[lb_row_32][lb_col]);
        const unsigned int sbg0 = p.sb[c_sc][sub];
        const unsigned int sbu0 = p.sb[BN_OUT + c_sc][sub];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r0 = mi * 16;
          if (r0 >= cnt) break;
          const int ra = r0 + la_row_off;
          unsigned int a[4];
          ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_col]);
          const unsigned int sa = p.sa[r0 + g + (t & 1) * 8][sub];
          hy4_mma_fp4(acc_g[mi][0], a, bg0, bg1, sa, sbg0);
          hy4_mma_fp4(acc_u[mi][0], a, bu0, bu1, sa, sbu0);
        }
      } else {
        unsigned int bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3;
        ptx_ldmatrix_x4(bg0, bg1, bg2, bg3, &p.b[lb_row_g128][lb_col]);
        ptx_ldmatrix_x4(bu0, bu1, bu2, bu3, &p.b[lb_row_u128][lb_col]);
        const unsigned int sbg0 = p.sb[c_sc][sub];
        const unsigned int sbg1 = p.sb[c_sc + 8][sub];
        const unsigned int sbu0 = p.sb[BN_OUT + c_sc][sub];
        const unsigned int sbu1 = p.sb[BN_OUT + c_sc + 8][sub];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
          const int r0 = wm * 64 + mi * 16;
          if (r0 >= cnt) break;
          const int ra = r0 + la_row_off;
          unsigned int a[4];
          ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_col]);
          const unsigned int sa = p.sa[r0 + g + (t & 1) * 8][sub];
          hy4_mma_fp4(acc_g[mi][0], a, bg0, bg1, sa, sbg0);
          hy4_mma_fp4(acc_g[mi][1], a, bg2, bg3, sa, sbg1);
          hy4_mma_fp4(acc_u[mi][0], a, bu0, bu1, sa, sbu0);
          hy4_mma_fp4(acc_u[mi][1], a, bu2, bu3, sa, sbu1);
        }
      }
    }
  }

  ptx_cp_wait<0>();
  __syncthreads();

  if constexpr (SPLIT_K) {
    float2* p_out = reinterpret_cast<float2*>(out) +
        static_cast<size_t>(split_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = r0 + g + h * 8;
        if (r_loc < cnt) {
          float2* row_ptr = p_out + static_cast<size_t>(m0 + r_loc) * static_cast<size_t>(N);
          const int d0 = h * 2;
          const int d1 = d0 + 1;
#pragma unroll
          for (int j = 0; j < N_ITERS; ++j) {
            const int gn = n0 + wn * BN_PER_WARP + j * 8 + 2 * t;
            if (gn < N) {
              row_ptr[gn] = make_float2(acc_g[mi][j][d0], acc_u[mi][j][d0]);
            }
            if (gn + 1 < N) {
              row_ptr[gn + 1] = make_float2(acc_g[mi][j][d1], acc_u[mi][j][d1]);
            }
          }
        }
      }
    }
  } else {
    const float s_gate = (outer_scales != nullptr) ? __ldg(outer_scales + 0) : 1.0f;
    const float s_up = (outer_scales != nullptr) ? __ldg(outer_scales + 1) : 1.0f;
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r_loc = r0 + g + h * 8;
        if (r_loc < cnt) {
          const float inv_g = s_inv_g[r_loc];
          const float sc_g = s_gate * inv_g;
          const float sc_u = s_up * inv_g;
          const int d0 = h * 2;
          const int d1 = d0 + 1;
#pragma unroll
          for (int j = 0; j < N_ITERS; ++j) {
            const int c_loc = wn * BN_PER_WARP + j * 8 + 2 * t;
            const float v0 = hy4_fp4tc_silu_f32(acc_g[mi][j][d0] * sc_g) *
                             (acc_u[mi][j][d0] * sc_u);
            const float v1 = hy4_fp4tc_silu_f32(acc_g[mi][j][d1] * sc_g) *
                             (acc_u[mi][j][d1] * sc_u);
            *reinterpret_cast<__nv_bfloat162*>(&sh.s_out[r_loc][c_loc]) =
                __floats2bfloat162_rn(v0, v1);
          }
        }
      }
    }
    __syncthreads();

    nv_bfloat16* bf_out = reinterpret_cast<nv_bfloat16*>(out);
    if (n0 + BN_OUT <= N && (N & 7) == 0) {
      constexpr int ROW_U4 = BN_OUT >> 3; // 4 for BN_OUT=32, 8 for BN_OUT=64
      const int total_u4 = cnt * ROW_U4;
      for (int idx = tid; idx < total_u4; idx += N_THREADS) {
        const int r = idx / ROW_U4;
        const int c8 = idx - r * ROW_U4;
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(bf_out + static_cast<size_t>(m0 + r) * N + n0) + c8,
            reinterpret_cast<const uint4*>(sh.s_out[r])[c8]);
      }
    } else {
      const int total_e = cnt * BN_OUT;
      for (int idx = tid; idx < total_e; idx += N_THREADS) {
        const int r = idx / BN_OUT;
        const int c = idx - r * BN_OUT;
        if (n0 + c < N) {
          bf_out[static_cast<size_t>(m0 + r) * N + n0 + c] = sh.s_out[r][c];
        }
      }
    }
  }
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 6. Blackwell 8-Warp BK=512 Native m16n8k64 FP4xFP4 Kernels for M = 17..32
//    - M_ITERS=2 (BM=32), BN=16 (GEMM) / BN_OUT=8 (SwiGLU), 8 warps (256 thr)
//    - 9.2-9.4 KB static SMEM (3-4 CTAs/SM), 0 X-SMEM, 0 transpose, split_k=1
//    - Each warp computes 1 K64 slice of the 512-K tile via 1 ldmatrix_x4 + MMA
//    - Supports any K % 64 == 0 (cleanly guarding tail K64 slices & w_s align)
// ============================================================================
template <int M_ITERS>
__global__ __launch_bounds__(256, 3)
void hy4_nvfp4_fp4tc_bk512_gemm(
    const unsigned int* __restrict__ x_q,
    const unsigned char* __restrict__ x_s,
    const float* __restrict__ x_inv_g,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ w_s,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    const float* __restrict__ outer_scale,
    const float* __restrict__ seg_scales,
    const int* __restrict__ seg_ends,
    int num_segs) {
#if HY4_HAS_SM120_FP4_MMA
  constexpr int BM = M_ITERS * 16;
  constexpr int BN = 16;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0 = static_cast<int>(blockIdx.x) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int cnt = min(BM, M - m0);
  if (row0 >= N || cnt <= 0) {
    return;
  }

  const int k_steps_64 = K >> 6;
  const int num_tiles = (k_steps_64 + 7) >> 3;
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 5;
  const size_t sc_stride_u32 = static_cast<size_t>(K) >> 6;
  const size_t sc_stride_u4 = static_cast<size_t>(K) >> 8;
  const size_t x_stride_u32 = static_cast<size_t>(K) >> 3;
  const size_t xs_stride_u32 = static_cast<size_t>(K) >> 6;
  const bool ws_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(w_s) & 15u) == 0);

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][16][16];        // 8,192 B (256B/row, XOR swizzled)
      alignas(16) unsigned int sc[2][16][8]; // 1,024 B (32B/row = 8 K64 slices)
    } pipe;
    float reduce[8][16][17];                 // 8,704 B (fits inside pipe)
  };
  __shared__ SharedBuf sh;
  __shared__ float s_inv_g[BM];
  __shared__ float s_out_scale[BN];
  if (tid < BM) {
    s_inv_g[tid] = (tid < cnt) ? __ldg(x_inv_g + m0 + tid) : 0.0f;
  }
  if (tid < BN) {
    const int gn = row0 + tid;
    s_out_scale[tid] = (gn < N)
        ? hy4_fp4tc_lookup_outer_scale(gn, outer_scale, seg_scales, seg_ends, num_segs)
        : 0.0f;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* ws_u4 = reinterpret_cast<const uint4*>(w_s);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(w_s);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(x_s);

  const int ld_row = tid >> 4;
  const int ld_col = tid & 15;
  const int ld_swz = ld_col ^ ld_row;
  const uint4* w_load_base =
      w_u4 + static_cast<size_t>(min(row0 + ld_row, N - 1)) * w_stride_u4 + ld_col;
  const int sc16_row = tid >> 1;
  const int sc16_col = tid & 1;
  const uint4* sc16_load_base =
      ws_u4 + static_cast<size_t>(min(row0 + sc16_row, N - 1)) * sc_stride_u4 + sc16_col;

  bool vm0[M_ITERS], vm1[M_ITERS], vsa[M_ITERS];
  const unsigned int* xr0[M_ITERS];
  const unsigned int* xr1[M_ITERS];
  const unsigned int* xsr[M_ITERS];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = mi * 16 + g;
    const int r1 = r0 + 8;
    const int rsa = mi * 16 + g + (t & 1) * 8;
    vm0[mi] = (r0 < cnt);
    vm1[mi] = (r1 < cnt);
    vsa[mi] = (rsa < cnt);
    xr0[mi] = x_q + static_cast<size_t>(m0 + (vm0[mi] ? r0 : 0)) * x_stride_u32 + t;
    xr1[mi] = x_q + static_cast<size_t>(m0 + (vm1[mi] ? r1 : 0)) * x_stride_u32 + t;
    xsr[mi] = xs_u32 + static_cast<size_t>(m0 + (vsa[mi] ? rsa : 0)) * xs_stride_u32;
  }

  float acc[M_ITERS][2][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    acc[mi][0][0] = acc[mi][0][1] = acc[mi][0][2] = acc[mi][0][3] = 0.0f;
    acc[mi][1][0] = acc[mi][1][1] = acc[mi][1][2] = acc[mi][1][3] = 0.0f;
  }

  const int stagger = (num_tiles > 1)
      ? ((static_cast<int>(blockIdx.x) >> 2) % num_tiles)
      : 0;
  auto map_tile = [&](int i) -> int {
    int loc = i + stagger;
    return (loc >= num_tiles) ? (loc - num_tiles) : loc;
  };
  auto load_tile = [&](int st, int tile) {
    const int tile_k64 = tile << 3;
    const bool full_tile = (tile_k64 + 8 <= k_steps_64);
    const bool col_ok = full_tile || (tile_k64 + (ld_col >> 1) < k_steps_64);
    ptx_cp_async16_cg_zfill(
        &sh.pipe.w[st][ld_row][ld_swz],
        col_ok ? (w_load_base + static_cast<size_t>(tile) * 16) : w_u4,
        col_ok);
    if (ws_aligned16 && full_tile) {
      if (tid < 32) {
        ptx_cp_async16_cg(
            reinterpret_cast<uint4*>(&sh.pipe.sc[st][sc16_row][0]) + sc16_col,
            sc16_load_base + static_cast<size_t>(tile) * 2);
      }
    } else if (tid < 128) {
      const int sc4_row = tid >> 3;
      const int sc4_col = tid & 7;
      const bool sok = (tile_k64 + sc4_col < k_steps_64);
      hy4_cp_async4_ca_zfill(
          &sh.pipe.sc[st][sc4_row][sc4_col],
          sok ? (ws_u32 +
                 static_cast<size_t>(min(row0 + sc4_row, N - 1)) * sc_stride_u32 +
                 static_cast<size_t>(tile_k64 + sc4_col))
              : ws_u32,
          sok);
    }
    ptx_cp_commit();
  };

  const int lb_row = ((lane >> 4) << 3) + (lane & 7);
  const int lb_col = ((warp << 1) | ((lane >> 3) & 1)) ^ lb_row;

  load_tile(0, map_tile(0));
  ptx_cp_wait<0>();
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < num_tiles; ++i) {
    const int cur = i & 1;
    if (i + 1 < num_tiles) {
      load_tile(cur ^ 1, map_tile(i + 1));
    }
    const int tile = map_tile(i);
    const int k64 = tile * 8 + warp;
    if (k64 < k_steps_64) {
      const size_t x_off = static_cast<size_t>(k64) * 8;
      unsigned int b0, b1, b2, b3;
      ptx_ldmatrix_x4(b0, b1, b2, b3, &sh.pipe.w[cur][lb_row][lb_col]);
      const unsigned int sb0 = sh.pipe.sc[cur][g][warp];
      const unsigned int sb1 = sh.pipe.sc[cur][g + 8][warp];

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        unsigned int a[4];
        a[0] = vm0[mi] ? __ldg(xr0[mi] + x_off) : 0u;
        a[1] = vm1[mi] ? __ldg(xr1[mi] + x_off) : 0u;
        a[2] = vm0[mi] ? __ldg(xr0[mi] + x_off + 4) : 0u;
        a[3] = vm1[mi] ? __ldg(xr1[mi] + x_off + 4) : 0u;
        const unsigned int sa = vsa[mi] ? __ldg(xsr[mi] + k64) : 0u;
        hy4_mma_fp4(acc[mi][0], a, b0, b1, sa, sb0);
        hy4_mma_fp4(acc[mi][1], a, b2, b3, sa, sb1);
      }
    }
    if (i + 1 < num_tiles) {
      ptx_cp_wait<0>();
    }
    __syncthreads();
  }

  auto reduce_mi = [&](int mi) {
    const int r0 = mi * 16;
    const int rows = min(16, cnt - r0);
    if (rows <= 0) {
      return;
    }
    sh.reduce[warp][g][2 * t] = acc[mi][0][0];
    sh.reduce[warp][g][2 * t + 1] = acc[mi][0][1];
    sh.reduce[warp][g + 8][2 * t] = acc[mi][0][2];
    sh.reduce[warp][g + 8][2 * t + 1] = acc[mi][0][3];
    sh.reduce[warp][g][8 + 2 * t] = acc[mi][1][0];
    sh.reduce[warp][g][8 + 2 * t + 1] = acc[mi][1][1];
    sh.reduce[warp][g + 8][8 + 2 * t] = acc[mi][1][2];
    sh.reduce[warp][g + 8][8 + 2 * t + 1] = acc[mi][1][3];
    __syncthreads();
    for (int idx = tid; idx < rows * 16; idx += 256) {
      const int ml = idx >> 4;
      const int nl = idx & 15;
      const int nc = row0 + nl;
      if (nc < N) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
          sum += sh.reduce[ww][ml][nl];
        }
        out[static_cast<size_t>(m0 + r0 + ml) * N + nc] =
            __float2bfloat16_rn(sum * (s_inv_g[r0 + ml] * s_out_scale[nl]));
      }
    }
  };
  reduce_mi(0);
  if constexpr (M_ITERS == 2) {
    if (cnt > 16) {
      __syncthreads();
      reduce_mi(1);
    }
  }
#endif
}
)cuda"
R"cuda(
template <int M_ITERS>
__global__ __launch_bounds__(256, 3)
void hy4_nvfp4_fp4tc_bk512_swiglu(
    const unsigned int* __restrict__ x_q,
    const unsigned char* __restrict__ x_s,
    const float* __restrict__ x_inv_g,
    const unsigned int* __restrict__ gu_w,
    const unsigned char* __restrict__ gu_s,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    const float* __restrict__ outer_scales) {
#if HY4_HAS_SM120_FP4_MMA
  constexpr int BM = M_ITERS * 16;
  constexpr int BN_OUT = 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int col0 = static_cast<int>(blockIdx.x) * BN_OUT;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  const int cnt = min(BM, M - m0);
  if (col0 >= N || cnt <= 0) {
    return;
  }

  const int k_steps_64 = K >> 6;
  const int num_tiles = (k_steps_64 + 7) >> 3;
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 5;
  const size_t sc_stride_u32 = static_cast<size_t>(K) >> 6;
  const size_t sc_stride_u4 = static_cast<size_t>(K) >> 8;
  const size_t x_stride_u32 = static_cast<size_t>(K) >> 3;
  const size_t xs_stride_u32 = static_cast<size_t>(K) >> 6;
  const bool ws_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(gu_s) & 15u) == 0);

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][16][16];
      alignas(16) unsigned int sc[2][16][8];
    } pipe;
    float reduce[8][16][17];
  };
  __shared__ SharedBuf sh;
  __shared__ float s_inv_g[BM];
  if (tid < BM) {
    s_inv_g[tid] = (tid < cnt) ? __ldg(x_inv_g + m0 + tid) : 0.0f;
  }

  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const uint4* ws_u4 = reinterpret_cast<const uint4*>(gu_s);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(gu_s);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(x_s);

  const int ld_row = tid >> 4;
  const int ld_col = tid & 15;
  const int ld_swz = ld_col ^ ld_row;
  const uint4* w_load_base =
      w_u4 + static_cast<size_t>((ld_row >> 3) * N + min(col0 + (ld_row & 7), N - 1)) * w_stride_u4 + ld_col;
  const int sc16_row = tid >> 1;
  const int sc16_col = tid & 1;
  const uint4* sc16_load_base =
      ws_u4 + static_cast<size_t>((sc16_row >> 3) * N + min(col0 + (sc16_row & 7), N - 1)) * sc_stride_u4 + sc16_col;

  bool vm0[M_ITERS], vm1[M_ITERS], vsa[M_ITERS];
  const unsigned int* xr0[M_ITERS];
  const unsigned int* xr1[M_ITERS];
  const unsigned int* xsr[M_ITERS];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = mi * 16 + g;
    const int r1 = r0 + 8;
    const int rsa = mi * 16 + g + (t & 1) * 8;
    vm0[mi] = (r0 < cnt);
    vm1[mi] = (r1 < cnt);
    vsa[mi] = (rsa < cnt);
    xr0[mi] = x_q + static_cast<size_t>(m0 + (vm0[mi] ? r0 : 0)) * x_stride_u32 + t;
    xr1[mi] = x_q + static_cast<size_t>(m0 + (vm1[mi] ? r1 : 0)) * x_stride_u32 + t;
    xsr[mi] = xs_u32 + static_cast<size_t>(m0 + (vsa[mi] ? rsa : 0)) * xs_stride_u32;
  }

  float acc_g[M_ITERS][4], acc_u[M_ITERS][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    acc_g[mi][0] = acc_g[mi][1] = acc_g[mi][2] = acc_g[mi][3] = 0.0f;
    acc_u[mi][0] = acc_u[mi][1] = acc_u[mi][2] = acc_u[mi][3] = 0.0f;
  }

  const int stagger = (num_tiles > 1)
      ? ((static_cast<int>(blockIdx.x) >> 2) % num_tiles)
      : 0;
  auto map_tile = [&](int i) -> int {
    int loc = i + stagger;
    return (loc >= num_tiles) ? (loc - num_tiles) : loc;
  };
  auto load_tile = [&](int st, int tile) {
    const int tile_k64 = tile << 3;
    const bool full_tile = (tile_k64 + 8 <= k_steps_64);
    const bool col_ok = full_tile || (tile_k64 + (ld_col >> 1) < k_steps_64);
    ptx_cp_async16_cg_zfill(
        &sh.pipe.w[st][ld_row][ld_swz],
        col_ok ? (w_load_base + static_cast<size_t>(tile) * 16) : w_u4,
        col_ok);
    if (ws_aligned16 && full_tile) {
      if (tid < 32) {
        ptx_cp_async16_cg(
            reinterpret_cast<uint4*>(&sh.pipe.sc[st][sc16_row][0]) + sc16_col,
            sc16_load_base + static_cast<size_t>(tile) * 2);
      }
    } else if (tid < 128) {
      const int sc4_row = tid >> 3;
      const int sc4_col = tid & 7;
      const bool sok = (tile_k64 + sc4_col < k_steps_64);
      hy4_cp_async4_ca_zfill(
          &sh.pipe.sc[st][sc4_row][sc4_col],
          sok ? (ws_u32 +
                 static_cast<size_t>((sc4_row >> 3) * N + min(col0 + (sc4_row & 7), N - 1)) * sc_stride_u32 +
                 static_cast<size_t>(tile_k64 + sc4_col))
              : ws_u32,
          sok);
    }
    ptx_cp_commit();
  };

  const int lb_row = ((lane >> 4) << 3) + (lane & 7);
  const int lb_col = ((warp << 1) | ((lane >> 3) & 1)) ^ lb_row;

  load_tile(0, map_tile(0));
  ptx_cp_wait<0>();
  __syncthreads();

#pragma unroll 1
  for (int i = 0; i < num_tiles; ++i) {
    const int cur = i & 1;
    if (i + 1 < num_tiles) {
      load_tile(cur ^ 1, map_tile(i + 1));
    }
    const int tile = map_tile(i);
    const int k64 = tile * 8 + warp;
    if (k64 < k_steps_64) {
      const size_t x_off = static_cast<size_t>(k64) * 8;
      unsigned int bg0, bg1, bu0, bu1;
      ptx_ldmatrix_x4(bg0, bg1, bu0, bu1, &sh.pipe.w[cur][lb_row][lb_col]);
      const unsigned int sbg = sh.pipe.sc[cur][g][warp];
      const unsigned int sbu = sh.pipe.sc[cur][g + 8][warp];

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        unsigned int a[4];
        a[0] = vm0[mi] ? __ldg(xr0[mi] + x_off) : 0u;
        a[1] = vm1[mi] ? __ldg(xr1[mi] + x_off) : 0u;
        a[2] = vm0[mi] ? __ldg(xr0[mi] + x_off + 4) : 0u;
        a[3] = vm1[mi] ? __ldg(xr1[mi] + x_off + 4) : 0u;
        const unsigned int sa = vsa[mi] ? __ldg(xsr[mi] + k64) : 0u;
        hy4_mma_fp4(acc_g[mi], a, bg0, bg1, sa, sbg);
        hy4_mma_fp4(acc_u[mi], a, bu0, bu1, sa, sbu);
      }
    }
    if (i + 1 < num_tiles) {
      ptx_cp_wait<0>();
    }
    __syncthreads();
  }

  const float sg = (outer_scales != nullptr) ? __ldg(outer_scales + 0) : 1.0f;
  const float su = (outer_scales != nullptr) ? __ldg(outer_scales + 1) : 1.0f;
  auto reduce_mi = [&](int mi) {
    const int r0 = mi * 16;
    const int rows = min(16, cnt - r0);
    if (rows <= 0) {
      return;
    }
    sh.reduce[warp][g][2 * t] = acc_g[mi][0];
    sh.reduce[warp][g][2 * t + 1] = acc_g[mi][1];
    sh.reduce[warp][g + 8][2 * t] = acc_g[mi][2];
    sh.reduce[warp][g + 8][2 * t + 1] = acc_g[mi][3];
    sh.reduce[warp][g][8 + 2 * t] = acc_u[mi][0];
    sh.reduce[warp][g][8 + 2 * t + 1] = acc_u[mi][1];
    sh.reduce[warp][g + 8][8 + 2 * t] = acc_u[mi][2];
    sh.reduce[warp][g + 8][8 + 2 * t + 1] = acc_u[mi][3];
    __syncthreads();
    for (int idx = tid; idx < rows * 8; idx += 256) {
      const int ml = idx >> 3;
      const int nl = idx & 7;
      const int nc = col0 + nl;
      if (nc < N) {
        float gs = 0.0f;
        float us = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
          gs += sh.reduce[ww][ml][nl];
          us += sh.reduce[ww][ml][8 + nl];
        }
        const float ig = s_inv_g[r0 + ml];
        out[static_cast<size_t>(m0 + r0 + ml) * N + nc] =
            __float2bfloat16_rn(hy4_fp4tc_silu_f32(gs * (ig * sg)) * (us * (ig * su)));
      }
    }
  };
  reduce_mi(0);
  if constexpr (M_ITERS == 2) {
    if (cnt > 16) {
      __syncthreads();
      reduce_mi(1);
    }
  }
#endif
}
)cuda"
