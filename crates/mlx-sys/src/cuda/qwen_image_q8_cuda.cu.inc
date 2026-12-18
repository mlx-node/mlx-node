R"cuda(
// ============================================================================
// Qwen-Image-2.1 (qwen-image-2.1-Q8_0.gguf) Direct Fused Q8_0 CUDA Kernels
//
// Pure symmetric Q8_0 weights:
//   - w    : const unsigned int* [N, K/4] (uint8 ^ 0x80 => int8, (q - 128) * s)
//   - w_sc : const __half*       [N, K/32] (group size 32, FP16 scales)
// Per-64 activation quantization (GS = 64) with overflow-proof direct per-64
// group scaling (exact fmaf(x_sc, g_acc, acc), ZERO running-scale division):
//   - xq   : signed char [M, K]
//   - x_sc : float       [M, K/64]
//
// Kernels:
//   0. qi21_q8_xor_sign_u32                       (load-time biased->signed XOR)
//   1. qi21_q8_quantize_x_g64
//   2. qi21_q8_prefill_int8_128x128_g64<SIGNED_W, FUSED_GATED_ADD>
//   3. qi21_q8_prefill_int8_128x64_g64<SIGNED_W, FUSED_GATED_ADD>
//   4. qi21_q8_prefill_int8_gate_up_swiglu_g64<EMIT_I8, SIGNED_W>
//   5. qi21_q8_prefill_bf16_gate_up_swiglu<SIGNED_W>
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>

__device__ __forceinline__ void qi21_cp16(void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async16_cg(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void qi21_cp16_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  ptx_cp_async16_cg_zfill(smem_ptr, glob_ptr, pred);
}

__device__ __forceinline__ void qi21_cp8_ca(void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async8_ca(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void qi21_cp4_ca(void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async4_ca(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void qi21_cp_commit() {
  ptx_cp_commit();
}

template <int N>
__device__ __forceinline__ void qi21_cp_wait() {
  ptx_cp_wait<N>();
}

__device__ __forceinline__ void qi21_ldm4(
    unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4(a0, a1, a2, a3, smem_ptr);
}

__device__ __forceinline__ void qi21_ldm2(
    unsigned int& b0, unsigned int& b1, const void* smem_ptr) {
  ptx_ldmatrix_x2(b0, b1, smem_ptr);
}

__device__ __forceinline__ void qi21_mma_s8_z(
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int& d0, int& d1, int& d2, int& d3) {
  ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
}

__device__ __forceinline__ void qi21_mma_bf16_z(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ void qi21_mma_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  ptx_mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

__device__ __forceinline__ unsigned int qi21_s8x2_to_bf16x2(unsigned int p16) {
  const int v0 = static_cast<int>(static_cast<signed char>(p16 & 0xffu));
  const int v1 = static_cast<int>(static_cast<signed char>((p16 >> 8) & 0xffu));
  const __nv_bfloat162 h =
      __floats2bfloat162_rn(static_cast<float>(v0), static_cast<float>(v1));
  return *reinterpret_cast<const unsigned int*>(&h);
}

__device__ __forceinline__ float qi21_silu_f32(float x) {
  if (x >= 0.0f) {
    return __fdividef(x, 1.0f + __expf(-x));
  }
  const float ex = __expf(x);
  return (ex == 0.0f) ? 0.0f : __fdividef(x * ex, 1.0f + ex);
}

// ---------------------------------------------------------------------------
// 0. Vectorized In-Place Q8_0 Biased (+128) <-> Native Signed INT8 XOR Kernel
//    - 128-bit uint4 vectorized XOR ^ 0x80808080u (load-time conversion)
//    - Grid: min(ceil((n_u32/4) / 256), 65535), Block: 256, Dynamic SMEM: 0.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void qi21_q8_xor_sign_u32(
    unsigned int* __restrict__ w,
    long long n_u32) {
  if (n_u32 <= 0) return;
  const long long tid =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
  if ((reinterpret_cast<unsigned long long>(w) & 15ull) == 0ull) {
    const long long n_u4 = n_u32 >> 2;
    uint4* w4 = reinterpret_cast<uint4*>(w);
    for (long long i = tid; i < n_u4; i += stride) {
      uint4 v = w4[i];
      v.x ^= 0x80808080u;
      v.y ^= 0x80808080u;
      v.z ^= 0x80808080u;
      v.w ^= 0x80808080u;
      w4[i] = v;
    }
    const long long tail_start = n_u4 << 2;
    const long long tail_idx = tail_start + tid;
    if (tail_idx < n_u32) {
      w[tail_idx] ^= 0x80808080u;
    }
  } else {
    for (long long i = tid; i < n_u32; i += stride) {
      w[i] ^= 0x80808080u;
    }
  }
}

// ---------------------------------------------------------------------------
// 1. Per-64 Activation Quantizer (BF16 -> INT8 + FP32 scale, GS=64)
//    - 8 lanes per 64-element group (uint4 load of 8 BF16 -> uint2 store of 8 int8)
//    - Grid: ceil(M * (K / 64) * 8 / 256), Block: 256, Dynamic SMEM: 0.
//    - Requires: M >= 1, K >= 64, K % 64 == 0.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void qi21_q8_quantize_x_g64(
    const nv_bfloat16* __restrict__ x,
    signed char* __restrict__ xq,
    float* __restrict__ x_sc,
    int M, int K) {
  const int units_per_row = K >> 6;
  const long long total_units = static_cast<long long>(M) * units_per_row;
  const long long tid =
      static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long u_id = tid >> 3;
  const int sub = static_cast<int>(tid & 7);
  if (u_id >= total_units) return;

  const uint4 raw = reinterpret_cast<const uint4*>(x)[u_id * 8 + sub];
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(p[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
    const float ax = isnan(f.x) ? __int_as_float(0x7f800000) : fabsf(f.x);
    const float ay = isnan(f.y) ? __int_as_float(0x7f800000) : fabsf(f.y);
    amax = fmaxf(amax, fmaxf(ax, ay));
  }
  const unsigned int mask = __activemask();
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 8));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4, 8));

  uint2 pk = make_uint2(0u, 0u);
  float sc_out = 0.0f;
  if (!isfinite(amax)) {
    sc_out = __int_as_float(0x7fc00000);
  } else if (amax > 1.3e-18f) {
    const float inv = __fdiv_rn(127.0f, amax);
    sc_out = amax * (1.0f / 127.0f);
    int q[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      q[k] = max(-127, min(127, __float2int_rn(v[k] * inv)));
    }
    pk.x = (static_cast<unsigned int>(q[0]) & 0xffu) |
           ((static_cast<unsigned int>(q[1]) & 0xffu) << 8) |
           ((static_cast<unsigned int>(q[2]) & 0xffu) << 16) |
           ((static_cast<unsigned int>(q[3]) & 0xffu) << 24);
    pk.y = (static_cast<unsigned int>(q[4]) & 0xffu) |
           ((static_cast<unsigned int>(q[5]) & 0xffu) << 8) |
           ((static_cast<unsigned int>(q[6]) & 0xffu) << 16) |
           ((static_cast<unsigned int>(q[7]) & 0xffu) << 24);
  }
  reinterpret_cast<uint2*>(xq)[u_id * 8 + sub] = pk;
  if (sub == 0) x_sc[u_id] = sc_out;
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 2. Direct Symmetric Q8_0 INT8 Tensor-Core GEMM -- 128x128x128, Exact GS=64
//    - 512 threads (4x4 warps = 16 warps/SM, <=128 regs, 0 spills!)
//    - 2-stage cp.async16_cg_zfill for x/w + 4-step (32 B) double-buffered
//      cp.async16_cg ScaleBuf for w_sc & x_sc (100% L2 sector utilization!)
//    - Direct per-64 g_acc scaling with warp-shuffle broadcast (ZERO running-scale
//      division overflow, ZERO static SMEM!)
//    - Dynamic SMEM: 2*(16384+16384) + 2*(4096+4096) = 81,920 B. Static: 0 B.
//    - Grid: ceil(M/128) * ceil(N/128), Block: 512.
//    - Requires: M >= 1, N >= 2 && N % 2 == 0, K >= 128 && K % 128 == 0.
// ---------------------------------------------------------------------------
template <bool SIGNED_W, bool FUSED_GATED_ADD>
__global__ __launch_bounds__(512, 1) void qi21_q8_prefill_int8_128x128_g64(
    const signed char* __restrict__ xq,
    const float* __restrict__ x_sc,
    const unsigned int* __restrict__ w,
    const __half* __restrict__ w_sc,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    const nv_bfloat16* __restrict__ residual = nullptr,
    const float* __restrict__ tanh_gate_t = nullptr,
    const float* __restrict__ tanh_gate_0 = nullptr,
    int prefix_len = 0,
    int seq_len = 0) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN = 128;
  constexpr int BK = 128;

  const int num_m_tiles = static_cast<int>((static_cast<long long>(M) + BM - 1) / BM);
  const int num_n_tiles = static_cast<int>((static_cast<long long>(N) + BN - 1) / BN);
  const long long lin = static_cast<long long>(blockIdx.x);
  if (lin >= static_cast<long long>(num_m_tiles) * num_n_tiles) return;

  constexpr int BAND_M = 8;
  const long long tiles_per_band = static_cast<long long>(BAND_M) * num_n_tiles;
  const long long band = lin / tiles_per_band;
  const long long in_band = lin - band * tiles_per_band;
  const int band_m0 = static_cast<int>(band * BAND_M);
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = static_cast<int>(in_band / band_rows);
  const int m_tile =
      band_m0 + static_cast<int>(in_band - static_cast<long long>(n_tile) * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  const int k_groups = K >> 5;
  const int units = K >> 6;
  const int k_steps = K / BK;
  const size_t stride_u4 = static_cast<size_t>(K) >> 4;

  const bool sc_fast16 = ((K & 255) == 0) &&
      (((reinterpret_cast<unsigned long long>(w_sc) |
         reinterpret_cast<unsigned long long>(x_sc)) & 15ull) == 0ull);

  struct Stage {
    alignas(16) uint4 x[BM][8];
    alignas(16) uint4 w[BN][8];
  };
  struct ScaleBuf {
    alignas(16) __half wsc[2][BN][8];
    alignas(16) float xsc[2][BM][4];
  };
  extern __shared__ unsigned char dyn_smem[];
  Stage* smem = reinterpret_cast<Stage*>(dyn_smem);
  ScaleBuf* scbuf = reinterpret_cast<ScaleBuf*>(dyn_smem + 2 * sizeof(Stage));

  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  auto load_stage = [&](int st, int step) {
    const size_t c_u4 = static_cast<size_t>(step) * 8;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 512;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + r;
      const int gn = n0 + r;
      qi21_cp16_zfill(
          &smem[st].x[r][c ^ (r & 7)],
          xq_u4 + static_cast<size_t>(min(gm, M - 1)) * stride_u4 + c_u4 + c,
          gm < M);
      qi21_cp16_zfill(
          &smem[st].w[r][c ^ (r & 7)],
          w_u4 + static_cast<size_t>(min(gn, N - 1)) * stride_u4 + c_u4 + c,
          gn < N);
    }
    if ((step & 3) == 0) {
      const int sb = (step >> 2) & 1;
      const int p = (tid >> 7) & 1;
      const int r = tid & 127;
      const int stp = step + p * 2;
      if (tid < 256) {
        const int gn = n0 + r;
        if (gn < N && stp < k_steps) {
          const __half* src =
              w_sc + static_cast<size_t>(gn) * k_groups + static_cast<size_t>(stp) * 4;
          if (sc_fast16 && (stp + 1 < k_steps)) {
            qi21_cp16(&scbuf[sb].wsc[p][r][0], src);
          } else {
            const int cnt = (stp + 1 < k_steps) ? 8 : 4;
            for (int k = 0; k < cnt; ++k) scbuf[sb].wsc[p][r][k] = src[k];
          }
        } else {
          *reinterpret_cast<uint4*>(&scbuf[sb].wsc[p][r][0]) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        const int gm = m0 + r;
        if (gm < M && stp < k_steps) {
          const float* src =
              x_sc + static_cast<size_t>(gm) * units + static_cast<size_t>(stp) * 2;
          if (sc_fast16 && (stp + 1 < k_steps)) {
            qi21_cp16(&scbuf[sb].xsc[p][r][0], src);
          } else {
            scbuf[sb].xsc[p][r][0] = src[0];
            scbuf[sb].xsc[p][r][1] = src[1];
            if (stp + 1 < k_steps) {
              scbuf[sb].xsc[p][r][2] = src[2];
              scbuf[sb].xsc[p][r][3] = src[3];
            }
          }
        } else {
          *reinterpret_cast<uint4*>(&scbuf[sb].xsc[p][r][0]) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    qi21_cp_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  if (k_steps > 0) load_stage(0, 0);

  const int ld_a_r = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r = lane & 7;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int cur = step & 1;
    const int nxt = step + 1;
    const int sb = (step >> 2) & 1;
    const int in_ch = step & 3;
    const int p = in_ch >> 1;
    const int sh_off = (in_ch & 1) * 4;
    const int xs_off = (in_ch & 1) * 2;

    qi21_cp_wait<0>();
    __syncthreads();
    if (nxt < k_steps) load_stage(nxt & 1, nxt);

#pragma unroll 1
    for (int hg = 0; hg < 2; ++hg) {
      const float xsc_l = scbuf[sb].xsc[p][wm * 32 + lane][xs_off + hg];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float g_acc[4][4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int h = hg * 2 + sub;
          unsigned int a0, a1, a2, a3;
          const int r = ld_a_r + i * 16;
          qi21_ldm4(
              a0, a1, a2, a3, &smem[cur].x[r][(h * 2 + ld_a_c) ^ (r & 7)]);
          unsigned int b[4][2];
          float ws[4][2];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nr = wn * 32 + j * 8;
            const int br = nr + ld_b_r;
            qi21_ldm2(
                b[j][0], b[j][1], &smem[cur].w[br][(h * 2 + ld_b_c) ^ (br & 7)]);
            if constexpr (!SIGNED_W) {
              b[j][0] ^= 0x80808080u;
              b[j][1] ^= 0x80808080u;
            }
            ws[j][0] = __half2float(scbuf[sb].wsc[p][nr + 2 * t][sh_off + h]);
            ws[j][1] = __half2float(scbuf[sb].wsc[p][nr + 2 * t + 1][sh_off + h]);
          }
          int c[4][4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            qi21_mma_s8_z(a0, a1, a2, a3, b[j][0], b[j][1],
                          c[j][0], c[j][1], c[j][2], c[j][3]);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (sub == 0) {
              g_acc[j][0] = ws[j][0] * static_cast<float>(c[j][0]);
              g_acc[j][1] = ws[j][1] * static_cast<float>(c[j][1]);
              g_acc[j][2] = ws[j][0] * static_cast<float>(c[j][2]);
              g_acc[j][3] = ws[j][1] * static_cast<float>(c[j][3]);
            } else {
              g_acc[j][0] = fmaf(ws[j][0], static_cast<float>(c[j][0]), g_acc[j][0]);
              g_acc[j][1] = fmaf(ws[j][1], static_cast<float>(c[j][1]), g_acc[j][1]);
              g_acc[j][2] = fmaf(ws[j][0], static_cast<float>(c[j][2]), g_acc[j][2]);
              g_acc[j][3] = fmaf(ws[j][1], static_cast<float>(c[j][3]), g_acc[j][3]);
            }
          }
        }
        const float xs0 = __shfl_sync(0xffffffffu, xsc_l, g + i * 16);
        const float xs1 = __shfl_sync(0xffffffffu, xsc_l, g + i * 16 + 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j][0] = fmaf(xs0, g_acc[j][0], acc[i][j][0]);
          acc[i][j][1] = fmaf(xs0, g_acc[j][1], acc[i][j][1]);
          acc[i][j][2] = fmaf(xs1, g_acc[j][2], acc[i][j][2]);
          acc[i][j][3] = fmaf(xs1, g_acc[j][3], acc[i][j][3]);
        }
      }
    }
  }
  qi21_cp_wait<0>();
)cuda"
R"cuda(
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int rl0 = wm * 32 + i * 16 + g;
    const long long r0 = static_cast<long long>(m0) + rl0;
    const long long r1 = r0 + 8;
    if constexpr (FUSED_GATED_ADD) {
      const float* g_ptr0 = tanh_gate_t;
      const float* g_ptr1 = tanh_gate_t;
      if (tanh_gate_0 != nullptr && prefix_len > 0 && seq_len > 0) {
        const unsigned int u_seq = static_cast<unsigned int>(seq_len);
        const unsigned int u_pre = static_cast<unsigned int>(prefix_len);
        if (r0 < M && (static_cast<unsigned int>(r0) % u_seq) < u_pre) {
          g_ptr0 = tanh_gate_0;
        }
        if (r1 < M && (static_cast<unsigned int>(r1) % u_seq) < u_pre) {
          g_ptr1 = tanh_gate_0;
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const long long col = static_cast<long long>(n0) + wn * 32 + j * 8 + 2 * t;
        if (col < N) {
          if (r0 < M) {
            const __nv_bfloat162 res = *reinterpret_cast<const __nv_bfloat162*>(
                residual + static_cast<size_t>(r0) * N + col);
            const float2 rf = __bfloat1622float2(res);
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r0) * N + col) =
                __floats2bfloat162_rn(
                    rf.x + g_ptr0[col] * acc[i][j][0],
                    rf.y + g_ptr0[col + 1] * acc[i][j][1]);
          }
          if (r1 < M) {
            const __nv_bfloat162 res = *reinterpret_cast<const __nv_bfloat162*>(
                residual + static_cast<size_t>(r1) * N + col);
            const float2 rf = __bfloat1622float2(res);
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r1) * N + col) =
                __floats2bfloat162_rn(
                    rf.x + g_ptr1[col] * acc[i][j][2],
                    rf.y + g_ptr1[col + 1] * acc[i][j][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const long long col = static_cast<long long>(n0) + wn * 32 + j * 8 + 2 * t;
        if (col < N) {
          if (r0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r0) * N + col) =
                __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
          }
          if (r1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r1) * N + col) =
                __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
          }
        }
      }
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 3. Direct Symmetric Q8_0 INT8 Tensor-Core GEMM -- 128x64x64, Exact GS=64
//    - 3-stage cp.async, 39,168 B STATIC SMEM (2 CTAs/SM, 0 dynamic SMEM!)
//    - Direct per-64 g_acc scaling with warp-shuffle broadcast (ZERO running-scale
//      division overflow!)
//    - Optimal for N=64 (proj_out) and small M / low tile counts.
//    - Grid: ceil(M/128) * ceil(N/64), Block: 256, Dynamic SMEM: 0.
//    - Requires: M >= 1, N >= 2 && N % 2 == 0, K >= 64 && K % 64 == 0.
// ---------------------------------------------------------------------------
template <bool SIGNED_W, bool FUSED_GATED_ADD>
__global__ __launch_bounds__(256, 2) void qi21_q8_prefill_int8_128x64_g64(
    const signed char* __restrict__ xq,
    const float* __restrict__ x_sc,
    const unsigned int* __restrict__ w,
    const __half* __restrict__ w_sc,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K,
    const nv_bfloat16* __restrict__ residual = nullptr,
    const float* __restrict__ tanh_gate_t = nullptr,
    const float* __restrict__ tanh_gate_0 = nullptr,
    int prefix_len = 0,
    int seq_len = 0) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN = 64;
  constexpr int STAGES = 3;

  const int num_m_tiles = static_cast<int>((static_cast<long long>(M) + BM - 1) / BM);
  const int num_n_tiles = static_cast<int>((static_cast<long long>(N) + BN - 1) / BN);
  const long long lin = static_cast<long long>(blockIdx.x);
  if (lin >= static_cast<long long>(num_m_tiles) * num_n_tiles) return;

  constexpr int BAND_M = 4;
  const long long tiles_per_band = static_cast<long long>(BAND_M) * num_n_tiles;
  const long long band = lin / tiles_per_band;
  const long long in_band = lin - band * tiles_per_band;
  const int band_m0 = static_cast<int>(band * BAND_M);
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = static_cast<int>(in_band / band_rows);
  const int m_tile =
      band_m0 + static_cast<int>(in_band - static_cast<long long>(n_tile) * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  const int k_groups = K >> 5;
  const int units = K >> 6;
  const int k_steps = K >> 6;
  const size_t stride_u4 = static_cast<size_t>(K) >> 4;

  struct Stage {
    alignas(16) uint4 x[BM][4];
    alignas(16) uint4 w[BN][4];
    alignas(16) __half wsc[BN][2];
    alignas(16) float xsc[BM];
  };
  __shared__ Stage smem[STAGES];

  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);

  auto load_stage = [&](int st, int step) {
    const int c_u4 = step * 4;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const bool ok_m = (r < M - m0);
      const size_t gm = ok_m ? (static_cast<size_t>(m0) + r) : static_cast<size_t>(M - 1);
      uint4* dst = &smem[st].x[r][c ^ (r & 3)];
      qi21_cp16_zfill(dst, xq_u4 + gm * stride_u4 + c_u4 + c, ok_m);
    }
    {
      const int r = tid >> 2;
      const int c = tid & 3;
      const bool ok_n = (r < N - n0);
      const size_t gn = ok_n ? (static_cast<size_t>(n0) + r) : static_cast<size_t>(N - 1);
      uint4* dst = &smem[st].w[r][c ^ (r & 3)];
      qi21_cp16_zfill(dst, w_u4 + gn * stride_u4 + c_u4 + c, ok_n);
    }
    if (tid < BN) {
      if (tid < N - n0) {
        qi21_cp4_ca(
            &smem[st].wsc[tid][0],
            w_sc + (static_cast<size_t>(n0) + tid) * k_groups +
                static_cast<size_t>(step) * 2);
      } else {
        *reinterpret_cast<unsigned int*>(&smem[st].wsc[tid][0]) = 0u;
      }
    } else if (tid >= 128) {
      const int r = tid - 128;
      if (r < M - m0) {
        qi21_cp4_ca(
            &smem[st].xsc[r],
            x_sc + (static_cast<size_t>(m0) + r) * units + static_cast<size_t>(step));
      } else {
        smem[st].xsc[r] = 0.0f;
      }
    }
    qi21_cp_commit();
  };

  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_steps) load_stage(s, s);
  }

  const int ld_a_r = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r = lane & 7;
  const int ld_b_c = (lane >> 3) & 1;

  int cur = 0;
  int nxt_st = STAGES - 1;
#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int nxt = step + STAGES - 1;
    if (step + 1 < k_steps) {
      qi21_cp_wait<STAGES - 2>();
    } else {
      qi21_cp_wait<0>();
    }
    __syncthreads();
    if (nxt < k_steps) load_stage(nxt_st, nxt);

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int r = ld_a_r + i * 16;
      float g00, g01, g02, g03, g10, g11, g12, g13;
#pragma unroll 1
      for (int h = 0; h < 2; ++h) {
        unsigned int a0, a1, a2, a3;
        qi21_ldm4(
            a0, a1, a2, a3, &smem[cur].x[r][(h * 2 + ld_a_c) ^ (r & 3)]);
        unsigned int b00, b01, b10, b11;
        const int nr0 = wn * 16;
        const int nr1 = nr0 + 8;
        const int br0 = nr0 + ld_b_r;
        const int br1 = nr1 + ld_b_r;
        qi21_ldm2(b00, b01, &smem[cur].w[br0][(h * 2 + ld_b_c) ^ (br0 & 3)]);
        qi21_ldm2(b10, b11, &smem[cur].w[br1][(h * 2 + ld_b_c) ^ (br1 & 3)]);
        if constexpr (!SIGNED_W) {
          b00 ^= 0x80808080u;
          b01 ^= 0x80808080u;
          b10 ^= 0x80808080u;
          b11 ^= 0x80808080u;
        }
        const float ws00 = __half2float(smem[cur].wsc[nr0 + 2 * t][h]);
        const float ws01 = __half2float(smem[cur].wsc[nr0 + 2 * t + 1][h]);
        const float ws10 = __half2float(smem[cur].wsc[nr1 + 2 * t][h]);
        const float ws11 = __half2float(smem[cur].wsc[nr1 + 2 * t + 1][h]);
        int c0[4], c1[4];
        qi21_mma_s8_z(a0, a1, a2, a3, b00, b01, c0[0], c0[1], c0[2], c0[3]);
        qi21_mma_s8_z(a0, a1, a2, a3, b10, b11, c1[0], c1[1], c1[2], c1[3]);
        if (h == 0) {
          g00 = ws00 * static_cast<float>(c0[0]);
          g01 = ws01 * static_cast<float>(c0[1]);
          g02 = ws00 * static_cast<float>(c0[2]);
          g03 = ws01 * static_cast<float>(c0[3]);
          g10 = ws10 * static_cast<float>(c1[0]);
          g11 = ws11 * static_cast<float>(c1[1]);
          g12 = ws10 * static_cast<float>(c1[2]);
          g13 = ws11 * static_cast<float>(c1[3]);
        } else {
          g00 = fmaf(ws00, static_cast<float>(c0[0]), g00);
          g01 = fmaf(ws01, static_cast<float>(c0[1]), g01);
          g02 = fmaf(ws00, static_cast<float>(c0[2]), g02);
          g03 = fmaf(ws01, static_cast<float>(c0[3]), g03);
          g10 = fmaf(ws10, static_cast<float>(c1[0]), g10);
          g11 = fmaf(ws11, static_cast<float>(c1[1]), g11);
          g12 = fmaf(ws10, static_cast<float>(c1[2]), g12);
          g13 = fmaf(ws11, static_cast<float>(c1[3]), g13);
        }
      }
      const float xs0 = smem[cur].xsc[wm * 64 + i * 16 + g];
      const float xs1 = smem[cur].xsc[wm * 64 + i * 16 + g + 8];
      acc[i][0][0] = fmaf(xs0, g00, acc[i][0][0]);
      acc[i][0][1] = fmaf(xs0, g01, acc[i][0][1]);
      acc[i][0][2] = fmaf(xs1, g02, acc[i][0][2]);
      acc[i][0][3] = fmaf(xs1, g03, acc[i][0][3]);
      acc[i][1][0] = fmaf(xs0, g10, acc[i][1][0]);
      acc[i][1][1] = fmaf(xs0, g11, acc[i][1][1]);
      acc[i][1][2] = fmaf(xs1, g12, acc[i][1][2]);
      acc[i][1][3] = fmaf(xs1, g13, acc[i][1][3]);
    }
    if (++cur == STAGES) cur = 0;
    if (++nxt_st == STAGES) nxt_st = 0;
  }
  qi21_cp_wait<0>();
)cuda"
R"cuda(
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rl0 = wm * 64 + i * 16 + g;
    const long long r0 = static_cast<long long>(m0) + rl0;
    const long long r1 = r0 + 8;
    if constexpr (FUSED_GATED_ADD) {
      const float* g_ptr0 = tanh_gate_t;
      const float* g_ptr1 = tanh_gate_t;
      if (tanh_gate_0 != nullptr && prefix_len > 0 && seq_len > 0) {
        const unsigned int u_seq = static_cast<unsigned int>(seq_len);
        const unsigned int u_pre = static_cast<unsigned int>(prefix_len);
        if (r0 < M && (static_cast<unsigned int>(r0) % u_seq) < u_pre) {
          g_ptr0 = tanh_gate_0;
        }
        if (r1 < M && (static_cast<unsigned int>(r1) % u_seq) < u_pre) {
          g_ptr1 = tanh_gate_0;
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const long long col = static_cast<long long>(n0) + wn * 16 + j * 8 + 2 * t;
        if (col < N) {
          if (r0 < M) {
            const __nv_bfloat162 res = *reinterpret_cast<const __nv_bfloat162*>(
                residual + static_cast<size_t>(r0) * N + col);
            const float2 rf = __bfloat1622float2(res);
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r0) * N + col) =
                __floats2bfloat162_rn(
                    rf.x + g_ptr0[col] * acc[i][j][0],
                    rf.y + g_ptr0[col + 1] * acc[i][j][1]);
          }
          if (r1 < M) {
            const __nv_bfloat162 res = *reinterpret_cast<const __nv_bfloat162*>(
                residual + static_cast<size_t>(r1) * N + col);
            const float2 rf = __bfloat1622float2(res);
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r1) * N + col) =
                __floats2bfloat162_rn(
                    rf.x + g_ptr1[col] * acc[i][j][2],
                    rf.y + g_ptr1[col + 1] * acc[i][j][3]);
          }
        }
      }
    } else {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const long long col = static_cast<long long>(n0) + wn * 16 + j * 8 + 2 * t;
        if (col < N) {
          if (r0 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r0) * N + col) =
                __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
          }
          if (r1 < M) {
            *reinterpret_cast<__nv_bfloat162*>(
                out + static_cast<size_t>(r1) * N + col) =
                __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
          }
        }
      }
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 4. Fused Gate+Up Symmetric Q8_0 IMMA + SwiGLU (+ Per-64 INT8 or BF16 Out)
//    - 512 threads (4x4 warps = 16 warps/SM, <=128 regs, 0 spills!)
//    - BM=128, BN_HALF=64 (1 output 64-col group/CTA), BK=128, 2-stage cp.async
//    - 4-step (32 B) double-buffered ScaleBuf + direct per-64 g_acc scaling!
//    - 1-sync ALL-512-thread epilogue: reuses dyn_smem as ep_g[128][65] +
//      ep_u[128][65] (66,560 B <= 81,920 B), then all 512 threads run SwiGLU
//      + per-64 quantization (or BF16 store) in parallel!
//    - Dynamic SMEM: 81,920 B. Static SMEM: 0 B.
//    - Grid: ceil(M/128) * (N/64), Block: 512.
//    - Requires: M >= 1, N >= 64 && N % 64 == 0, K >= 128 && K % 128 == 0.
// ---------------------------------------------------------------------------
template <bool EMIT_I8, bool SIGNED_W = false>
__global__ __launch_bounds__(512, 1) void qi21_q8_prefill_int8_gate_up_swiglu_g64(
    const signed char* __restrict__ xq,
    const float* __restrict__ x_sc,
    const unsigned int* __restrict__ w_gate,
    const __half* __restrict__ ws_gate,
    const unsigned int* __restrict__ w_up,
    const __half* __restrict__ ws_up,
    signed char* __restrict__ out_xq,
    float* __restrict__ out_x_sc,
    nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN_HALF = 64;
  constexpr int BN = 128;
  constexpr int BK = 128;

  const int num_m_tiles = static_cast<int>((static_cast<long long>(M) + BM - 1) / BM);
  const int num_n_tiles = N / BN_HALF;
  const long long lin = static_cast<long long>(blockIdx.x);
  if (lin >= static_cast<long long>(num_m_tiles) * num_n_tiles) return;

  constexpr int BAND_M = 8;
  const long long tiles_per_band = static_cast<long long>(BAND_M) * num_n_tiles;
  const long long band = lin / tiles_per_band;
  const long long in_band = lin - band * tiles_per_band;
  const int band_m0 = static_cast<int>(band * BAND_M);
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = static_cast<int>(in_band / band_rows);
  const int m_tile =
      band_m0 + static_cast<int>(in_band - static_cast<long long>(n_tile) * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN_HALF;
  const int k_groups = K >> 5;
  const int units = K >> 6;
  const int k_steps = K / BK;
  const size_t stride_u4 = static_cast<size_t>(K) >> 4;

  const unsigned long long ws_bits =
      reinterpret_cast<unsigned long long>(ws_gate) |
      reinterpret_cast<unsigned long long>(ws_up);
  const bool wsc_aligned16 = ((K & 255) == 0) && ((ws_bits & 15ull) == 0ull);
  const bool wsc_aligned8 = ((ws_bits & 7ull) == 0ull);
  const bool xsc_aligned16 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(x_sc) & 15ull) == 0ull);
  const bool xsc_aligned8 =
      ((reinterpret_cast<unsigned long long>(x_sc) & 7ull) == 0ull);

  struct Stage {
    alignas(16) uint4 x[BM][8];
    alignas(16) uint4 w[BN][8];
  };
  struct ScaleBuf {
    alignas(16) __half wsc[2][BN][8];
    alignas(16) float xsc[2][BM][4];
  };
  extern __shared__ unsigned char dyn_smem[];
  Stage* smem = reinterpret_cast<Stage*>(dyn_smem);
  ScaleBuf* scbuf = reinterpret_cast<ScaleBuf*>(dyn_smem + 2 * sizeof(Stage));

  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* w_gate_u4 = reinterpret_cast<const uint4*>(w_gate);
  const uint4* w_up_u4 = reinterpret_cast<const uint4*>(w_up);

  auto load_stage = [&](int st, int step) {
    const size_t c_u4 = static_cast<size_t>(step) * 8;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 512;
      const int r = idx >> 3;
      const int c = idx & 7;
      const long long gm = static_cast<long long>(m0) + r;
      uint4* dst = &smem[st].x[r][c ^ (r & 7)];
      qi21_cp16_zfill(
          dst,
          xq_u4 + static_cast<size_t>(min(gm, static_cast<long long>(M - 1))) * stride_u4 +
              c_u4 + c,
          gm < M);
    }
    {
      const int r = tid >> 3;
      const int c = tid & 7;
      const long long gn = static_cast<long long>(n0) + r;
      uint4* dst = &smem[st].w[r][c ^ (r & 7)];
      qi21_cp16_zfill(
          dst,
          w_gate_u4 + static_cast<size_t>(min(gn, static_cast<long long>(N - 1))) * stride_u4 +
              c_u4 + c,
          gn < N);
    }
    {
      const int r = (tid >> 3) + BN_HALF;
      const int c = tid & 7;
      const long long gn = static_cast<long long>(n0) + (tid >> 3);
      uint4* dst = &smem[st].w[r][c ^ (r & 7)];
      qi21_cp16_zfill(
          dst,
          w_up_u4 + static_cast<size_t>(min(gn, static_cast<long long>(N - 1))) * stride_u4 +
              c_u4 + c,
          gn < N);
    }
    if ((step & 3) == 0) {
      const int sb = (step >> 2) & 1;
      if (tid < 256) {
        const int p = tid >> 7;
        const int r = tid & 127;
        const __half* ws_src = (r >= BN_HALF) ? ws_up : ws_gate;
        const long long gn = static_cast<long long>(n0) + (r & 63);
        const int stp = step + p * 2;
        if (gn < N && stp < k_steps) {
          const __half* src =
              ws_src + static_cast<size_t>(gn) * k_groups + static_cast<size_t>(stp) * 4;
          if (wsc_aligned16 && (stp + 1 < k_steps)) {
            qi21_cp16(&scbuf[sb].wsc[p][r][0], src);
          } else if (wsc_aligned8) {
            qi21_cp8_ca(&scbuf[sb].wsc[p][r][0], src);
            if (stp + 1 < k_steps) qi21_cp8_ca(&scbuf[sb].wsc[p][r][4], src + 4);
          } else {
            const int cnt = (stp + 1 < k_steps) ? 8 : 4;
            for (int k = 0; k < cnt; ++k) scbuf[sb].wsc[p][r][k] = src[k];
          }
        } else {
          *reinterpret_cast<uint4*>(&scbuf[sb].wsc[p][r][0]) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        const int xidx = tid - 256;
        const int p = xidx >> 7;
        const int r = xidx & 127;
        const long long gm = static_cast<long long>(m0) + r;
        const int stp = step + p * 2;
        if (gm < M && stp < k_steps) {
          const float* src =
              x_sc + static_cast<size_t>(gm) * units + static_cast<size_t>(stp) * 2;
          if (xsc_aligned16 && (stp + 1 < k_steps)) {
            qi21_cp16(&scbuf[sb].xsc[p][r][0], src);
          } else if (xsc_aligned8) {
            qi21_cp8_ca(&scbuf[sb].xsc[p][r][0], src);
            if (stp + 1 < k_steps) qi21_cp8_ca(&scbuf[sb].xsc[p][r][2], src + 2);
          } else {
            scbuf[sb].xsc[p][r][0] = src[0];
            scbuf[sb].xsc[p][r][1] = src[1];
            if (stp + 1 < k_steps) {
              scbuf[sb].xsc[p][r][2] = src[2];
              scbuf[sb].xsc[p][r][3] = src[3];
            }
          }
        } else {
          *reinterpret_cast<uint4*>(&scbuf[sb].xsc[p][r][0]) =
              make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    qi21_cp_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  if (k_steps > 0) load_stage(0, 0);

  const int ld_a_r = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r = lane & 7;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int cur = step & 1;
    const int nxt = step + 1;
    const int sb = (step >> 2) & 1;
    const int in_ch = step & 3;
    const int p = in_ch >> 1;
    const int sh_off = (in_ch & 1) * 4;
    const int xs_off = (in_ch & 1) * 2;

    qi21_cp_wait<0>();
    __syncthreads();
    if (nxt < k_steps) load_stage(nxt & 1, nxt);

#pragma unroll 1
    for (int hg = 0; hg < 2; ++hg) {
      const float xsc_l = scbuf[sb].xsc[p][wm * 32 + lane][xs_off + hg];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float g_acc[4][4];
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int h = hg * 2 + sub;
          unsigned int a0, a1, a2, a3;
          const int r = ld_a_r + i * 16;
          qi21_ldm4(
              a0, a1, a2, a3, &smem[cur].x[r][(h * 2 + ld_a_c) ^ (r & 7)]);
          unsigned int b[4][2];
          float ws[4][2];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int nr = wn * 32 + j * 8;
            const int br = nr + ld_b_r;
            qi21_ldm2(
                b[j][0], b[j][1], &smem[cur].w[br][(h * 2 + ld_b_c) ^ (br & 7)]);
            if constexpr (!SIGNED_W) {
              b[j][0] ^= 0x80808080u;
              b[j][1] ^= 0x80808080u;
            }
            ws[j][0] = __half2float(scbuf[sb].wsc[p][nr + 2 * t][sh_off + h]);
            ws[j][1] = __half2float(scbuf[sb].wsc[p][nr + 2 * t + 1][sh_off + h]);
          }
          int c[4][4];
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            qi21_mma_s8_z(a0, a1, a2, a3, b[j][0], b[j][1],
                          c[j][0], c[j][1], c[j][2], c[j][3]);
          }
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            if (sub == 0) {
              g_acc[j][0] = ws[j][0] * static_cast<float>(c[j][0]);
              g_acc[j][1] = ws[j][1] * static_cast<float>(c[j][1]);
              g_acc[j][2] = ws[j][0] * static_cast<float>(c[j][2]);
              g_acc[j][3] = ws[j][1] * static_cast<float>(c[j][3]);
            } else {
              g_acc[j][0] = fmaf(ws[j][0], static_cast<float>(c[j][0]), g_acc[j][0]);
              g_acc[j][1] = fmaf(ws[j][1], static_cast<float>(c[j][1]), g_acc[j][1]);
              g_acc[j][2] = fmaf(ws[j][0], static_cast<float>(c[j][2]), g_acc[j][2]);
              g_acc[j][3] = fmaf(ws[j][1], static_cast<float>(c[j][3]), g_acc[j][3]);
            }
          }
        }
        const float xs0 = __shfl_sync(0xffffffffu, xsc_l, g + i * 16);
        const float xs1 = __shfl_sync(0xffffffffu, xsc_l, g + i * 16 + 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j][0] = fmaf(xs0, g_acc[j][0], acc[i][j][0]);
          acc[i][j][1] = fmaf(xs0, g_acc[j][1], acc[i][j][1]);
          acc[i][j][2] = fmaf(xs1, g_acc[j][2], acc[i][j][2]);
          acc[i][j][3] = fmaf(xs1, g_acc[j][3], acc[i][j][3]);
        }
      }
    }
  }
  qi21_cp_wait<0>();
  __syncthreads();
)cuda"
R"cuda(
  // Reuse dyn_smem as ep_g[128][65] + ep_u[128][65] (66,560 B <= 81,920 B)
  // All 512 threads write gate & up in parallel, 1 sync, then all 512 run SwiGLU!
  float (*ep_g)[65] = reinterpret_cast<float (*)[65]>(dyn_smem);
  float (*ep_u)[65] =
      reinterpret_cast<float (*)[65]>(dyn_smem + BM * 65 * sizeof(float));
  float (*ep_dst)[65] = (wn < 2) ? ep_g : ep_u;
  const int wn_l = wn & 1;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int rl0 = wm * 32 + i * 16 + g;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = wn_l * 32 + j * 8 + 2 * t;
      ep_dst[rl0][c] = acc[i][j][0];
      ep_dst[rl0][c + 1] = acc[i][j][1];
      ep_dst[rl0 + 8][c] = acc[i][j][2];
      ep_dst[rl0 + 8][c + 1] = acc[i][j][3];
    }
  }
  __syncthreads();

#pragma unroll
  for (int p = 0; p < 2; ++p) {
    const int rl = p * 64 + (tid >> 3);
    const int sub = tid & 7;
    const long long gm = static_cast<long long>(m0) + rl;
    if (gm < M) {
      const float* gp = &ep_g[rl][sub * 8];
      const float* up = &ep_u[rl][sub * 8];
      float v[8];
      if constexpr (EMIT_I8) {
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          v[k] = __bfloat162float(__float2bfloat16(qi21_silu_f32(gp[k]) * up[k]));
          const float av = isnan(v[k]) ? __int_as_float(0x7f800000) : fabsf(v[k]);
          amax = fmaxf(amax, av);
        }
        const unsigned int mask = __activemask();
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 8));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 8));
        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, 4, 8));
        uint2 pk = make_uint2(0u, 0u);
        float sc_out = 0.0f;
        if (!isfinite(amax)) {
          sc_out = __int_as_float(0x7fc00000);
        } else if (amax > 1.3e-18f) {
          const float inv = __fdiv_rn(127.0f, amax);
          sc_out = amax * (1.0f / 127.0f);
          int q[8];
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            q[k] = max(-127, min(127, __float2int_rn(v[k] * inv)));
          }
          pk.x = (static_cast<unsigned int>(q[0]) & 0xffu) |
                 ((static_cast<unsigned int>(q[1]) & 0xffu) << 8) |
                 ((static_cast<unsigned int>(q[2]) & 0xffu) << 16) |
                 ((static_cast<unsigned int>(q[3]) & 0xffu) << 24);
          pk.y = (static_cast<unsigned int>(q[4]) & 0xffu) |
                 ((static_cast<unsigned int>(q[5]) & 0xffu) << 8) |
                 ((static_cast<unsigned int>(q[6]) & 0xffu) << 16) |
                 ((static_cast<unsigned int>(q[7]) & 0xffu) << 24);
        }
        reinterpret_cast<uint2*>(out_xq + static_cast<size_t>(gm) * N + n0)[sub] = pk;
        if (sub == 0) {
          out_x_sc[static_cast<size_t>(gm) * (N >> 6) + n_tile] = sc_out;
        }
      } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          v[k] = qi21_silu_f32(gp[k]) * up[k];
        }
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
        op[0] = __floats2bfloat162_rn(v[0], v[1]);
        op[1] = __floats2bfloat162_rn(v[2], v[3]);
        op[2] = __floats2bfloat162_rn(v[4], v[5]);
        op[3] = __floats2bfloat162_rn(v[6], v[7]);
        reinterpret_cast<uint4*>(out_bf16 + static_cast<size_t>(gm) * N + n0)[sub] =
            out_v;
      }
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5. Direct Fused Symmetric Q8_0 BF16 Tensor-Core Gate+Up + SwiGLU -> BF16
//    - Zero X quantization (for MLX_QWEN_IMAGE_INT8_ACT=0).
//    - BM=128, BN_PAIR=64 (32 gate + 32 up), BK=32, 3-stage static SMEM.
//    - Union SMEM = 31,104 B (~30.4 KB, 2 CTAs/SM, 0 dynamic SMEM!).
//    - Grid: ceil(M/128) * (N/32), Block: 256, Dynamic SMEM: 0.
//    - Requires: M >= 1, N >= 32 && N % 32 == 0, K >= 32 && K % 32 == 0.
// ---------------------------------------------------------------------------
template <bool SIGNED_W>
__global__ __launch_bounds__(256, 2) void qi21_q8_prefill_bf16_gate_up_swiglu(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w_gate,
    const __half* __restrict__ ws_gate,
    const unsigned int* __restrict__ w_up,
    const __half* __restrict__ ws_up,
    nv_bfloat16* __restrict__ out_bf16,
    int M, int N, int K) {
  if (M <= 0 || N <= 0 || K <= 0) return;
  constexpr int BM = 128;
  constexpr int BN_HALF = 32;
  constexpr int BN_PAIR = 64;
  constexpr int STAGES = 3;

  const int num_m_tiles = static_cast<int>((static_cast<long long>(M) + BM - 1) / BM);
  const int num_n_tiles = N / BN_HALF;
  const long long lin = static_cast<long long>(blockIdx.x);
  if (lin >= static_cast<long long>(num_m_tiles) * num_n_tiles) return;

  constexpr int BAND_M = 4;
  const long long tiles_per_band = static_cast<long long>(BAND_M) * num_n_tiles;
  const long long band = lin / tiles_per_band;
  const long long in_band = lin - band * tiles_per_band;
  const int band_m0 = static_cast<int>(band * BAND_M);
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = static_cast<int>(in_band / band_rows);
  const int m_tile =
      band_m0 + static_cast<int>(in_band - static_cast<long long>(n_tile) * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) return;

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN_HALF;
  const int k_groups = K >> 5;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;

  struct Stage {
    alignas(16) uint4 x[BM][4];
    alignas(16) uint4 w[BN_PAIR][2];
    alignas(16) __half wsc[BN_PAIR];
  };
  union SmemU {
    Stage st[STAGES];
    float ep[BM][BN_HALF + 1];
  };
  __shared__ SmemU smem_u;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const uint4* w_gate_u4 = reinterpret_cast<const uint4*>(w_gate);
  const uint4* w_up_u4 = reinterpret_cast<const uint4*>(w_up);

  auto load_stage = [&](int s_idx, int grp) {
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const long long gm = static_cast<long long>(m0) + r;
      uint4* dst = &smem_u.st[s_idx].x[r][c ^ (r & 3)];
      if (gm < M) {
        qi21_cp16(
            dst,
            x_u4 + static_cast<size_t>(gm) * x_stride_u4 +
                static_cast<size_t>(grp) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (tid < 128) {
      const int r = tid >> 1;
      const int c = tid & 1;
      const bool is_up = (r >= BN_HALF);
      const long long gn = static_cast<long long>(n0) + (r & 31);
      const uint4* w_src = is_up ? w_up_u4 : w_gate_u4;
      if (gn < N) {
        qi21_cp16(
            &smem_u.st[s_idx].w[r][c],
            w_src + static_cast<size_t>(gn) * w_stride_u4 +
                static_cast<size_t>(grp) * 2 + c);
      } else {
        smem_u.st[s_idx].w[r][c] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else if (tid < 192) {
      const int r = tid - 128;
      const bool is_up = (r >= BN_HALF);
      const long long gn = static_cast<long long>(n0) + (r & 31);
      const __half* ws_src = is_up ? ws_up : ws_gate;
      smem_u.st[s_idx].wsc[r] =
          (gn < N) ? ws_src[static_cast<size_t>(gn) * k_groups + static_cast<size_t>(grp)]
                   : __float2half(0.0f);
    }
    qi21_cp_commit();
  };

  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < k_groups) load_stage(s, s);
  }

  const int ld_a_r = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;

#pragma unroll 1
  for (int grp = 0; grp < k_groups; ++grp) {
    const int cur = grp % STAGES;
    const int nxt_grp = grp + STAGES - 1;
    if (nxt_grp < k_groups) {
      load_stage(nxt_grp % STAGES, nxt_grp);
      qi21_cp_wait<STAGES - 1>();
    } else {
      qi21_cp_wait<0>();
    }
    __syncthreads();

    unsigned int b0_0[2], b1_0[2], b0_1[2], b1_1[2];
    float ws0[2], ws1[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int nr = wn * 16 + j * 8;
      const unsigned short* wp0 =
          reinterpret_cast<const unsigned short*>(&smem_u.st[cur].w[nr + g][0]);
      const unsigned short* wp1 =
          reinterpret_cast<const unsigned short*>(&smem_u.st[cur].w[nr + g][1]);
      if constexpr (SIGNED_W) {
        b0_0[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp0[t]));
        b1_0[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp0[4 + t]));
        b0_1[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp1[t]));
        b1_1[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp1[4 + t]));
      } else {
        b0_0[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp0[t]) ^ 0x8080u);
        b1_0[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp0[4 + t]) ^ 0x8080u);
        b0_1[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp1[t]) ^ 0x8080u);
        b1_1[j] = qi21_s8x2_to_bf16x2(static_cast<unsigned int>(wp1[4 + t]) ^ 0x8080u);
      }
      const int c0 = nr + 2 * t;
      ws0[j] = __half2float(smem_u.st[cur].wsc[c0]);
      ws1[j] = __half2float(smem_u.st[cur].wsc[c0 + 1]);
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
      unsigned int a0[4], a1[4];
      const int r = ld_a_r + i * 16;
      qi21_ldm4(a0[0], a0[1], a0[2], a0[3], &smem_u.st[cur].x[r][(0 + ld_a_c) ^ (r & 3)]);
      qi21_ldm4(a1[0], a1[1], a1[2], a1[3], &smem_u.st[cur].x[r][(2 + ld_a_c) ^ (r & 3)]);
      float d0[4], d1[4];
      qi21_mma_bf16_z(d0[0], d0[1], d0[2], d0[3], a0[0], a0[1], a0[2], a0[3], b0_0[0], b1_0[0]);
      qi21_mma_bf16_z(d1[0], d1[1], d1[2], d1[3], a0[0], a0[1], a0[2], a0[3], b0_0[1], b1_0[1]);
      qi21_mma_bf16(d0[0], d0[1], d0[2], d0[3], a1[0], a1[1], a1[2], a1[3], b0_1[0], b1_1[0]);
      qi21_mma_bf16(d1[0], d1[1], d1[2], d1[3], a1[0], a1[1], a1[2], a1[3], b0_1[1], b1_1[1]);
      acc[i][0][0] = fmaf(ws0[0], d0[0], acc[i][0][0]);
      acc[i][0][1] = fmaf(ws1[0], d0[1], acc[i][0][1]);
      acc[i][0][2] = fmaf(ws0[0], d0[2], acc[i][0][2]);
      acc[i][0][3] = fmaf(ws1[0], d0[3], acc[i][0][3]);
      acc[i][1][0] = fmaf(ws0[1], d1[0], acc[i][1][0]);
      acc[i][1][1] = fmaf(ws1[1], d1[1], acc[i][1][1]);
      acc[i][1][2] = fmaf(ws0[1], d1[2], acc[i][1][2]);
      acc[i][1][3] = fmaf(ws1[1], d1[3], acc[i][1][3]);
    }
    __syncthreads();
  }

  if (wn < 2) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl0 = wm * 64 + i * 16 + g;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = wn * 16 + j * 8 + 2 * t;
        smem_u.ep[rl0][c] = acc[i][j][0];
        smem_u.ep[rl0][c + 1] = acc[i][j][1];
        smem_u.ep[rl0 + 8][c] = acc[i][j][2];
        smem_u.ep[rl0 + 8][c + 1] = acc[i][j][3];
      }
    }
  }
  __syncthreads();

  if (wn >= 2) {
    const int wn_u = wn - 2;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl0 = wm * 64 + i * 16 + g;
      const long long r0 = static_cast<long long>(m0) + rl0;
      const long long r1 = r0 + 8;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c = wn_u * 16 + j * 8 + 2 * t;
        const long long col = static_cast<long long>(n0) + c;
        if (col < N) {
          if (r0 < M) {
            const float v0 = qi21_silu_f32(smem_u.ep[rl0][c]) * acc[i][j][0];
            const float v1 = qi21_silu_f32(smem_u.ep[rl0][c + 1]) * acc[i][j][1];
            *reinterpret_cast<__nv_bfloat162*>(
                out_bf16 + static_cast<size_t>(r0) * N + col) =
                __floats2bfloat162_rn(v0, v1);
          }
          if (r1 < M) {
            const float v2 = qi21_silu_f32(smem_u.ep[rl0 + 8][c]) * acc[i][j][2];
            const float v3 = qi21_silu_f32(smem_u.ep[rl0 + 8][c + 1]) * acc[i][j][3];
            *reinterpret_cast<__nv_bfloat162*>(
                out_bf16 + static_cast<size_t>(r1) * N + col) =
                __floats2bfloat162_rn(v2, v3);
          }
        }
      }
    }
  }
}
)cuda"
