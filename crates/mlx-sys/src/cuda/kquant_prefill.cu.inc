R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Quantize BF16 activations [M, K] into K-group-major INT8 layout for KQuantPrefill
// with super-block activation group size GS = 256 (matching GGUF 256-elem super-blocks):
//   xq:       [K/64, M_pad, 64] int8   (each 128-row M-tile is 8192 contiguous bytes)
//   x_scales: [K/256, M_pad]    float  (amax / 127 per 256-elem super-block)
//   x_qsums:  [K/256, M_pad, 8] int16  (exact sum of 32 int8s per sub-block, for Q4_K/Q5_K min)
// Grid: dim3((M_pad * (K / 256) + 7) / 8), Block: dim3(256) (1 warp = 32T per 256-elem group).
extern "C" __global__ __launch_bounds__(256) void mlx_node_kquant_quantize_prefill(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ xq,
    float* __restrict__ x_scales,
    short* __restrict__ x_qsums,
    int M, int M_pad, int K) {
  const int units = K >> 8;
  const long long total_groups = (long long)M_pad * units;
  const long long group = ((long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (group >= total_groups) {
    return;
  }
  const int unit = (int)(group / M_pad);
  const int row = (int)(group - (long long)unit * M_pad);
  const int s = lane >> 2;    // 0..7 (32-elem sub-block)
  const int sub = lane & 3;   // 0..3 (8 elems per thread)
  const size_t base_xq =
      ((size_t)(unit * 4 + (s >> 1)) * M_pad + row) * 64 + (s & 1) * 32 + sub * 8;
  const size_t qs_off = ((size_t)unit * M_pad + row) * 8 + s;
  if (row >= M) {
    *reinterpret_cast<uint2*>(xq + base_xq) = make_uint2(0u, 0u);
    if (lane == 0) {
      x_scales[group] = 0.0f;
    }
    if (sub == 0) {
      x_qsums[qs_off] = 0;
    }
    return;
  }
  const nv_bfloat16* x_ptr = x + (size_t)row * K + (size_t)unit * 256 + lane * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(x_ptr);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(pairs[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 32));
  }
  const bool valid = (amax > 1e-17f) && isfinite(amax);
  const float inv = valid ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    q[k] = valid ? static_cast<int>(rintf(v[k] * inv)) : 0;
    qsum += q[k];
  }
#pragma unroll
  for (int shift = 1; shift < 4; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 4);
  }
  uint2 packed;
  packed.x = static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  packed.y = static_cast<unsigned int>(q[4] & 0xff) |
      (static_cast<unsigned int>(q[5] & 0xff) << 8) |
      (static_cast<unsigned int>(q[6] & 0xff) << 16) |
      (static_cast<unsigned int>(q[7] & 0xff) << 24);
  *reinterpret_cast<uint2*>(xq + base_xq) = packed;
  if (lane == 0) {
    x_scales[group] = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
  }
  if (sub == 0) {
    x_qsums[qs_off] = static_cast<short>(qsum);
  }
}

__device__ __forceinline__ void kqp_cp_async16(void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async16_cg(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void kqp_cp_commit() {
  ptx_cp_commit();
}

template <int N_WAIT>
__device__ __forceinline__ void kqp_cp_wait() {
  ptx_cp_wait<N_WAIT>();
}

__device__ __forceinline__ void kqp_ldmatrix4(
    unsigned int& a0, unsigned int& a1, unsigned int& a2, unsigned int& a3,
    const void* smem_ptr) {
  ptx_ldmatrix_x4(a0, a1, a2, a3, smem_ptr);
}

template <int mode>
__device__ __forceinline__ unsigned int kqp_unpack_four(unsigned int u) {
  if constexpr (mode == 0) {
    return (u & 0x0000000fu) | ((u & 0x000000f0u) << 4) |
        ((u & 0x00000f00u) << 8) | ((u & 0x0000f000u) << 12);
  } else if constexpr (mode == 3 || mode == 5) {
    const unsigned int low = __byte_perm(0xbfad9881u, 0xf6eaddcfu, u);
    const unsigned int high = __byte_perm(0x26190d01u, 0x71594535u, u);
    return __byte_perm(low, high, 0x3210u | ((u & 0x8888u) >> 1));
  } else if constexpr (mode == 1) {
    return (u & 0x0000001fu) | ((u & 0x000003e0u) << 3) |
        ((u & 0x00007c00u) << 6) | ((u & 0x000f8000u) << 9);
  } else if constexpr (mode == 2) {
    const unsigned int v = (u & 0x0000003fu) | ((u & 0x00000fc0u) << 2) |
        ((u & 0x0003f000u) << 4) | ((u & 0x00fc0000u) << 6);
    const unsigned int neg = (~v) & 0x20202020u;
    return (v & 0x1f1f1f1fu) | neg | (neg << 1) | (neg << 2);
  } else {
    const unsigned int v = (u & 0x00000007u) | ((u & 0x00000038u) << 5) |
        ((u & 0x000001c0u) << 10) | ((u & 0x00000e00u) << 15);
    const unsigned int neg = (~v) & 0x04040404u;
    return (v & 0x03030303u) | (neg * 0x3fu);
  }
}

template <int mode>
__device__ __forceinline__ void kqp_load_pair(
    const unsigned int* seg, int t, unsigned int& out0, unsigned int& out1) {
  if constexpr (mode == 0 || mode == 3 || mode == 5) {
    const unsigned short* seg16 = reinterpret_cast<const unsigned short*>(seg);
    out0 = kqp_unpack_four<mode>(seg16[t]);
    out1 = kqp_unpack_four<mode>(seg16[4 + t]);
  } else if constexpr (mode == 1) {
    const int bit0 = t * 20;
    const int w0 = bit0 >> 5;
    const int sh0 = bit0 & 31;
    const unsigned int u0 = __funnelshift_r(seg[w0], seg[w0 + 1], sh0);
    const int bit1 = 80 + t * 20;
    const int w1 = bit1 >> 5;
    const int sh1 = bit1 & 31;
    const unsigned int u1 =
        (w1 < 4) ? __funnelshift_r(seg[w1], seg[w1 + 1], sh1) : (seg[4] >> sh1);
    out0 = kqp_unpack_four<1>(u0);
    out1 = kqp_unpack_four<1>(u1);
  }
}

template <int mode>
__device__ __forceinline__ unsigned int kqp_load_k16(
    const unsigned int* seg, int kh, int t) {
  if constexpr (mode == 2) {
    const int bit = kh * 96 + t * 24;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    const unsigned int u =
        (wi < 5) ? __funnelshift_r(seg[wi], seg[wi + 1], sh) : (seg[5] >> sh);
    return kqp_unpack_four<2>(u);
  } else {
    const int bit = kh * 48 + t * 12;
    const int wi = bit >> 5;
    const int sh = bit & 31;
    const unsigned int u =
        (wi < 2) ? __funnelshift_r(seg[wi], seg[wi + 1], sh) : (seg[2] >> sh);
    return kqp_unpack_four<4>(u);
  }
}

__device__ __forceinline__ void kqp_mma_k16(
    unsigned int a0, unsigned int a1, unsigned int b,
    int& c0, int& c1, int& c2, int& c3) {
  ptx_mma_m16n8k16_s8(a0, a1, b, c0, c1, c2, c3);
}

__device__ __forceinline__ void kqp_mma(
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int& c0, int& c1, int& c2, int& c3) {
  ptx_mma_m16n8k32_s8(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
)cuda"
R"cuda(
// High-throughput 128(M) x 64(N) x 64(K/stage) W4A8 INT8-MMA prefill GEMM directly
// on Tiled64 GGUF K-quant weights (2 CTAs/SM, 16 warps/SM, <= 25 KB SMEM/CTA):
//   - Single Tiled64 weight tile per CTA (N is a multiple of 64)
//   - 8 warps (2 M-warps x 4 N-warps): each warp owns 64(M) x 16(N) (MT=4, NT=2)
//   - Activations as A via ldmatrix.x4 (0 bank conflicts via 4-way XOR swizzle)
//   - Weights as B unpacked once and reused across 4 M-tiles (paired 2-MMA scheduling)
//   - INT32 sub-block scaling accumulated over full K=256 super-block (1 FP32 rescale/256K)
//   - Exact Q4_K/Q5_K min dot product computed once per K=256 unit (zero m_acc registers)
//   - Modes: 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=IQ4_XS, 4=Q3_K, 5=IQ4_NL.
template <int mode, bool IS_UNIFORM = false>
__global__ __launch_bounds__(256, 2) void mlx_node_kquant_prefill_t64(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int N, int K) {
  constexpr int bits = mode == 1 ? 5 : (mode == 2 ? 6 : (mode == 4 ? 3 : 4));
  constexpr int TILE_V4 = 16 * bits; // 64 rows * bits * 4B / 16B (48, 64, 80, 96)
  constexpr int sc_unit_bytes = mode == 3 ? 8 : 16;
  constexpr int b_unit_entries = (mode == 0 || mode == 1) ? 2 : 1;
  constexpr bool HAS_MIN = (mode == 0 || mode == 1);
  constexpr bool UNIFORM_Q4K = (mode == 0 && IS_UNIFORM);
  constexpr int STAGES = 2;

  const int num_m_tiles = M_pad >> 7;
  const int num_n_tiles = N >> 6; // N % 64 == 0
  constexpr int BAND_M = 4;
  const int linear_id = blockIdx.x;
  const int tiles_per_band = BAND_M * num_n_tiles;
  const int band = linear_id / tiles_per_band;
  const int in_band = linear_id - band * tiles_per_band;
  const int band_m0 = band * BAND_M;
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = in_band / band_rows;
  const int m_tile = band_m0 + (in_band - n_tile * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2; // 0..1 -> 64 prompt rows (MT = 4)
  const int wn = warp & 3;  // 0..3 -> 16 output cols (NT = 2)
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const int m0 = m_tile * 128;
  const int n0 = n_tile * 64;
  const int units = K >> 8;
  const int units64 = K >> 6;
  const int units32 = K >> 5;

  struct StageSmem {
    uint4 s_x[128][4];      // 8192 B (XOR swizzled by r & 3)
    uint4 s_w[2][TILE_V4];  // 1536..3072 B (two consecutive K=32 segments)
  };
  __shared__ StageSmem smem[STAGES];
  __shared__ unsigned char s_sc[(mode == 5 || UNIFORM_Q4K) ? 1 : 2][(mode == 5 || UNIFORM_Q4K) ? 1 : (64 * 16)];
  __shared__ float s_dw[mode == 5 ? 1 : 2][mode == 5 ? 1 : 64];
  __shared__ float s_dmw[HAS_MIN ? 2 : 1][HAS_MIN ? 64 : 1];

  auto load_stage = [&](int st, int g64) {
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 256;
      const int r = idx >> 2;
      const int ch = idx & 3;
      const uint4* xp = reinterpret_cast<const uint4*>(
          xq + ((size_t)g64 * M_pad + m0 + r) * 64);
      kqp_cp_async16(&smem[st].s_x[r][ch ^ (r & 3)], xp + ch);
    }
    if (tid < TILE_V4) {
      const uint4* w0 = reinterpret_cast<const uint4*>(
          w + ((size_t)n_tile * units32 + g64 * 2) * 64 * bits);
      kqp_cp_async16(&smem[st].s_w[0][tid], w0 + tid);
    } else if (tid < 2 * TILE_V4) {
      const int loc = tid - TILE_V4;
      const uint4* w1 = reinterpret_cast<const uint4*>(
          w + ((size_t)n_tile * units32 + g64 * 2 + 1) * 64 * bits);
      kqp_cp_async16(&smem[st].s_w[1][loc], w1 + loc);
    }
    kqp_cp_commit();
  };

  auto load_unit_meta = [&](int u_buf, int unit) {
    if constexpr (UNIFORM_Q4K) {
      if (tid < 64) {
        const size_t sb_idx = ((size_t)n_tile * units + unit) * 64 + tid;
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        s_dw[u_buf][tid] = bf.x;
        s_dmw[u_buf][tid] = bf.y;
      }
    } else if constexpr (mode != 5) {
      if (tid < 64) {
        const unsigned char* scp =
            scales + (((size_t)n_tile * units + unit) * 64 + tid) * sc_unit_bytes;
        if constexpr (sc_unit_bytes == 16) {
          *reinterpret_cast<uint4*>(&s_sc[u_buf][tid * 16]) =
              *reinterpret_cast<const uint4*>(scp);
        } else {
          *reinterpret_cast<uint2*>(&s_sc[u_buf][tid * 8]) =
              *reinterpret_cast<const uint2*>(scp);
        }
        const size_t bi =
            (((size_t)n_tile * units + unit) * 64 + tid) * b_unit_entries;
        const unsigned short* biases_u16 =
            reinterpret_cast<const unsigned short*>(biases);
        s_dw[u_buf][tid] = __half2float(__ushort_as_half(biases_u16[bi]));
        if constexpr (HAS_MIN) {
          s_dmw[u_buf][tid] = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
        }
      }
    }
  };

  float acc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  if (units64 > 0) {
    load_stage(0, 0);
  }
  load_unit_meta(0, 0);

  const int ld_r_base = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_ch_base = lane >> 4;

  for (int unit = 0; unit < units; ++unit) {
    const int ub = unit & 1;
    int w_acc[mode == 5 ? 1 : 4][mode == 5 ? 1 : 2][4];
    if constexpr (mode != 5) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          w_acc[i][j][0] = w_acc[i][j][1] = w_acc[i][j][2] = w_acc[i][j][3] = 0;
        }
      }
    }
    float ra_nl[mode == 5 ? 4 : 1][mode == 5 ? 2 : 1];
    if constexpr (mode == 5) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r0 = m0 + wm * 64 + i * 16 + g;
        ra_nl[i][0] = x_scales[(size_t)unit * M_pad + r0];
        ra_nl[i][1] = x_scales[(size_t)unit * M_pad + r0 + 8];
      }
    }

#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
      const int g64 = unit * 4 + p;
      const int cur = g64 & 1;
      const int next_g64 = g64 + 1;

      kqp_cp_wait<0>();
      __syncthreads();
      if (next_g64 < units64) {
        load_stage(next_g64 & 1, next_g64);
      }
      if (p == 3 && unit + 1 < units) {
        load_unit_meta((unit + 1) & 1, unit + 1);
      }
)cuda"
R"cuda(
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int s = p * 2 + h;
        unsigned int a[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int r = ld_r_base + i * 16;
          const int ch = h * 2 + ld_ch_base;
          kqp_ldmatrix4(
              a[i][0], a[i][1], a[i][2], a[i][3],
              &smem[cur].s_x[r][ch ^ (r & 3)]);
        }
        const unsigned int* w_smem =
            reinterpret_cast<const unsigned int*>(smem[cur].s_w[h]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int b_col = wn * 16 + j * 8 + g;
          const unsigned int* seg = w_smem + b_col * bits;
          const int c0_loc = wn * 16 + j * 8 + 2 * t;
          const int c1_loc = c0_loc + 1;

          if constexpr (mode == 2 || mode == 4) {
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
              const int sc0 = static_cast<signed char>(s_sc[ub][c0_loc * 16 + s * 2 + kh]);
              const int sc1 = static_cast<signed char>(s_sc[ub][c1_loc * 16 + s * 2 + kh]);
              const unsigned int b = kqp_load_k16<mode>(seg, kh, t);
#pragma unroll
              for (int ib = 0; ib < 4; ib += 2) {
                int c0[4] = {0, 0, 0, 0};
                int c1[4] = {0, 0, 0, 0};
                kqp_mma_k16(a[ib][kh * 2], a[ib][kh * 2 + 1], b, c0[0], c0[1], c0[2], c0[3]);
                kqp_mma_k16(a[ib + 1][kh * 2], a[ib + 1][kh * 2 + 1], b, c1[0], c1[1], c1[2], c1[3]);
                w_acc[ib][j][0] += sc0 * c0[0];
                w_acc[ib][j][1] += sc1 * c0[1];
                w_acc[ib][j][2] += sc0 * c0[2];
                w_acc[ib][j][3] += sc1 * c0[3];
                w_acc[ib + 1][j][0] += sc0 * c1[0];
                w_acc[ib + 1][j][1] += sc1 * c1[1];
                w_acc[ib + 1][j][2] += sc0 * c1[2];
                w_acc[ib + 1][j][3] += sc1 * c1[3];
              }
            }
          } else if constexpr (mode == 5) {
            unsigned int b0, b1;
            kqp_load_pair<5>(seg, t, b0, b1);
            const int gk = unit * 8 + s;
            const size_t idx0 = ((size_t)n_tile * units32 + gk) * 64 + c0_loc;
            const size_t idx1 = idx0 + 1;
            const unsigned short* biases_u16 =
                reinterpret_cast<const unsigned short*>(biases);
            const float eff0 = __half2float(__ushort_as_half(biases_u16[idx0])) *
                static_cast<float>(static_cast<signed char>(scales[idx0]));
            const float eff1 = __half2float(__ushort_as_half(biases_u16[idx1])) *
                static_cast<float>(static_cast<signed char>(scales[idx1]));
#pragma unroll
            for (int ib = 0; ib < 4; ib += 2) {
              int c0[4] = {0, 0, 0, 0};
              int c1[4] = {0, 0, 0, 0};
              kqp_mma(a[ib][0], a[ib][1], a[ib][2], a[ib][3], b0, b1, c0[0], c0[1], c0[2], c0[3]);
              kqp_mma(a[ib + 1][0], a[ib + 1][1], a[ib + 1][2], a[ib + 1][3], b0, b1, c1[0], c1[1], c1[2], c1[3]);
              acc[ib][j][0] = fmaf(eff0 * ra_nl[ib][0], (float)c0[0], acc[ib][j][0]);
              acc[ib][j][1] = fmaf(eff1 * ra_nl[ib][0], (float)c0[1], acc[ib][j][1]);
              acc[ib][j][2] = fmaf(eff0 * ra_nl[ib][1], (float)c0[2], acc[ib][j][2]);
              acc[ib][j][3] = fmaf(eff1 * ra_nl[ib][1], (float)c0[3], acc[ib][j][3]);
              acc[ib + 1][j][0] = fmaf(eff0 * ra_nl[ib + 1][0], (float)c1[0], acc[ib + 1][j][0]);
              acc[ib + 1][j][1] = fmaf(eff1 * ra_nl[ib + 1][0], (float)c1[1], acc[ib + 1][j][1]);
              acc[ib + 1][j][2] = fmaf(eff0 * ra_nl[ib + 1][1], (float)c1[2], acc[ib + 1][j][2]);
              acc[ib + 1][j][3] = fmaf(eff1 * ra_nl[ib + 1][1], (float)c1[3], acc[ib + 1][j][3]);
            }
          } else if constexpr (UNIFORM_Q4K) {
            unsigned int b0, b1;
            kqp_load_pair<0>(seg, t, b0, b1);
#pragma unroll
            for (int ib = 0; ib < 4; ib += 2) {
              int c0[4] = {0, 0, 0, 0};
              int c1[4] = {0, 0, 0, 0};
              kqp_mma(a[ib][0], a[ib][1], a[ib][2], a[ib][3], b0, b1, c0[0], c0[1], c0[2], c0[3]);
              kqp_mma(a[ib + 1][0], a[ib + 1][1], a[ib + 1][2], a[ib + 1][3], b0, b1, c1[0], c1[1], c1[2], c1[3]);
              w_acc[ib][j][0] += c0[0];
              w_acc[ib][j][1] += c0[1];
              w_acc[ib][j][2] += c0[2];
              w_acc[ib][j][3] += c0[3];
              w_acc[ib + 1][j][0] += c1[0];
              w_acc[ib + 1][j][1] += c1[1];
              w_acc[ib + 1][j][2] += c1[2];
              w_acc[ib + 1][j][3] += c1[3];
            }
          } else {
            unsigned int b0, b1;
            kqp_load_pair<mode>(seg, t, b0, b1);
            int sc0, sc1;
            if constexpr (mode == 3) {
              sc0 = static_cast<signed char>(s_sc[ub][c0_loc * 8 + s]);
              sc1 = static_cast<signed char>(s_sc[ub][c1_loc * 8 + s]);
            } else {
              sc0 = s_sc[ub][c0_loc * 16 + s * 2];
              sc1 = s_sc[ub][c1_loc * 16 + s * 2];
            }
#pragma unroll
            for (int ib = 0; ib < 4; ib += 2) {
              int c0[4] = {0, 0, 0, 0};
              int c1[4] = {0, 0, 0, 0};
              kqp_mma(a[ib][0], a[ib][1], a[ib][2], a[ib][3], b0, b1, c0[0], c0[1], c0[2], c0[3]);
              kqp_mma(a[ib + 1][0], a[ib + 1][1], a[ib + 1][2], a[ib + 1][3], b0, b1, c1[0], c1[1], c1[2], c1[3]);
              w_acc[ib][j][0] += sc0 * c0[0];
              w_acc[ib][j][1] += sc1 * c0[1];
              w_acc[ib][j][2] += sc0 * c0[2];
              w_acc[ib][j][3] += sc1 * c0[3];
              w_acc[ib + 1][j][0] += sc0 * c1[0];
              w_acc[ib + 1][j][1] += sc1 * c1[1];
              w_acc[ib + 1][j][2] += sc0 * c1[2];
              w_acc[ib + 1][j][3] += sc1 * c1[3];
            }
          }
        }
      }
    }

    if constexpr (mode != 5) {
      float ra[4][2];
      uint4 qs_vec[HAS_MIN ? 4 : 1][HAS_MIN ? 2 : 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r0 = m0 + wm * 64 + i * 16 + g;
        ra[i][0] = x_scales[(size_t)unit * M_pad + r0];
        ra[i][1] = x_scales[(size_t)unit * M_pad + r0 + 8];
        if constexpr (HAS_MIN) {
          qs_vec[i][0] = *reinterpret_cast<const uint4*>(x_qsums + ((size_t)unit * M_pad + r0) * 8);
          qs_vec[i][1] = *reinterpret_cast<const uint4*>(x_qsums + ((size_t)unit * M_pad + r0 + 8) * 8);
        }
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int c0 = wn * 16 + j * 8 + 2 * t;
        const float dw0 = s_dw[ub][c0];
        const float dw1 = s_dw[ub][c0 + 1];
        if constexpr (UNIFORM_Q4K) {
          const float dmw0 = s_dmw[ub][c0];
          const float dmw1 = s_dmw[ub][c0 + 1];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const short* q0 = reinterpret_cast<const short*>(&qs_vec[i][0]);
            const short* q1 = reinterpret_cast<const short*>(&qs_vec[i][1]);
            int qs0 = 0, qs1 = 0;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
              qs0 += (int)q0[s];
              qs1 += (int)q1[s];
            }
            acc[i][j][0] = fmaf(ra[i][0], fmaf(dw0, (float)w_acc[i][j][0], dmw0 * (float)qs0), acc[i][j][0]);
            acc[i][j][1] = fmaf(ra[i][0], fmaf(dw1, (float)w_acc[i][j][1], dmw1 * (float)qs0), acc[i][j][1]);
            acc[i][j][2] = fmaf(ra[i][1], fmaf(dw0, (float)w_acc[i][j][2], dmw0 * (float)qs1), acc[i][j][2]);
            acc[i][j][3] = fmaf(ra[i][1], fmaf(dw1, (float)w_acc[i][j][3], dmw1 * (float)qs1), acc[i][j][3]);
          }
        } else if constexpr (HAS_MIN) {
          const float dmw0 = s_dmw[ub][c0];
          const float dmw1 = s_dmw[ub][c0 + 1];
          const unsigned char* sc0p = &s_sc[ub][c0 * 16];
          const unsigned char* sc1p = &s_sc[ub][(c0 + 1) * 16];
          int m0_arr[8], m1_arr[8];
#pragma unroll
          for (int s = 0; s < 8; ++s) {
            m0_arr[s] = sc0p[s * 2 + 1];
            m1_arr[s] = sc1p[s * 2 + 1];
          }
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const short* q0 = reinterpret_cast<const short*>(&qs_vec[i][0]);
            const short* q1 = reinterpret_cast<const short*>(&qs_vec[i][1]);
            int md0 = 0, md1 = 0, md2 = 0, md3 = 0;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
              md0 += m0_arr[s] * (int)q0[s];
              md1 += m1_arr[s] * (int)q0[s];
              md2 += m0_arr[s] * (int)q1[s];
              md3 += m1_arr[s] * (int)q1[s];
            }
            acc[i][j][0] = fmaf(ra[i][0], fmaf(dw0, (float)w_acc[i][j][0], dmw0 * (float)md0), acc[i][j][0]);
            acc[i][j][1] = fmaf(ra[i][0], fmaf(dw1, (float)w_acc[i][j][1], dmw1 * (float)md1), acc[i][j][1]);
            acc[i][j][2] = fmaf(ra[i][1], fmaf(dw0, (float)w_acc[i][j][2], dmw0 * (float)md2), acc[i][j][2]);
            acc[i][j][3] = fmaf(ra[i][1], fmaf(dw1, (float)w_acc[i][j][3], dmw1 * (float)md3), acc[i][j][3]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            acc[i][j][0] = fmaf(dw0 * ra[i][0], (float)w_acc[i][j][0], acc[i][j][0]);
            acc[i][j][1] = fmaf(dw1 * ra[i][0], (float)w_acc[i][j][1], acc[i][j][1]);
            acc[i][j][2] = fmaf(dw0 * ra[i][1], (float)w_acc[i][j][2], acc[i][j][2]);
            acc[i][j][3] = fmaf(dw1 * ra[i][1], (float)w_acc[i][j][3], acc[i][j][3]);
          }
        }
      }
    }
  }
  kqp_cp_wait<0>();

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r0 = m0 + wm * 64 + i * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = n0 + wn * 16 + j * 8 + 2 * t;
      if (col < N) {
        if (r0 < M) {
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r0 * N + col) =
              __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        }
        if (r1 < M) {
          *reinterpret_cast<__nv_bfloat162*>(out + (size_t)r1 * N + col) =
              __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
      }
    }
  }
}
)cuda"
R"cuda(
__device__ __forceinline__ unsigned int kqp_h2_to_u32(__half2 h) {
  union {
    __half2 h;
    unsigned int u;
  } conv;
  conv.h = h;
  return conv.u;
}

__device__ __forceinline__ unsigned int kqp_extract_u8_u4(uint4 v, int idx) {
  unsigned int w =
      (idx & 8) ? ((idx & 4) ? v.w : v.z) : ((idx & 4) ? v.y : v.x);
  return (w >> ((idx & 3) * 8)) & 0xffu;
}

__device__ __forceinline__ unsigned int kqp_extract_u8_u2(uint2 v, int idx) {
  unsigned int w = (idx & 4) ? v.y : v.x;
  return (w >> ((idx & 3) * 8)) & 0xffu;
}

__device__ __forceinline__ void kqp_mma_m16n8k32_s8_z_v(
    int& d0, int& d1, int& d2, int& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  int z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

__device__ __forceinline__ void kqp_mma_m16n8k16_f16_z_v(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  float fz = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};"
      : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(fz));
}

__device__ __forceinline__ float kqp_u_to_f_magic(unsigned int q) {
  return __uint_as_float(0x4b000000u | q) - 8388608.0f;
}

__device__ __forceinline__ float kqp_q6_to_f_magic(unsigned int q_raw) {
  return __uint_as_float(0x4b000000u | q_raw) - 8388640.0f;
}

__device__ __forceinline__ uint4 kqp_pack8_u4_bf16_aff(
    unsigned int w32, float sc, float bi) {
  uint4 out;
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
  o[0] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic(w32 & 15u), bi),
      fmaf(sc, kqp_u_to_f_magic((w32 >> 4) & 15u), bi));
  o[1] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic((w32 >> 8) & 15u), bi),
      fmaf(sc, kqp_u_to_f_magic((w32 >> 12) & 15u), bi));
  o[2] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic((w32 >> 16) & 15u), bi),
      fmaf(sc, kqp_u_to_f_magic((w32 >> 20) & 15u), bi));
  o[3] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic((w32 >> 24) & 15u), bi),
      fmaf(sc, kqp_u_to_f_magic((w32 >> 28) & 15u), bi));
  return out;
}

__device__ __forceinline__ uint4 kqp_pack8_u8_bf16_aff(
    unsigned int p0, unsigned int p1, float sc, float bi) {
  uint4 out;
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
  o[0] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic(p0 & 0xffu), bi),
      fmaf(sc, kqp_u_to_f_magic((p0 >> 8) & 0xffu), bi));
  o[1] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic((p0 >> 16) & 0xffu), bi),
      fmaf(sc, kqp_u_to_f_magic(p0 >> 24), bi));
  o[2] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic(p1 & 0xffu), bi),
      fmaf(sc, kqp_u_to_f_magic((p1 >> 8) & 0xffu), bi));
  o[3] = __floats2bfloat162_rn(
      fmaf(sc, kqp_u_to_f_magic((p1 >> 16) & 0xffu), bi),
      fmaf(sc, kqp_u_to_f_magic(p1 >> 24), bi));
  return out;
}

__device__ __forceinline__ uint4 kqp_pack8_q6_bf16_sc(
    unsigned int raw0, unsigned int raw1, float sc) {
  uint4 out;
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
  o[0] = __floats2bfloat162_rn(
      sc * kqp_q6_to_f_magic(raw0 & 63u),
      sc * kqp_q6_to_f_magic((raw0 >> 6) & 63u));
  o[1] = __floats2bfloat162_rn(
      sc * kqp_q6_to_f_magic((raw0 >> 12) & 63u),
      sc * kqp_q6_to_f_magic((raw0 >> 18) & 63u));
  o[2] = __floats2bfloat162_rn(
      sc * kqp_q6_to_f_magic(raw1 & 63u),
      sc * kqp_q6_to_f_magic((raw1 >> 6) & 63u));
  o[3] = __floats2bfloat162_rn(
      sc * kqp_q6_to_f_magic((raw1 >> 12) & 63u),
      sc * kqp_q6_to_f_magic((raw1 >> 18) & 63u));
  return out;
}

__device__ __forceinline__ uint4 kqp_pack8_s8_bf16_sc(
    unsigned int p0, unsigned int p1, float sc) {
  uint4 out;
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(&out);
  o[0] = __floats2bfloat162_rn(
      sc * (float)(signed char)(p0 & 0xffu),
      sc * (float)(signed char)((p0 >> 8) & 0xffu));
  o[1] = __floats2bfloat162_rn(
      sc * (float)(signed char)((p0 >> 16) & 0xffu),
      sc * (float)(signed char)(p0 >> 24));
  o[2] = __floats2bfloat162_rn(
      sc * (float)(signed char)(p1 & 0xffu),
      sc * (float)(signed char)((p1 >> 8) & 0xffu));
  o[3] = __floats2bfloat162_rn(
      sc * (float)(signed char)((p1 >> 16) & 0xffu),
      sc * (float)(signed char)(p1 >> 24));
  return out;
}
)cuda"
R"cuda(
// Direct BF16 Tensor-Core GEMM (128x128x32, 3-stage, 2 CTAs/SM, 0 B spills):
//   - Reads raw BF16 activations directly (skips activation quantization + workspace)
//   - Cooperatively dequantizes Tiled64 weights (modes 0=Q4_K, 1=Q5_K, 2=Q6_K, 3=IQ4_XS)
//     into XOR-swizzled BF16 SMEM, then executes pure m16n8k16 BF16 Tensor-Core MMAs
//   - Dynamic SMEM: 47,104 B (mode 0,3), 48,640 B (mode 1), 50,176 B (mode 2)
template <int mode, bool IS_UNIFORM = false>
__global__ __launch_bounds__(256, 2) void mlx_node_kquant_prefill_t64_bf16(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K) {
  constexpr int bits = mode == 1 ? 5 : (mode == 2 ? 6 : 4);
  constexpr int TILE_V4 = 16 * bits;
  constexpr int sc_unit_bytes = mode == 3 ? 8 : 16;
  constexpr int b_unit_entries = (mode == 0 || mode == 1) ? 2 : 1;
  constexpr bool HAS_MIN = (mode == 0 || mode == 1);
  constexpr bool UNIFORM_Q4K = (mode == 0 && IS_UNIFORM);

  const int num_m_tiles = (M + 127) >> 7;
  const int num_t64 = N >> 6;
  const int num_n_tiles = (num_t64 + 1) >> 1;
  constexpr int BAND_M = 8;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_n_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = m_tile * 128;
  const int n0 = n_tile * 128;
  const int t64_0 = n_tile * 2;
  const int t64_1 = t64_0 + 1;
  const bool has_t1 = (t64_1 < num_t64);
  const int units = K >> 8;
  const int units32 = K >> 5;
  const size_t x_stride_u4 = (size_t)K >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  struct DynSmem {
    alignas(16) uint4 s_x[3][128][4];        // 24576 B (reused as s_out: 34816 B <= 47104 B)
    alignas(16) uint4 s_wraw[3][2][TILE_V4]; // 6144..9216 B
    alignas(16) uint4 s_w[2][128][4];        // 16384 B
  };
  extern __shared__ unsigned char dyn_smem[];
  DynSmem& sm = *reinterpret_cast<DynSmem*>(dyn_smem);

  const int unp_kh = tid >> 7;
  const int unp_r = tid & 127;
  const int unp_half_n = unp_r >> 6;
  const int unp_loc_r = unp_r & 63;
  const int unp_t64 = unp_half_n ? t64_1 : t64_0;
  const bool unp_valid = (unp_half_n == 0) || has_t1;
  const int swz_r = (unp_r >> 1) & 3;

  auto cp_load = [&](int st3, int gk) {
    const size_t k_u4 = (size_t)gk * 4;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M);
      const uint4* xp = valid ? (x_u4 + (size_t)gm * x_stride_u4 + k_u4 + c) : x_u4;
      ptx_cp_async16_cg_zfill(&sm.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    if (tid < TILE_V4) {
      const uint4* w0 = reinterpret_cast<const uint4*>(
          w + ((size_t)t64_0 * units32 + gk) * 64 * bits);
      ptx_cp_async16_cg(&sm.s_wraw[st3][0][tid], w0 + tid);
    } else if (tid < 2 * TILE_V4) {
      const int loc = tid - TILE_V4;
      const uint4* w1 = has_t1
          ? (reinterpret_cast<const uint4*>(
                 w + ((size_t)t64_1 * units32 + gk) * 64 * bits) + loc)
          : reinterpret_cast<const uint4*>(w);
      ptx_cp_async16_cg_zfill(&sm.s_wraw[st3][1][loc], w1, has_t1);
    }
    ptx_cp_commit();
  };

  float my_dw = 0.0f;
  float my_dmw;
  if constexpr (!HAS_MIN) {
    (void)my_dmw;
  } else {
    my_dmw = 0.0f;
  }
  uint4 my_sc4 = make_uint4(0, 0, 0, 0);
  int cached_unit = -1;

  auto unpack_stage = [&](int src3, int dst2, int gk) {
    if (unp_valid) {
      const int unit = gk >> 3;
      const int s_idx = gk & 7;
      if (unit != cached_unit) {
        cached_unit = unit;
        if constexpr (UNIFORM_Q4K) {
          const size_t sb_idx =
              ((size_t)unp_t64 * units + unit) * 64 + unp_loc_r;
          const float2 bf =
              *reinterpret_cast<const float2*>(biases + sb_idx * 8);
          my_dw = bf.x;
          my_dmw = bf.y;
        } else {
          const unsigned char* scp = scales +
              (((size_t)unp_t64 * units + unit) * 64 + unp_loc_r) * sc_unit_bytes;
          if constexpr (sc_unit_bytes == 16) {
            my_sc4 = *reinterpret_cast<const uint4*>(scp);
          } else {
            const uint2 sc2 = *reinterpret_cast<const uint2*>(scp);
            my_sc4 = make_uint4(sc2.x, sc2.y, 0, 0);
          }
          const size_t bi =
              (((size_t)unp_t64 * units + unit) * 64 + unp_loc_r) * b_unit_entries;
          const unsigned short* biases_u16 =
              reinterpret_cast<const unsigned short*>(biases);
          my_dw = __half2float(__ushort_as_half(biases_u16[bi]));
          if constexpr (HAS_MIN) {
            my_dmw = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
          }
        }
      }
      const unsigned int* seg =
          reinterpret_cast<const unsigned int*>(sm.s_wraw[src3][unp_half_n]) +
          unp_loc_r * bits;
      uint4 b0, b1;
      if constexpr (mode == 0) {
        const float sc = UNIFORM_Q4K
            ? my_dw
            : (my_dw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2));
        const float bias = UNIFORM_Q4K
            ? my_dmw
            : (my_dmw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2 + 1));
        b0 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2], sc, bias);
        b1 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2 + 1], sc, bias);
      } else if constexpr (mode == 1) {
        const float sc = my_dw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2);
        const float bias = my_dmw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2 + 1);
        unsigned int v0, v1, v2, v3;
        if (unp_kh == 0) {
          const unsigned int s0 = seg[0], s1 = seg[1], s2 = seg[2];
          v0 = kqp_unpack_four<1>(s0);
          v1 = kqp_unpack_four<1>(__funnelshift_r(s0, s1, 20));
          v2 = kqp_unpack_four<1>(s1 >> 8);
          v3 = kqp_unpack_four<1>(__funnelshift_r(s1, s2, 28));
        } else {
          const unsigned int s2 = seg[2], s3 = seg[3], s4 = seg[4];
          v0 = kqp_unpack_four<1>(__funnelshift_r(s2, s3, 16));
          v1 = kqp_unpack_four<1>(s3 >> 4);
          v2 = kqp_unpack_four<1>(__funnelshift_r(s3, s4, 24));
          v3 = kqp_unpack_four<1>(s4 >> 12);
        }
        b0 = kqp_pack8_u8_bf16_aff(v0, v1, sc, bias);
        b1 = kqp_pack8_u8_bf16_aff(v2, v3, sc, bias);
      } else if constexpr (mode == 2) {
        const float sc = my_dw *
            (float)(signed char)kqp_extract_u8_u4(my_sc4, s_idx * 2 + unp_kh);
        const unsigned int* p = seg + unp_kh * 3;
        const unsigned int s0 = p[0], s1 = p[1], s2 = p[2];
        b0 = kqp_pack8_q6_bf16_sc(s0, __funnelshift_r(s0, s1, 24), sc);
        b1 = kqp_pack8_q6_bf16_sc(__funnelshift_r(s1, s2, 16), s2 >> 8, sc);
      } else {
        const float sc = my_dw *
            (float)(signed char)kqp_extract_u8_u2(make_uint2(my_sc4.x, my_sc4.y), s_idx);
        const unsigned int s0 = seg[unp_kh * 2], s1 = seg[unp_kh * 2 + 1];
        b0 = kqp_pack8_s8_bf16_sc(
            kqp_unpack_four<3>(s0 & 0xffffu), kqp_unpack_four<3>(s0 >> 16), sc);
        b1 = kqp_pack8_s8_bf16_sc(
            kqp_unpack_four<3>(s1 & 0xffffu), kqp_unpack_four<3>(s1 >> 16), sc);
      }
      sm.s_w[dst2][unp_r][(unp_kh * 2 + 0) ^ swz_r] = b0;
      sm.s_w[dst2][unp_r][(unp_kh * 2 + 1) ^ swz_r] = b1;
    } else {
      sm.s_w[dst2][unp_r][(unp_kh * 2 + 0) ^ swz_r] = make_uint4(0, 0, 0, 0);
      sm.s_w[dst2][unp_r][(unp_kh * 2 + 1) ^ swz_r] = make_uint4(0, 0, 0, 0);
    }
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  cp_load(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();
  if (units32 > 1) {
    cp_load(1, 1);
  }
  unpack_stage(0, 0, 0);

  const int ld_a_r0 = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r0 = wn * 32 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int gk = 0; gk < units32; ++gk) {
    const int cur3 = gk % 3;
    const int cur2 = gk & 1;

    __syncthreads();
    if (gk + 2 < units32) {
      cp_load((gk + 2) % 3, gk + 2);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned int bf[4][2];
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int br = ld_b_r0 + jp * 16;
        ptx_ldmatrix_x4(
            bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
            &sm.s_w[cur2][br][(ks * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
      }
      unsigned int af[2][4];
      ptx_ldmatrix_x4(
          af[0][0], af[0][1], af[0][2], af[0][3],
          &sm.s_x[cur3][ld_a_r0][(ks * 2 + ld_a_c) ^ ((ld_a_r0 >> 1) & 3)]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i + 1 < 4) {
          const int ar = ld_a_r0 + (i + 1) * 16;
          ptx_ldmatrix_x4(
              af[(i + 1) & 1][0], af[(i + 1) & 1][1],
              af[(i + 1) & 1][2], af[(i + 1) & 1][3],
              &sm.s_x[cur3][ar][(ks * 2 + ld_a_c) ^ ((ar >> 1) & 3)]);
        }
        const int ca = i & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ptx_mma_m16n8k16_bf16_v(
              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
              af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf[j][0], bf[j][1]);
        }
      }
    }

    if (gk + 1 < units32) {
      if (gk + 2 < units32) {
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();
      unpack_stage((gk + 1) % 3, (gk + 1) & 1, gk + 1);
    }
  }
  ptx_cp_wait<0>();

  // Coalesced epilogue reusing dyn_smem (34,816 B <= 47,104 B).
  __syncthreads();
  nv_bfloat16* s_out = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  constexpr int S_STRIDE = 128 + 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rl0 = wm * 64 + i * 16 + g;
    const int rl1 = rl0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cl = wn * 32 + j * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
          __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
          __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
    }
  }
  __syncthreads();
  const size_t y_stride_u4 = (size_t)N >> 3;
  uint4* Y_u4 = reinterpret_cast<uint4*>(out);
#pragma unroll
  for (int it = 0; it < 8; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 4;
    const int c = idx & 15;
    const int gm = m0 + r;
    const int gn8 = (n0 >> 3) + c;
    if (gm < M && (gn8 << 3) < N) {
      Y_u4[(size_t)gm * y_stride_u4 + gn8] =
          *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
    }
  }
}
)cuda"
R"cuda(
// High-throughput 256(M) x 128(N) x 64(K/stage) INT8 Tensor-Core GEMM with
// running-scale rescaling and Tensor-Core FP16 min dot product (modes 0=Q4_K, 1=Q5_K, 3=IQ4_XS):
//   - 3-stage cp.async pipeline + 2-stage cooperatively unpacked swizzled INT8 weight SMEM
//   - 2x weight reuse vs 128x64, single-barrier steady state, coalesced SMEM epilogue
//   - Dynamic SMEM: 94,208 B (mode 0), 97,280 B (mode 1), 85,040 B (mode 3)
template <int mode, bool IS_UNIFORM = false>
__global__ __launch_bounds__(256, 1) void mlx_node_kquant_prefill_t64_int8_256(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int N, int K) {
  constexpr int bits = mode == 1 ? 5 : 4;
  constexpr int TILE_V4 = 16 * bits;
  constexpr int sc_unit_bytes = mode == 3 ? 8 : 16;
  constexpr int b_unit_entries = (mode == 0 || mode == 1) ? 2 : 1;
  constexpr bool HAS_MIN = (mode == 0 || mode == 1);
  constexpr bool UNIFORM_Q4K = (mode == 0 && IS_UNIFORM);

  const int num_m_tiles = (M_pad + 255) >> 8;
  const int num_t64 = N >> 6;
  const int num_n_tiles = (num_t64 + 1) >> 1;
  constexpr int BAND_M = 4;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_n_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = m_tile * 256;
  const int n0 = n_tile * 128;
  const int t64_0 = n_tile * 2;
  const int t64_1 = t64_0 + 1;
  const bool has_t1 = (t64_1 < num_t64);
  const int units = K >> 8;
  const int units64 = K >> 6;
  const int units32 = K >> 5;

  struct DynSmem {
    alignas(16) uint4 s_x[3][256][4];           // 49152 B (first 34816 B reused as s_out)
    alignas(16) uint4 s_w[2][128][4];           // 16384 B
    alignas(16) uint4 s_wraw[3][2][2][TILE_V4]; // 12288..15360 B
    alignas(16) float s_wsc[UNIFORM_Q4K ? 1 : 2][UNIFORM_Q4K ? 1 : 2][UNIFORM_Q4K ? 1 : 128];
    alignas(16) unsigned char s_sc[UNIFORM_Q4K ? 1 : 2][UNIFORM_Q4K ? 1 : (128 * 8)];
    alignas(16) float s_dw[2][128];             // 1024 B
    alignas(16) float s_dmw[HAS_MIN ? 2 : 1][HAS_MIN ? 128 : 1];
    alignas(16) uint4 s_m_h[(HAS_MIN && !UNIFORM_Q4K) ? 2 : 1][(HAS_MIN && !UNIFORM_Q4K) ? 128 : 1];
    alignas(16) uint4 s_qsum_h[(HAS_MIN && !UNIFORM_Q4K) ? 256 : 1];
    alignas(16) unsigned char s_qsum_odd[(HAS_MIN && !UNIFORM_Q4K) ? 256 : 1];
    alignas(16) float s_qsum_tot[UNIFORM_Q4K ? 256 : 1];
    alignas(16) float s_ratio[256];
    alignas(16) float s_prev_sc[256];           // Offset >= 80 KB (disjoint from s_out)
  };
  extern __shared__ unsigned char dyn_smem[];
  DynSmem& sm = *reinterpret_cast<DynSmem*>(dyn_smem);
  sm.s_prev_sc[tid] = 1.0f;

  auto cp_load = [&](int st3, int g64) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M_pad);
      const uint4* xp = valid
          ? (reinterpret_cast<const uint4*>(
                 xq + ((size_t)g64 * M_pad + gm) * 64) + c)
          : reinterpret_cast<const uint4*>(xq);
      ptx_cp_async16_cg_zfill(&sm.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    if constexpr (TILE_V4 == 64) {
      const int q = tid >> 6;
      const int loc = tid & 63;
      const int half_n = q >> 1;
      const int h = q & 1;
      const bool valid = (half_n == 0) || has_t1;
      const int t64 = half_n ? t64_1 : t64_0;
      const uint4* wp = valid
          ? (reinterpret_cast<const uint4*>(
                 w + ((size_t)t64 * units32 + g64 * 2 + h) * 64 * bits) + loc)
          : reinterpret_cast<const uint4*>(w);
      ptx_cp_async16_cg_zfill(&sm.s_wraw[st3][half_n][h][loc], wp, valid);
    } else {
      const int q0 = (tid >= 160) ? ((tid >= 240) ? 3 : 2) : ((tid >= 80) ? 1 : 0);
      const int loc0 = tid - q0 * 80;
      const int hn0 = q0 >> 1;
      const int h0 = q0 & 1;
      const bool valid0 = (hn0 == 0) || has_t1;
      const int t0 = hn0 ? t64_1 : t64_0;
      const uint4* wp0 = valid0
          ? (reinterpret_cast<const uint4*>(
                 w + ((size_t)t0 * units32 + g64 * 2 + h0) * 64 * bits) + loc0)
          : reinterpret_cast<const uint4*>(w);
      ptx_cp_async16_cg_zfill(&sm.s_wraw[st3][hn0][h0][loc0], wp0, valid0);
      if (tid < 64) {
        const int loc1 = tid + 16;
        const uint4* wp1 = has_t1
            ? (reinterpret_cast<const uint4*>(
                   w + ((size_t)t64_1 * units32 + g64 * 2 + 1) * 64 * bits) + loc1)
            : reinterpret_cast<const uint4*>(w);
        ptx_cp_async16_cg_zfill(&sm.s_wraw[st3][1][1][loc1], wp1, has_t1);
      }
    }
    ptx_cp_commit();
  };

  auto load_meta = [&](int ub, int unit) {
    if (tid < 128) {
      const int half_n = tid >> 6;
      const int loc_r = tid & 63;
      const int t64 = half_n ? t64_1 : t64_0;
      if (half_n == 0 || has_t1) {
        if constexpr (UNIFORM_Q4K) {
          const size_t sb_idx =
              ((size_t)t64 * units + unit) * 64 + loc_r;
          const float2 bf =
              *reinterpret_cast<const float2*>(biases + sb_idx * 8);
          sm.s_dw[ub][tid] = bf.x;
          sm.s_dmw[ub][tid] = bf.y;
        } else {
          const unsigned char* scp = scales +
              (((size_t)t64 * units + unit) * 64 + loc_r) * sc_unit_bytes;
          if constexpr (HAS_MIN) {
            const uint4 sc4 = *reinterpret_cast<const uint4*>(scp);
            *reinterpret_cast<uint2*>(&sm.s_sc[ub][tid * 8]) = make_uint2(
                __byte_perm(sc4.x, sc4.y, 0x6420u),
                __byte_perm(sc4.z, sc4.w, 0x6420u));
            const uint2 mp = make_uint2(
                __byte_perm(sc4.x, sc4.y, 0x7531u),
                __byte_perm(sc4.z, sc4.w, 0x7531u));
            uint4 mh;
            mh.x = kqp_h2_to_u32(__floats2half2_rn(
                (float)(mp.x & 0xffu), (float)((mp.x >> 8) & 0xffu)));
            mh.y = kqp_h2_to_u32(__floats2half2_rn(
                (float)((mp.x >> 16) & 0xffu), (float)(mp.x >> 24)));
            mh.z = kqp_h2_to_u32(__floats2half2_rn(
                (float)(mp.y & 0xffu), (float)((mp.y >> 8) & 0xffu)));
            mh.w = kqp_h2_to_u32(__floats2half2_rn(
                (float)((mp.y >> 16) & 0xffu), (float)(mp.y >> 24)));
            sm.s_m_h[ub][tid] = mh;
          } else {
            *reinterpret_cast<uint2*>(&sm.s_sc[ub][tid * 8]) =
                *reinterpret_cast<const uint2*>(scp);
          }
          const size_t bi =
              (((size_t)t64 * units + unit) * 64 + loc_r) * b_unit_entries;
          const unsigned short* biases_u16 =
              reinterpret_cast<const unsigned short*>(biases);
          sm.s_dw[ub][tid] = __half2float(__ushort_as_half(biases_u16[bi]));
          if constexpr (HAS_MIN) {
            sm.s_dmw[ub][tid] = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
          }
        }
      } else {
        if constexpr (!UNIFORM_Q4K) {
          *reinterpret_cast<uint2*>(&sm.s_sc[ub][tid * 8]) = make_uint2(0, 0);
        }
        sm.s_dw[ub][tid] = 0.0f;
        if constexpr (HAS_MIN) {
          sm.s_dmw[ub][tid] = 0.0f;
          if constexpr (!UNIFORM_Q4K) {
            sm.s_m_h[ub][tid] = make_uint4(0, 0, 0, 0);
          }
        }
      }
    }
  };
)cuda"
R"cuda(
  const int unp_h = tid >> 7;
  const int unp_r = tid & 127;
  const int unp_half_n = unp_r >> 6;
  const int unp_loc_r = unp_r & 63;
  const int unp_swz = (unp_r >> 1) & 3;

  auto unpack_stage = [&](int src3, int dst2, int g64) {
    const unsigned int* seg =
        reinterpret_cast<const unsigned int*>(sm.s_wraw[src3][unp_half_n][unp_h]) +
        unp_loc_r * bits;
    uint4 v0, v1;
    if constexpr (mode == 0 || mode == 3) {
      const unsigned int s0 = seg[0], s1 = seg[1], s2 = seg[2], s3 = seg[3];
      v0.x = kqp_unpack_four<mode>(s0 & 0xffffu);
      v0.y = kqp_unpack_four<mode>(s0 >> 16);
      v0.z = kqp_unpack_four<mode>(s1 & 0xffffu);
      v0.w = kqp_unpack_four<mode>(s1 >> 16);
      v1.x = kqp_unpack_four<mode>(s2 & 0xffffu);
      v1.y = kqp_unpack_four<mode>(s2 >> 16);
      v1.z = kqp_unpack_four<mode>(s3 & 0xffffu);
      v1.w = kqp_unpack_four<mode>(s3 >> 16);
    } else {
      const unsigned int s0 = seg[0], s1 = seg[1], s2 = seg[2], s3 = seg[3], s4 = seg[4];
      v0.x = kqp_unpack_four<1>(s0);
      v0.y = kqp_unpack_four<1>(__funnelshift_r(s0, s1, 20));
      v0.z = kqp_unpack_four<1>(s1 >> 8);
      v0.w = kqp_unpack_four<1>(__funnelshift_r(s1, s2, 28));
      v1.x = kqp_unpack_four<1>(__funnelshift_r(s2, s3, 16));
      v1.y = kqp_unpack_four<1>(s3 >> 4);
      v1.z = kqp_unpack_four<1>(__funnelshift_r(s3, s4, 24));
      v1.w = kqp_unpack_four<1>(s4 >> 12);
    }
    sm.s_w[dst2][unp_r][(unp_h * 2 + 0) ^ unp_swz] = v0;
    sm.s_w[dst2][unp_r][(unp_h * 2 + 1) ^ unp_swz] = v1;
    if constexpr (!UNIFORM_Q4K) {
      const int ub = (g64 >> 2) & 1;
      const int s_idx = (g64 & 3) * 2 + unp_h;
      if constexpr (mode == 3) {
        sm.s_wsc[dst2][unp_h][unp_r] =
            sm.s_dw[ub][unp_r] * (float)(signed char)sm.s_sc[ub][unp_r * 8 + s_idx];
      } else {
        sm.s_wsc[dst2][unp_h][unp_r] =
            sm.s_dw[ub][unp_r] * (float)sm.s_sc[ub][unp_r * 8 + s_idx];
      }
    }
  };

  float acc[8][4][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  cp_load(0, 0);
  load_meta(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();
  if (units64 > 1) {
    cp_load(1, 1);
  }
  unpack_stage(0, 0, 0);

  const int ld_a_r0 = wm * 128 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r0 = wn * 32 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int g64 = 0; g64 < units64; ++g64) {
    const int cur3 = g64 % 3;
    const int cur2 = g64 & 1;
    const int unit = g64 >> 2;
    const int p = g64 & 3;

    if (p == 0) {
      const int gm = m0 + tid;
      const float sc = (gm < M_pad) ? x_scales[(size_t)unit * M_pad + gm] : 0.0f;
      if (sc > 1e-20f) {
        sm.s_ratio[tid] = __fdividef(sm.s_prev_sc[tid], sc);
        sm.s_prev_sc[tid] = sc;
      } else {
        sm.s_ratio[tid] = 1.0f;
      }
      if constexpr (UNIFORM_Q4K) {
        int qsum_tot = 0;
        if (gm < M_pad) {
          const uint4 qv = *reinterpret_cast<const uint4*>(
              x_qsums + ((size_t)unit * M_pad + gm) * 8);
          qsum_tot =
              (int)(short)(qv.x & 0xffffu) + (int)(short)(qv.x >> 16) +
              (int)(short)(qv.y & 0xffffu) + (int)(short)(qv.y >> 16) +
              (int)(short)(qv.z & 0xffffu) + (int)(short)(qv.z >> 16) +
              (int)(short)(qv.w & 0xffffu) + (int)(short)(qv.w >> 16);
        }
        sm.s_qsum_tot[tid] = static_cast<float>(qsum_tot);
      } else if constexpr (HAS_MIN) {
        const uint4 qv = (gm < M_pad)
            ? *reinterpret_cast<const uint4*>(
                  x_qsums + ((size_t)unit * M_pad + gm) * 8)
            : make_uint4(0, 0, 0, 0);
        // Split each int16 qsum in [-4064, 4064] into exact FP16 even part
        // (q & ~1) and 1-bit odd part (q & 1) for K-slots 0..7 and 8..15.
        uint4 qh;
        unsigned int odd_mask = 0u;
        {
          const int a = (int)(short)(qv.x & 0xffffu);
          const int b = (int)(short)(qv.x >> 16);
          qh.x = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>((a & 1) | ((b & 1) << 1));
        }
        {
          const int a = (int)(short)(qv.y & 0xffffu);
          const int b = (int)(short)(qv.y >> 16);
          qh.y = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 2) | ((b & 1) << 3));
        }
        {
          const int a = (int)(short)(qv.z & 0xffffu);
          const int b = (int)(short)(qv.z >> 16);
          qh.z = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 4) | ((b & 1) << 5));
        }
        {
          const int a = (int)(short)(qv.w & 0xffffu);
          const int b = (int)(short)(qv.w >> 16);
          qh.w = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 6) | ((b & 1) << 7));
        }
        sm.s_qsum_h[tid] = qh;
        sm.s_qsum_odd[tid] = static_cast<unsigned char>(odd_mask);
      }
    }

    __syncthreads();
    if (g64 + 2 < units64) {
      cp_load((g64 + 2) % 3, g64 + 2);
    }
    if (p == 1 && unit + 1 < units) {
      load_meta((unit + 1) & 1, unit + 1);
    }

    if (p == 0 && g64 > 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl0 = wm * 128 + i * 16 + g;
        const float r0 = sm.s_ratio[rl0];
        const float r1 = sm.s_ratio[rl0 + 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j][0] *= r0;
          acc[i][j][1] *= r0;
          acc[i][j][2] *= r1;
          acc[i][j][3] *= r1;
        }
      }
    }
    if constexpr (UNIFORM_Q4K) {
      if (p == 0) {
        const int ub = unit & 1;
        const int c0 = wn * 32 + 2 * t;
        const float dm00 = sm.s_dmw[ub][c0],      dm01 = sm.s_dmw[ub][c0 + 1];
        const float dm10 = sm.s_dmw[ub][c0 + 8],  dm11 = sm.s_dmw[ub][c0 + 9];
        const float dm20 = sm.s_dmw[ub][c0 + 16], dm21 = sm.s_dmw[ub][c0 + 17];
        const float dm30 = sm.s_dmw[ub][c0 + 24], dm31 = sm.s_dmw[ub][c0 + 25];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl0 = wm * 128 + i * 16 + g;
          const float qs0 = sm.s_qsum_tot[rl0];
          const float qs1 = sm.s_qsum_tot[rl0 + 8];
          acc[i][0][0] = fmaf(dm00, qs0, acc[i][0][0]);
          acc[i][0][1] = fmaf(dm01, qs0, acc[i][0][1]);
          acc[i][0][2] = fmaf(dm00, qs1, acc[i][0][2]);
          acc[i][0][3] = fmaf(dm01, qs1, acc[i][0][3]);
          acc[i][1][0] = fmaf(dm10, qs0, acc[i][1][0]);
          acc[i][1][1] = fmaf(dm11, qs0, acc[i][1][1]);
          acc[i][1][2] = fmaf(dm10, qs1, acc[i][1][2]);
          acc[i][1][3] = fmaf(dm11, qs1, acc[i][1][3]);
          acc[i][2][0] = fmaf(dm20, qs0, acc[i][2][0]);
          acc[i][2][1] = fmaf(dm21, qs0, acc[i][2][1]);
          acc[i][2][2] = fmaf(dm20, qs1, acc[i][2][2]);
          acc[i][2][3] = fmaf(dm21, qs1, acc[i][2][3]);
          acc[i][3][0] = fmaf(dm30, qs0, acc[i][3][0]);
          acc[i][3][1] = fmaf(dm31, qs0, acc[i][3][1]);
          acc[i][3][2] = fmaf(dm30, qs1, acc[i][3][2]);
          acc[i][3][3] = fmaf(dm31, qs1, acc[i][3][3]);
        }
      }
    } else if constexpr (HAS_MIN) {
      if (p == 0) {
        const int ub = unit & 1;
        unsigned int bm[4];
        ptx_ldmatrix_x4(bm[0], bm[1], bm[2], bm[3], &sm.s_m_h[ub][wn * 32 + lane]);
        const int k_lo = 2 * t;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          unsigned int qa0, qa1;
          ptx_ldmatrix_x2(qa0, qa1, &sm.s_qsum_h[wm * 128 + i * 16 + (lane & 15)]);
          const unsigned int o0 = sm.s_qsum_odd[wm * 128 + i * 16 + g];
          const unsigned int o1 = sm.s_qsum_odd[wm * 128 + i * 16 + g + 8];
          const unsigned int qa2 =
              (((o0 >> k_lo) & 1u) * 0x3c00u) |
              ((((o0 >> (k_lo + 1)) & 1u) * 0x3c00u) << 16);
          const unsigned int qa3 =
              (((o1 >> k_lo) & 1u) * 0x3c00u) |
              ((((o1 >> (k_lo + 1)) & 1u) * 0x3c00u) << 16);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c0 = wn * 32 + j * 8 + 2 * t;
            const float d0 = sm.s_dmw[ub][c0];
            const float d1 = sm.s_dmw[ub][c0 + 1];
            float md0, md1, md2, md3;
            kqp_mma_m16n8k16_f16_z_v(
                md0, md1, md2, md3, qa0, qa1, qa2, qa3, bm[j], bm[j]);
            acc[i][j][0] = fmaf(d0, md0, acc[i][j][0]);
            acc[i][j][1] = fmaf(d1, md1, acc[i][j][1]);
            acc[i][j][2] = fmaf(d0, md2, acc[i][j][2]);
            acc[i][j][3] = fmaf(d1, md3, acc[i][j][3]);
          }
        }
      }
    }

#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      unsigned int bf[4][2];
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int br = ld_b_r0 + jp * 16;
        ptx_ldmatrix_x4(
            bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
            &sm.s_w[cur2][br][(h * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
      }
      const int c0 = wn * 32 + 2 * t;
      const float* wsc_row = UNIFORM_Q4K ? sm.s_dw[unit & 1] : sm.s_wsc[cur2][h];
      const float w00 = wsc_row[c0],      w01 = wsc_row[c0 + 1];
      const float w10 = wsc_row[c0 + 8],  w11 = wsc_row[c0 + 9];
      const float w20 = wsc_row[c0 + 16], w21 = wsc_row[c0 + 17];
      const float w30 = wsc_row[c0 + 24], w31 = wsc_row[c0 + 25];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        unsigned int a0, a1, a2, a3;
        const int ar = ld_a_r0 + i * 16;
        ptx_ldmatrix_x4(
            a0, a1, a2, a3,
            &sm.s_x[cur3][ar][(h * 2 + ld_a_c) ^ ((ar >> 1) & 3)]);
        int d0, d1, d2, d3, e0, e1, e2, e3;
        kqp_mma_m16n8k32_s8_z_v(d0, d1, d2, d3, a0, a1, a2, a3, bf[0][0], bf[0][1]);
        kqp_mma_m16n8k32_s8_z_v(e0, e1, e2, e3, a0, a1, a2, a3, bf[1][0], bf[1][1]);
        acc[i][0][0] = fmaf(w00, (float)d0, acc[i][0][0]);
        acc[i][0][1] = fmaf(w01, (float)d1, acc[i][0][1]);
        acc[i][0][2] = fmaf(w00, (float)d2, acc[i][0][2]);
        acc[i][0][3] = fmaf(w01, (float)d3, acc[i][0][3]);
        acc[i][1][0] = fmaf(w10, (float)e0, acc[i][1][0]);
        acc[i][1][1] = fmaf(w11, (float)e1, acc[i][1][1]);
        acc[i][1][2] = fmaf(w10, (float)e2, acc[i][1][2]);
        acc[i][1][3] = fmaf(w11, (float)e3, acc[i][1][3]);
        kqp_mma_m16n8k32_s8_z_v(d0, d1, d2, d3, a0, a1, a2, a3, bf[2][0], bf[2][1]);
        kqp_mma_m16n8k32_s8_z_v(e0, e1, e2, e3, a0, a1, a2, a3, bf[3][0], bf[3][1]);
        acc[i][2][0] = fmaf(w20, (float)d0, acc[i][2][0]);
        acc[i][2][1] = fmaf(w21, (float)d1, acc[i][2][1]);
        acc[i][2][2] = fmaf(w20, (float)d2, acc[i][2][2]);
        acc[i][2][3] = fmaf(w21, (float)d3, acc[i][2][3]);
        acc[i][3][0] = fmaf(w30, (float)e0, acc[i][3][0]);
        acc[i][3][1] = fmaf(w31, (float)e1, acc[i][3][1]);
        acc[i][3][2] = fmaf(w30, (float)e2, acc[i][3][2]);
        acc[i][3][3] = fmaf(w31, (float)e3, acc[i][3][3]);
      }
    }

    if (g64 + 1 < units64) {
      asm volatile("" ::: "memory");
      if (g64 + 2 < units64) {
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();
      unpack_stage((g64 + 1) % 3, (g64 + 1) & 1, g64 + 1);
    }
  }
  ptx_cp_wait<0>();

  constexpr int S_STRIDE = 128 + 8;
  nv_bfloat16* s_out = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  const size_t y_stride_u4 = (size_t)N >> 3;
  uint4* Y_u4 = reinterpret_cast<uint4*>(out);
#pragma unroll
  for (int hm = 0; hm < 2; ++hm) {
    __syncthreads();
    if (wm == hm) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl0 = i * 16 + g;
        const int rl1 = rl0 + 8;
        const float s0 = sm.s_prev_sc[hm * 128 + rl0];
        const float s1 = sm.s_prev_sc[hm * 128 + rl1];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int cl = wn * 32 + j * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
              __floats2bfloat162_rn(s0 * acc[i][j][0], s0 * acc[i][j][1]);
          *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
              __floats2bfloat162_rn(s1 * acc[i][j][2], s1 * acc[i][j][3]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int gm = m0 + hm * 128 + r;
      const int gn8 = (n0 >> 3) + c;
      if (gm < M && (gn8 << 3) < N) {
        Y_u4[(size_t)gm * y_stride_u4 + gn8] =
            *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
      }
    }
  }
}
)cuda"
R"cuda(
// High-occupancy 64(M) x 64(N) x 32(K/stage) direct BF16 Tensor-Core GEMM with
// optional Split-K for small-M / narrow-N prefill (e.g., Qwen3-VL T2I encode):
//   - 4 warps (128 threads, 2 M-warps x 2 N-warps): 32(M) x 32(N) per warp (32 acc regs)
//   - Single Tiled64 weight tile per CTA (N % 64 == 0, zero wasted N-cols)
//   - Static SMEM: 23,552 B (mode 0,3), 24,320 B (mode 1), 25,088 B (mode 2)
//     (<= 48 KB -> 0 opt-in SMEM, 3-4 CTAs/SM, 0 B spills on sm_80 & sm_121a)
//   - When SPLIT_K == false: writes BF16 [M, N] directly to `out`.
//   - When SPLIT_K == true:  writes FP32 [split_k, M, N] partials to `out`,
//     reduced by `kquant_splitk_reduce_f32_to_bf16`.
template <int mode, bool SPLIT_K, bool IS_UNIFORM = false>
__global__ __launch_bounds__(128, 3) void mlx_node_kquant_prefill_t64_bf16_64x64(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    void* __restrict__ out,
    int M, int N, int K, int split_k) {
  constexpr int bits = mode == 1 ? 5 : (mode == 2 ? 6 : 4);
  constexpr int TILE_V4 = 16 * bits; // 64, 80, or 96
  constexpr int sc_unit_bytes = mode == 3 ? 8 : 16;
  constexpr int b_unit_entries = (mode == 0 || mode == 1) ? 2 : 1;
  constexpr bool HAS_MIN = (mode == 0 || mode == 1);
  constexpr bool UNIFORM_Q4K = (mode == 0 && IS_UNIFORM);

  const int num_m_tiles = (M + 63) >> 6;
  const int num_n_tiles = N >> 6;
  constexpr int BAND_M = 8;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_n_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  const int sk = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles || (SPLIT_K && sk >= split_k)) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1; // 0..1 -> 32 rows (MT = 2)
  const int wn = warp & 1;  // 0..1 -> 32 cols (NT = 4)
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3
  const int m0 = m_tile * 64;
  const int n0 = n_tile * 64;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const int u_start = SPLIT_K ? ((units * sk) / split_k) : 0;
  const int u_end = SPLIT_K ? ((units * (sk + 1)) / split_k) : units;
  const int gk_start = u_start << 3;
  const int n_steps = (u_end - u_start) << 3;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  // Static SMEM: 23,552 B (mode 0,3), 24,320 B (mode 1), 25,088 B (mode 2).
  union Smem64 {
    struct {
      alignas(16) uint4 s_x[3][64][4];        // 12,288 B
      alignas(16) uint4 s_wraw[3][TILE_V4];   //  3,072..4,608 B
      alignas(16) uint4 s_w[2][64][4];        //  8,192 B
    } pipe;
    alignas(16) nv_bfloat16 s_out_bf16[64][64 + 8]; //  9,216 B <= 23,552 B
    alignas(16) float s_out_f32[64][64 + 4];        // 17,408 B <= 23,552 B
  };
  __shared__ Smem64 sm;

  const int unp_kh = tid >> 6; // 0..1
  const int unp_r = tid & 63;  // 0..63
  const int swz_r = (unp_r >> 1) & 3;

  auto cp_load = [&](int st3, int gk) {
    const size_t k_u4 = static_cast<size_t>(gk) * 4;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M);
      const uint4* xp =
          valid ? (x_u4 + static_cast<size_t>(gm) * x_stride_u4 + k_u4 + c) : x_u4;
      ptx_cp_async16_cg_zfill(&sm.pipe.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    if (tid < TILE_V4) {
      const uint4* w0 = reinterpret_cast<const uint4*>(
          w + (static_cast<size_t>(n_tile) * units32 + gk) * 64 * bits);
      ptx_cp_async16_cg(&sm.pipe.s_wraw[st3][tid], w0 + tid);
    }
    ptx_cp_commit();
  };

  float my_dw = 0.0f;
  float my_dmw;
  if constexpr (!HAS_MIN) {
    (void)my_dmw;
  } else {
    my_dmw = 0.0f;
  }
  uint4 my_sc4 = make_uint4(0, 0, 0, 0);
  int cached_unit = -1;

  auto unpack_stage = [&](int src3, int dst2, int gk) {
    const int unit = gk >> 3;
    const int s_idx = gk & 7;
    if (unit != cached_unit) {
      cached_unit = unit;
      if constexpr (UNIFORM_Q4K) {
        const size_t sb_idx =
            (static_cast<size_t>(n_tile) * units + unit) * 64 + unp_r;
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        my_dw = bf.x;
        my_dmw = bf.y;
      } else {
        const unsigned char* scp = scales +
            ((static_cast<size_t>(n_tile) * units + unit) * 64 + unp_r) * sc_unit_bytes;
        if constexpr (sc_unit_bytes == 16) {
          my_sc4 = *reinterpret_cast<const uint4*>(scp);
        } else {
          const uint2 sc2 = *reinterpret_cast<const uint2*>(scp);
          my_sc4 = make_uint4(sc2.x, sc2.y, 0, 0);
        }
        const size_t bi =
            ((static_cast<size_t>(n_tile) * units + unit) * 64 + unp_r) * b_unit_entries;
        const unsigned short* biases_u16 =
            reinterpret_cast<const unsigned short*>(biases);
        my_dw = __half2float(__ushort_as_half(biases_u16[bi]));
        if constexpr (HAS_MIN) {
          my_dmw = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
        }
      }
    }
    const unsigned int* seg =
        reinterpret_cast<const unsigned int*>(sm.pipe.s_wraw[src3]) + unp_r * bits;
    uint4 b0, b1;
    if constexpr (mode == 0) {
      const float sc = UNIFORM_Q4K
          ? my_dw
          : (my_dw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2));
      const float bias = UNIFORM_Q4K
          ? my_dmw
          : (my_dmw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2 + 1));
      b0 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2], sc, bias);
      b1 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2 + 1], sc, bias);
    } else if constexpr (mode == 1) {
      const float sc = my_dw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2);
      const float bias = my_dmw * (float)kqp_extract_u8_u4(my_sc4, s_idx * 2 + 1);
      unsigned int v0, v1, v2, v3;
      if (unp_kh == 0) {
        const unsigned int s0 = seg[0], s1 = seg[1], s2 = seg[2];
        v0 = kqp_unpack_four<1>(s0);
        v1 = kqp_unpack_four<1>(__funnelshift_r(s0, s1, 20));
        v2 = kqp_unpack_four<1>(s1 >> 8);
        v3 = kqp_unpack_four<1>(__funnelshift_r(s1, s2, 28));
      } else {
        const unsigned int s2 = seg[2], s3 = seg[3], s4 = seg[4];
        v0 = kqp_unpack_four<1>(__funnelshift_r(s2, s3, 16));
        v1 = kqp_unpack_four<1>(s3 >> 4);
        v2 = kqp_unpack_four<1>(__funnelshift_r(s3, s4, 24));
        v3 = kqp_unpack_four<1>(s4 >> 12);
      }
      b0 = kqp_pack8_u8_bf16_aff(v0, v1, sc, bias);
      b1 = kqp_pack8_u8_bf16_aff(v2, v3, sc, bias);
    } else if constexpr (mode == 2) {
      const float sc = my_dw *
          (float)(signed char)kqp_extract_u8_u4(my_sc4, s_idx * 2 + unp_kh);
      const unsigned int* p = seg + unp_kh * 3;
      const unsigned int s0 = p[0], s1 = p[1], s2 = p[2];
      b0 = kqp_pack8_q6_bf16_sc(s0, __funnelshift_r(s0, s1, 24), sc);
      b1 = kqp_pack8_q6_bf16_sc(__funnelshift_r(s1, s2, 16), s2 >> 8, sc);
    } else {
      const float sc = my_dw *
          (float)(signed char)kqp_extract_u8_u2(make_uint2(my_sc4.x, my_sc4.y), s_idx);
      const unsigned int s0 = seg[unp_kh * 2], s1 = seg[unp_kh * 2 + 1];
      b0 = kqp_pack8_s8_bf16_sc(
          kqp_unpack_four<3>(s0 & 0xffffu), kqp_unpack_four<3>(s0 >> 16), sc);
      b1 = kqp_pack8_s8_bf16_sc(
          kqp_unpack_four<3>(s1 & 0xffffu), kqp_unpack_four<3>(s1 >> 16), sc);
    }
    sm.pipe.s_w[dst2][unp_r][(unp_kh * 2 + 0) ^ swz_r] = b0;
    sm.pipe.s_w[dst2][unp_r][(unp_kh * 2 + 1) ^ swz_r] = b1;
  };
)cuda"
R"cuda(
  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  if (n_steps > 0) {
    cp_load(0, gk_start);
    ptx_cp_wait<0>();
    __syncthreads();
    if (n_steps > 1) {
      cp_load(1, gk_start + 1);
    }
    unpack_stage(0, 0, gk_start);

    const int ld_a_r0 = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_a_c = lane >> 4;
    const int ld_b_r0 = wn * 32 + (lane & 7) + (lane >> 4) * 8;
    const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur3 = step % 3;
      const int cur2 = step & 1;

      __syncthreads();
      if (step + 2 < n_steps) {
        cp_load((step + 2) % 3, gk_start + step + 2);
      }

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        unsigned int bf[4][2];
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
          const int br = ld_b_r0 + jp * 16;
          ptx_ldmatrix_x4(
              bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
              &sm.pipe.s_w[cur2][br][(ks * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
        }
        unsigned int a0[4], a1[4];
        ptx_ldmatrix_x4(
            a0[0], a0[1], a0[2], a0[3],
            &sm.pipe.s_x[cur3][ld_a_r0][(ks * 2 + ld_a_c) ^ ((ld_a_r0 >> 1) & 3)]);
        const int ar1 = ld_a_r0 + 16;
        ptx_ldmatrix_x4(
            a1[0], a1[1], a1[2], a1[3],
            &sm.pipe.s_x[cur3][ar1][(ks * 2 + ld_a_c) ^ ((ar1 >> 1) & 3)]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ptx_mma_m16n8k16_bf16_v(
              acc[0][j][0], acc[0][j][1], acc[0][j][2], acc[0][j][3],
              a0[0], a0[1], a0[2], a0[3], bf[j][0], bf[j][1]);
          ptx_mma_m16n8k16_bf16_v(
              acc[1][j][0], acc[1][j][1], acc[1][j][2], acc[1][j][3],
              a1[0], a1[1], a1[2], a1[3], bf[j][0], bf[j][1]);
        }
      }

      if (step + 1 < n_steps) {
        if (step + 2 < n_steps) {
          ptx_cp_wait<1>();
        } else {
          ptx_cp_wait<0>();
        }
        __syncthreads();
        unpack_stage((step + 1) % 3, (step + 1) & 1, gk_start + step + 1);
      }
    }
    ptx_cp_wait<0>();
  }

  __syncthreads();
  if constexpr (!SPLIT_K) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rl0 = wm * 32 + i * 16 + g;
      const int rl1 = rl0 + 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int cl = wn * 32 + j * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&sm.s_out_bf16[rl0][cl]) =
            __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<__nv_bfloat162*>(&sm.s_out_bf16[rl1][cl]) =
            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
      }
    }
    __syncthreads();
    const size_t y_stride_u4 = static_cast<size_t>(N) >> 3;
    uint4* Y_u4 = reinterpret_cast<uint4*>(out);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + r;
      const int gn8 = (n0 >> 3) + c;
      if (gm < M && (gn8 << 3) < N) {
        Y_u4[static_cast<size_t>(gm) * y_stride_u4 + gn8] =
            *reinterpret_cast<const uint4*>(&sm.s_out_bf16[r][c * 8]);
      }
    }
  } else {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int rl0 = wm * 32 + i * 16 + g;
      const int rl1 = rl0 + 8;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int cl = wn * 32 + j * 8 + 2 * t;
        sm.s_out_f32[rl0][cl]     = acc[i][j][0];
        sm.s_out_f32[rl0][cl + 1] = acc[i][j][1];
        sm.s_out_f32[rl1][cl]     = acc[i][j][2];
        sm.s_out_f32[rl1][cl + 1] = acc[i][j][3];
      }
    }
    __syncthreads();
    const size_t y_stride_f4 = static_cast<size_t>(N) >> 2;
    float4* Y_f4 = reinterpret_cast<float4*>(
        reinterpret_cast<float*>(out) +
        static_cast<size_t>(sk) * static_cast<size_t>(M) * static_cast<size_t>(N));
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int gm = m0 + r;
      const int gn4 = (n0 >> 2) + c;
      if (gm < M && (gn4 << 2) < N) {
        Y_f4[static_cast<size_t>(gm) * y_stride_f4 + gn4] =
            *reinterpret_cast<const float4*>(&sm.s_out_f32[r][c * 4]);
      }
    }
  }
}

// Vectorized Split-K FP32 -> BF16 reduction (`N % 64 == 0` => `total_elems % 4 == 0`).
extern "C" __global__ __launch_bounds__(256) void kquant_splitk_reduce_f32_to_bf16(
    const float* __restrict__ partials,
    nv_bfloat16* __restrict__ out,
    unsigned long long total_elems,
    int split_k) {
  const unsigned long long total_f4 = total_elems >> 2;
  const unsigned long long idx =
      static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= total_f4) {
    return;
  }
  const float4* p4 = reinterpret_cast<const float4*>(partials);
  float4 acc = p4[idx];
  for (int s = 1; s < split_k; ++s) {
    const float4 v = p4[static_cast<unsigned long long>(s) * total_f4 + idx];
    acc.x += v.x;
    acc.y += v.y;
    acc.z += v.z;
    acc.w += v.w;
  }
  __nv_bfloat162 o0 = __floats2bfloat162_rn(acc.x, acc.y);
  __nv_bfloat162 o1 = __floats2bfloat162_rn(acc.z, acc.w);
  uint2 packed;
  packed.x = *reinterpret_cast<const unsigned int*>(&o0);
  packed.y = *reinterpret_cast<const unsigned int*>(&o1);
  reinterpret_cast<uint2*>(out)[idx] = packed;
}
)cuda"
R"cuda(
// ============================================================================
// Fused Stacked `gate_up` SwiGLU (`silu(gate) * up`) Prefill Kernels for
// Q4_K / Q4_KU Tiled64 (`N = 2 * I`, `I % 64 == 0`, `K % 256 == 0`).
//   - Maps `t64_0 = n_tile` (64 cols of `gate`) and `t64_1 = n_tile + I/64`
//     (64 cols of `up`) into the SAME 128-col CTA!
//   - Each N-warp `wn` (0..3) loads 16 cols of `gate` (`jp=0`, rows `wn*16..+15`)
//     into `acc[i][0..1]` and the matching 16 cols of `up` (`jp=1`, rows
//     `64+wn*16..+15`) into `acc[i][2..3]` -> ZERO extra registers, ZERO extra
//     SMEM, ZERO SMEM exchange, 100% in-register FP32 `silu(gate) * up`!
// ============================================================================
__device__ __forceinline__ float kqp_swiglu_f32(float gate, float up) {
  return (gate * (1.0f / (1.0f + expf(-gate)))) * up;
}

// Direct BF16 Tensor-Core Fused SwiGLU GEMM (128(M) x 64(I) -> 128 N-cols/CTA)
// Dynamic SMEM: 47,104 B (identical to `mlx_node_kquant_prefill_t64_bf16<0>`).
template <bool IS_UNIFORM = false>
__global__ __launch_bounds__(256, 2) void mlx_node_kquant_prefill_t64_bf16_swiglu(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const nv_bfloat16* __restrict__ x,
    nv_bfloat16* __restrict__ out,
    int M, int I, int K) {
  constexpr int bits = 4;
  constexpr int TILE_V4 = 64;

  const int num_m_tiles = (M + 127) >> 7;
  const int num_i_tiles = I >> 6;
  constexpr int BAND_M = 8;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_i_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  if (n_tile >= num_i_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = m_tile * 128;
  const int i0 = n_tile * 64;
  const int t64_0 = n_tile;
  const int t64_1 = n_tile + num_i_tiles;
  const int units = K >> 8;
  const int units32 = K >> 5;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  struct DynSmem {
    alignas(16) uint4 s_x[3][128][4];        // 24576 B (reused as s_out: 18432 B <= 47104 B)
    alignas(16) uint4 s_wraw[3][2][TILE_V4]; //  6144 B
    alignas(16) uint4 s_w[2][128][4];        // 16384 B
  };
  extern __shared__ unsigned char dyn_smem[];
  DynSmem& sm = *reinterpret_cast<DynSmem*>(dyn_smem);

  const int unp_kh = tid >> 7;
  const int unp_r = tid & 127;
  const int unp_half_n = unp_r >> 6;
  const int unp_loc_r = unp_r & 63;
  const int unp_t64 = unp_half_n ? t64_1 : t64_0;
  const int swz_r = (unp_r >> 1) & 3;

  auto cp_load = [&](int st3, int gk) {
    const size_t k_u4 = static_cast<size_t>(gk) * 4;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M);
      const uint4* xp = valid ? (x_u4 + static_cast<size_t>(gm) * x_stride_u4 + k_u4 + c) : x_u4;
      ptx_cp_async16_cg_zfill(&sm.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    if (tid < TILE_V4) {
      const uint4* w0 = reinterpret_cast<const uint4*>(
          w + (static_cast<size_t>(t64_0) * units32 + gk) * 64 * bits);
      ptx_cp_async16_cg(&sm.s_wraw[st3][0][tid], w0 + tid);
    } else if (tid < 2 * TILE_V4) {
      const int loc = tid - TILE_V4;
      const uint4* w1 = reinterpret_cast<const uint4*>(
          w + (static_cast<size_t>(t64_1) * units32 + gk) * 64 * bits);
      ptx_cp_async16_cg(&sm.s_wraw[st3][1][loc], w1 + loc);
    }
    ptx_cp_commit();
  };

  float my_dw = 0.0f;
  float my_dmw = 0.0f;
  uint4 my_sc4 = make_uint4(0, 0, 0, 0);
  int cached_unit = -1;

  auto unpack_stage = [&](int src3, int dst2, int gk) {
    const int unit = gk >> 3;
    const int s_idx = gk & 7;
    if (unit != cached_unit) {
      cached_unit = unit;
      if constexpr (IS_UNIFORM) {
        const size_t sb_idx =
            (static_cast<size_t>(unp_t64) * units + unit) * 64 + unp_loc_r;
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        my_dw = bf.x;
        my_dmw = bf.y;
      } else {
        const unsigned char* scp = scales +
            ((static_cast<size_t>(unp_t64) * units + unit) * 64 + unp_loc_r) * 16;
        my_sc4 = *reinterpret_cast<const uint4*>(scp);
        const size_t bi =
            ((static_cast<size_t>(unp_t64) * units + unit) * 64 + unp_loc_r) * 2;
        const unsigned short* biases_u16 =
            reinterpret_cast<const unsigned short*>(biases);
        my_dw = __half2float(__ushort_as_half(biases_u16[bi]));
        my_dmw = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
      }
    }
    const unsigned int* seg =
        reinterpret_cast<const unsigned int*>(sm.s_wraw[src3][unp_half_n]) +
        unp_loc_r * bits;
    const float sc = IS_UNIFORM
        ? my_dw
        : (my_dw * static_cast<float>(kqp_extract_u8_u4(my_sc4, s_idx * 2)));
    const float bias = IS_UNIFORM
        ? my_dmw
        : (my_dmw * static_cast<float>(kqp_extract_u8_u4(my_sc4, s_idx * 2 + 1)));
    const uint4 b0 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2], sc, bias);
    const uint4 b1 = kqp_pack8_u4_bf16_aff(seg[unp_kh * 2 + 1], sc, bias);
    sm.s_w[dst2][unp_r][(unp_kh * 2 + 0) ^ swz_r] = b0;
    sm.s_w[dst2][unp_r][(unp_kh * 2 + 1) ^ swz_r] = b1;
  };

  float acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  cp_load(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();
  if (units32 > 1) {
    cp_load(1, 1);
  }
  unpack_stage(0, 0, 0);

  const int ld_a_r0 = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  // jp=0 -> gate cols wn*16..wn*16+15 (acc[i][0..1]);
  // jp=1 -> up   cols wn*16..wn*16+15 (acc[i][2..3]).
  const int ld_b_r0 = wn * 16 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int gk = 0; gk < units32; ++gk) {
    const int cur3 = gk % 3;
    const int cur2 = gk & 1;

    __syncthreads();
    if (gk + 2 < units32) {
      cp_load((gk + 2) % 3, gk + 2);
    }

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      unsigned int bf[4][2];
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int br = ld_b_r0 + jp * 64;
        ptx_ldmatrix_x4(
            bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
            &sm.s_w[cur2][br][(ks * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
      }
      unsigned int af[2][4];
      ptx_ldmatrix_x4(
          af[0][0], af[0][1], af[0][2], af[0][3],
          &sm.s_x[cur3][ld_a_r0][(ks * 2 + ld_a_c) ^ ((ld_a_r0 >> 1) & 3)]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i + 1 < 4) {
          const int ar = ld_a_r0 + (i + 1) * 16;
          ptx_ldmatrix_x4(
              af[(i + 1) & 1][0], af[(i + 1) & 1][1],
              af[(i + 1) & 1][2], af[(i + 1) & 1][3],
              &sm.s_x[cur3][ar][(ks * 2 + ld_a_c) ^ ((ar >> 1) & 3)]);
        }
        const int ca = i & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          ptx_mma_m16n8k16_bf16_v(
              acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
              af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf[j][0], bf[j][1]);
        }
      }
    }

    if (gk + 1 < units32) {
      if (gk + 2 < units32) {
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();
      unpack_stage((gk + 1) % 3, (gk + 1) & 1, gk + 1);
    }
  }
  ptx_cp_wait<0>();

  // In-register SwiGLU epilogue reusing dyn_smem (18,432 B <= 47,104 B).
  __syncthreads();
  nv_bfloat16* s_out = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  constexpr int S_STRIDE = 64 + 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rl0 = wm * 64 + i * 16 + g;
    const int rl1 = rl0 + 8;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int cl = wn * 16 + j * 8 + 2 * t;
      const float v0 = kqp_swiglu_f32(acc[i][j][0], acc[i][j + 2][0]);
      const float v1 = kqp_swiglu_f32(acc[i][j][1], acc[i][j + 2][1]);
      const float v2 = kqp_swiglu_f32(acc[i][j][2], acc[i][j + 2][2]);
      const float v3 = kqp_swiglu_f32(acc[i][j][3], acc[i][j + 2][3]);
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
          __floats2bfloat162_rn(v0, v1);
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
          __floats2bfloat162_rn(v2, v3);
    }
  }
  __syncthreads();
  const size_t y_stride_u4 = static_cast<size_t>(I) >> 3;
  uint4* Y_u4 = reinterpret_cast<uint4*>(out);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 3;
    const int c = idx & 7;
    const int gm = m0 + r;
    const int gi8 = (i0 >> 3) + c;
    if (gm < M && (gi8 << 3) < I) {
      Y_u4[static_cast<size_t>(gm) * y_stride_u4 + gi8] =
          *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
    }
  }
}
)cuda"
R"cuda(
// High-throughput 256(M) x 64(I) INT8 Tensor-Core Fused SwiGLU GEMM
// (`t64_0` = 64 cols `gate`, `t64_1` = 64 cols `up`, 128 N-cols/CTA, zero extra
// regs/SMEM vs `mlx_node_kquant_prefill_t64_int8_256<0, IS_UNIFORM>`).
// Dynamic SMEM: 83,008 B (IS_UNIFORM=true), 94,480 B (IS_UNIFORM=false).
template <bool IS_UNIFORM = false>
__global__ __launch_bounds__(256, 1) void mlx_node_kquant_prefill_t64_int8_256_swiglu(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int I, int K) {
  constexpr int bits = 4;
  constexpr int TILE_V4 = 64;

  const int num_m_tiles = (M_pad + 255) >> 8;
  const int num_i_tiles = I >> 6;
  constexpr int BAND_M = 4;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_i_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  if (n_tile >= num_i_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = m_tile * 256;
  const int i0 = n_tile * 64;
  const int t64_0 = n_tile;
  const int t64_1 = n_tile + num_i_tiles;
  const int units = K >> 8;
  const int units64 = K >> 6;
  const int units32 = K >> 5;

  struct DynSmem {
    alignas(16) uint4 s_x[3][256][4];           // 49152 B (first 18432 B reused as s_out)
    alignas(16) uint4 s_w[2][128][4];           // 16384 B
    alignas(16) uint4 s_wraw[3][2][2][TILE_V4]; // 12288 B
    alignas(16) float s_wsc[IS_UNIFORM ? 1 : 2][IS_UNIFORM ? 1 : 2][IS_UNIFORM ? 1 : 128];
    alignas(16) unsigned char s_sc[IS_UNIFORM ? 1 : 2][IS_UNIFORM ? 1 : (128 * 8)];
    alignas(16) float s_dw[2][128];             // 1024 B
    alignas(16) float s_dmw[2][128];            // 1024 B
    alignas(16) uint4 s_m_h[IS_UNIFORM ? 1 : 2][IS_UNIFORM ? 1 : 128];
    alignas(16) uint4 s_qsum_h[IS_UNIFORM ? 1 : 256];
    alignas(16) unsigned char s_qsum_odd[IS_UNIFORM ? 1 : 256];
    alignas(16) float s_qsum_tot[IS_UNIFORM ? 256 : 1];
    alignas(16) float s_ratio[256];
    alignas(16) float s_prev_sc[256];           // Offset >= 80 KB (disjoint from s_out)
  };
  extern __shared__ unsigned char dyn_smem[];
  DynSmem& sm = *reinterpret_cast<DynSmem*>(dyn_smem);
  sm.s_prev_sc[tid] = 1.0f;

  auto cp_load = [&](int st3, int g64) {
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M_pad);
      const uint4* xp = valid
          ? (reinterpret_cast<const uint4*>(
                 xq + (static_cast<size_t>(g64) * M_pad + gm) * 64) + c)
          : reinterpret_cast<const uint4*>(xq);
      ptx_cp_async16_cg_zfill(&sm.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    const int q = tid >> 6;
    const int loc = tid & 63;
    const int half_n = q >> 1;
    const int h = q & 1;
    const int t64 = half_n ? t64_1 : t64_0;
    const uint4* wp = reinterpret_cast<const uint4*>(
        w + (static_cast<size_t>(t64) * units32 + g64 * 2 + h) * 64 * bits) + loc;
    ptx_cp_async16_cg(&sm.s_wraw[st3][half_n][h][loc], wp);
    ptx_cp_commit();
  };

  auto load_meta = [&](int ub, int unit) {
    if (tid < 128) {
      const int half_n = tid >> 6;
      const int loc_r = tid & 63;
      const int t64 = half_n ? t64_1 : t64_0;
      if constexpr (IS_UNIFORM) {
        const size_t sb_idx =
            (static_cast<size_t>(t64) * units + unit) * 64 + loc_r;
        const float2 bf =
            *reinterpret_cast<const float2*>(biases + sb_idx * 8);
        sm.s_dw[ub][tid] = bf.x;
        sm.s_dmw[ub][tid] = bf.y;
      } else {
        const unsigned char* scp = scales +
            ((static_cast<size_t>(t64) * units + unit) * 64 + loc_r) * 16;
        const uint4 sc4 = *reinterpret_cast<const uint4*>(scp);
        *reinterpret_cast<uint2*>(&sm.s_sc[ub][tid * 8]) = make_uint2(
            __byte_perm(sc4.x, sc4.y, 0x6420u),
            __byte_perm(sc4.z, sc4.w, 0x6420u));
        const uint2 mp = make_uint2(
            __byte_perm(sc4.x, sc4.y, 0x7531u),
            __byte_perm(sc4.z, sc4.w, 0x7531u));
        uint4 mh;
        mh.x = kqp_h2_to_u32(__floats2half2_rn(
            static_cast<float>(mp.x & 0xffu), static_cast<float>((mp.x >> 8) & 0xffu)));
        mh.y = kqp_h2_to_u32(__floats2half2_rn(
            static_cast<float>((mp.x >> 16) & 0xffu), static_cast<float>(mp.x >> 24)));
        mh.z = kqp_h2_to_u32(__floats2half2_rn(
            static_cast<float>(mp.y & 0xffu), static_cast<float>((mp.y >> 8) & 0xffu)));
        mh.w = kqp_h2_to_u32(__floats2half2_rn(
            static_cast<float>((mp.y >> 16) & 0xffu), static_cast<float>(mp.y >> 24)));
        sm.s_m_h[ub][tid] = mh;
        const size_t bi =
            ((static_cast<size_t>(t64) * units + unit) * 64 + loc_r) * 2;
        const unsigned short* biases_u16 =
            reinterpret_cast<const unsigned short*>(biases);
        sm.s_dw[ub][tid] = __half2float(__ushort_as_half(biases_u16[bi]));
        sm.s_dmw[ub][tid] = -__half2float(__ushort_as_half(biases_u16[bi + 1]));
      }
    }
  };
)cuda"
R"cuda(
  const int unp_h = tid >> 7;
  const int unp_r = tid & 127;
  const int unp_half_n = unp_r >> 6;
  const int unp_loc_r = unp_r & 63;
  const int unp_swz = (unp_r >> 1) & 3;

  auto unpack_stage = [&](int src3, int dst2, int g64) {
    const unsigned int* seg =
        reinterpret_cast<const unsigned int*>(sm.s_wraw[src3][unp_half_n][unp_h]) +
        unp_loc_r * bits;
    const unsigned int s0 = seg[0], s1 = seg[1], s2 = seg[2], s3 = seg[3];
    uint4 v0, v1;
    v0.x = kqp_unpack_four<0>(s0 & 0xffffu);
    v0.y = kqp_unpack_four<0>(s0 >> 16);
    v0.z = kqp_unpack_four<0>(s1 & 0xffffu);
    v0.w = kqp_unpack_four<0>(s1 >> 16);
    v1.x = kqp_unpack_four<0>(s2 & 0xffffu);
    v1.y = kqp_unpack_four<0>(s2 >> 16);
    v1.z = kqp_unpack_four<0>(s3 & 0xffffu);
    v1.w = kqp_unpack_four<0>(s3 >> 16);
    sm.s_w[dst2][unp_r][(unp_h * 2 + 0) ^ unp_swz] = v0;
    sm.s_w[dst2][unp_r][(unp_h * 2 + 1) ^ unp_swz] = v1;
    if constexpr (!IS_UNIFORM) {
      const int ub = (g64 >> 2) & 1;
      const int s_idx = (g64 & 3) * 2 + unp_h;
      sm.s_wsc[dst2][unp_h][unp_r] =
          sm.s_dw[ub][unp_r] * static_cast<float>(sm.s_sc[ub][unp_r * 8 + s_idx]);
    }
  };

  float acc[8][4][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  cp_load(0, 0);
  load_meta(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();
  if (units64 > 1) {
    cp_load(1, 1);
  }
  unpack_stage(0, 0, 0);

  const int ld_a_r0 = wm * 128 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  // jp=0 -> gate cols wn*16..wn*16+15 (acc[i][0..1]);
  // jp=1 -> up   cols wn*16..wn*16+15 (acc[i][2..3]).
  const int ld_b_r0 = wn * 16 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int g64 = 0; g64 < units64; ++g64) {
    const int cur3 = g64 % 3;
    const int cur2 = g64 & 1;
    const int unit = g64 >> 2;
    const int p = g64 & 3;

    if (p == 0) {
      const int gm = m0 + tid;
      const float sc = (gm < M_pad) ? x_scales[static_cast<size_t>(unit) * M_pad + gm] : 0.0f;
      if (sc > 1e-20f) {
        sm.s_ratio[tid] = __fdividef(sm.s_prev_sc[tid], sc);
        sm.s_prev_sc[tid] = sc;
      } else {
        sm.s_ratio[tid] = 1.0f;
      }
      if constexpr (IS_UNIFORM) {
        int qsum_tot = 0;
        if (gm < M_pad) {
          const uint4 qv = *reinterpret_cast<const uint4*>(
              x_qsums + (static_cast<size_t>(unit) * M_pad + gm) * 8);
          qsum_tot =
              (int)(short)(qv.x & 0xffffu) + (int)(short)(qv.x >> 16) +
              (int)(short)(qv.y & 0xffffu) + (int)(short)(qv.y >> 16) +
              (int)(short)(qv.z & 0xffffu) + (int)(short)(qv.z >> 16) +
              (int)(short)(qv.w & 0xffffu) + (int)(short)(qv.w >> 16);
        }
        sm.s_qsum_tot[tid] = static_cast<float>(qsum_tot);
      } else {
        const uint4 qv = (gm < M_pad)
            ? *reinterpret_cast<const uint4*>(
                  x_qsums + (static_cast<size_t>(unit) * M_pad + gm) * 8)
            : make_uint4(0, 0, 0, 0);
        uint4 qh;
        unsigned int odd_mask = 0u;
        {
          const int a = (int)(short)(qv.x & 0xffffu);
          const int b = (int)(short)(qv.x >> 16);
          qh.x = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>((a & 1) | ((b & 1) << 1));
        }
        {
          const int a = (int)(short)(qv.y & 0xffffu);
          const int b = (int)(short)(qv.y >> 16);
          qh.y = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 2) | ((b & 1) << 3));
        }
        {
          const int a = (int)(short)(qv.z & 0xffffu);
          const int b = (int)(short)(qv.z >> 16);
          qh.z = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 4) | ((b & 1) << 5));
        }
        {
          const int a = (int)(short)(qv.w & 0xffffu);
          const int b = (int)(short)(qv.w >> 16);
          qh.w = kqp_h2_to_u32(__floats2half2_rn((float)(a & ~1), (float)(b & ~1)));
          odd_mask |= static_cast<unsigned int>(((a & 1) << 6) | ((b & 1) << 7));
        }
        sm.s_qsum_h[tid] = qh;
        sm.s_qsum_odd[tid] = static_cast<unsigned char>(odd_mask);
      }
    }

    __syncthreads();
    if (g64 + 2 < units64) {
      cp_load((g64 + 2) % 3, g64 + 2);
    }
    if (p == 1 && unit + 1 < units) {
      load_meta((unit + 1) & 1, unit + 1);
    }

    if (p == 0 && g64 > 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl0 = wm * 128 + i * 16 + g;
        const float r0 = sm.s_ratio[rl0];
        const float r1 = sm.s_ratio[rl0 + 8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          acc[i][j][0] *= r0;
          acc[i][j][1] *= r0;
          acc[i][j][2] *= r1;
          acc[i][j][3] *= r1;
        }
      }
    }
    if constexpr (IS_UNIFORM) {
      if (p == 0) {
        const int ub = unit & 1;
        const int c0_g = wn * 16 + 2 * t;
        const int c0_u = 64 + c0_g;
        const float dm00 = sm.s_dmw[ub][c0_g],     dm01 = sm.s_dmw[ub][c0_g + 1];
        const float dm10 = sm.s_dmw[ub][c0_g + 8], dm11 = sm.s_dmw[ub][c0_g + 9];
        const float dm20 = sm.s_dmw[ub][c0_u],     dm21 = sm.s_dmw[ub][c0_u + 1];
        const float dm30 = sm.s_dmw[ub][c0_u + 8], dm31 = sm.s_dmw[ub][c0_u + 9];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int rl0 = wm * 128 + i * 16 + g;
          const float qs0 = sm.s_qsum_tot[rl0];
          const float qs1 = sm.s_qsum_tot[rl0 + 8];
          acc[i][0][0] = fmaf(dm00, qs0, acc[i][0][0]);
          acc[i][0][1] = fmaf(dm01, qs0, acc[i][0][1]);
          acc[i][0][2] = fmaf(dm00, qs1, acc[i][0][2]);
          acc[i][0][3] = fmaf(dm01, qs1, acc[i][0][3]);
          acc[i][1][0] = fmaf(dm10, qs0, acc[i][1][0]);
          acc[i][1][1] = fmaf(dm11, qs0, acc[i][1][1]);
          acc[i][1][2] = fmaf(dm10, qs1, acc[i][1][2]);
          acc[i][1][3] = fmaf(dm11, qs1, acc[i][1][3]);
          acc[i][2][0] = fmaf(dm20, qs0, acc[i][2][0]);
          acc[i][2][1] = fmaf(dm21, qs0, acc[i][2][1]);
          acc[i][2][2] = fmaf(dm20, qs1, acc[i][2][2]);
          acc[i][2][3] = fmaf(dm21, qs1, acc[i][2][3]);
          acc[i][3][0] = fmaf(dm30, qs0, acc[i][3][0]);
          acc[i][3][1] = fmaf(dm31, qs0, acc[i][3][1]);
          acc[i][3][2] = fmaf(dm30, qs1, acc[i][3][2]);
          acc[i][3][3] = fmaf(dm31, qs1, acc[i][3][3]);
        }
      }
    } else {
      if (p == 0) {
        const int ub = unit & 1;
        unsigned int bm[4];
        const int m_idx = ((lane >> 4) * 64) + wn * 16 + (lane & 15);
        ptx_ldmatrix_x4(bm[0], bm[1], bm[2], bm[3], &sm.s_m_h[ub][m_idx]);
        const int k_lo = 2 * t;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          unsigned int qa0, qa1;
          ptx_ldmatrix_x2(qa0, qa1, &sm.s_qsum_h[wm * 128 + i * 16 + (lane & 15)]);
          const unsigned int o0 = sm.s_qsum_odd[wm * 128 + i * 16 + g];
          const unsigned int o1 = sm.s_qsum_odd[wm * 128 + i * 16 + g + 8];
          const unsigned int qa2 =
              (((o0 >> k_lo) & 1u) * 0x3c00u) |
              ((((o0 >> (k_lo + 1)) & 1u) * 0x3c00u) << 16);
          const unsigned int qa3 =
              (((o1 >> k_lo) & 1u) * 0x3c00u) |
              ((((o1 >> (k_lo + 1)) & 1u) * 0x3c00u) << 16);
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int c0 = ((j >= 2) ? 64 : 0) + wn * 16 + (j & 1) * 8 + 2 * t;
            const float d0 = sm.s_dmw[ub][c0];
            const float d1 = sm.s_dmw[ub][c0 + 1];
            float md0, md1, md2, md3;
            kqp_mma_m16n8k16_f16_z_v(
                md0, md1, md2, md3, qa0, qa1, qa2, qa3, bm[j], bm[j]);
            acc[i][j][0] = fmaf(d0, md0, acc[i][j][0]);
            acc[i][j][1] = fmaf(d1, md1, acc[i][j][1]);
            acc[i][j][2] = fmaf(d0, md2, acc[i][j][2]);
            acc[i][j][3] = fmaf(d1, md3, acc[i][j][3]);
          }
        }
      }
    }

#pragma unroll 1
    for (int h = 0; h < 2; ++h) {
      unsigned int bf[4][2];
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int br = ld_b_r0 + jp * 64;
        ptx_ldmatrix_x4(
            bf[2 * jp][0], bf[2 * jp][1], bf[2 * jp + 1][0], bf[2 * jp + 1][1],
            &sm.s_w[cur2][br][(h * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
      }
      const int c0_g = wn * 16 + 2 * t;
      const int c0_u = 64 + c0_g;
      const float* wsc_row = IS_UNIFORM ? sm.s_dw[unit & 1] : sm.s_wsc[cur2][h];
      const float w00 = wsc_row[c0_g],     w01 = wsc_row[c0_g + 1];
      const float w10 = wsc_row[c0_g + 8], w11 = wsc_row[c0_g + 9];
      const float w20 = wsc_row[c0_u],     w21 = wsc_row[c0_u + 1];
      const float w30 = wsc_row[c0_u + 8], w31 = wsc_row[c0_u + 9];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        unsigned int a0, a1, a2, a3;
        const int ar = ld_a_r0 + i * 16;
        ptx_ldmatrix_x4(
            a0, a1, a2, a3,
            &sm.s_x[cur3][ar][(h * 2 + ld_a_c) ^ ((ar >> 1) & 3)]);
        int d0, d1, d2, d3, e0, e1, e2, e3;
        kqp_mma_m16n8k32_s8_z_v(d0, d1, d2, d3, a0, a1, a2, a3, bf[0][0], bf[0][1]);
        kqp_mma_m16n8k32_s8_z_v(e0, e1, e2, e3, a0, a1, a2, a3, bf[1][0], bf[1][1]);
        acc[i][0][0] = fmaf(w00, (float)d0, acc[i][0][0]);
        acc[i][0][1] = fmaf(w01, (float)d1, acc[i][0][1]);
        acc[i][0][2] = fmaf(w00, (float)d2, acc[i][0][2]);
        acc[i][0][3] = fmaf(w01, (float)d3, acc[i][0][3]);
        acc[i][1][0] = fmaf(w10, (float)e0, acc[i][1][0]);
        acc[i][1][1] = fmaf(w11, (float)e1, acc[i][1][1]);
        acc[i][1][2] = fmaf(w10, (float)e2, acc[i][1][2]);
        acc[i][1][3] = fmaf(w11, (float)e3, acc[i][1][3]);
        kqp_mma_m16n8k32_s8_z_v(d0, d1, d2, d3, a0, a1, a2, a3, bf[2][0], bf[2][1]);
        kqp_mma_m16n8k32_s8_z_v(e0, e1, e2, e3, a0, a1, a2, a3, bf[3][0], bf[3][1]);
        acc[i][2][0] = fmaf(w20, (float)d0, acc[i][2][0]);
        acc[i][2][1] = fmaf(w21, (float)d1, acc[i][2][1]);
        acc[i][2][2] = fmaf(w20, (float)d2, acc[i][2][2]);
        acc[i][2][3] = fmaf(w21, (float)d3, acc[i][2][3]);
        acc[i][3][0] = fmaf(w30, (float)e0, acc[i][3][0]);
        acc[i][3][1] = fmaf(w31, (float)e1, acc[i][3][1]);
        acc[i][3][2] = fmaf(w30, (float)e2, acc[i][3][2]);
        acc[i][3][3] = fmaf(w31, (float)e3, acc[i][3][3]);
      }
    }

    if (g64 + 1 < units64) {
      asm volatile("" ::: "memory");
      if (g64 + 2 < units64) {
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();
      unpack_stage((g64 + 1) % 3, (g64 + 1) & 1, g64 + 1);
    }
  }
  ptx_cp_wait<0>();

  constexpr int S_STRIDE = 64 + 8;
  nv_bfloat16* s_out = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  const size_t y_stride_u4 = static_cast<size_t>(I) >> 3;
  uint4* Y_u4 = reinterpret_cast<uint4*>(out);
#pragma unroll
  for (int hm = 0; hm < 2; ++hm) {
    __syncthreads();
    if (wm == hm) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int rl0 = i * 16 + g;
        const int rl1 = rl0 + 8;
        const float s0 = sm.s_prev_sc[hm * 128 + rl0];
        const float s1 = sm.s_prev_sc[hm * 128 + rl1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int cl = wn * 16 + j * 8 + 2 * t;
          const float v0 = kqp_swiglu_f32(s0 * acc[i][j][0], s0 * acc[i][j + 2][0]);
          const float v1 = kqp_swiglu_f32(s0 * acc[i][j][1], s0 * acc[i][j + 2][1]);
          const float v2 = kqp_swiglu_f32(s1 * acc[i][j][2], s1 * acc[i][j + 2][2]);
          const float v3 = kqp_swiglu_f32(s1 * acc[i][j][3], s1 * acc[i][j + 2][3]);
          *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
              __floats2bfloat162_rn(v0, v1);
          *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
              __floats2bfloat162_rn(v2, v3);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + hm * 128 + r;
      const int gi8 = (i0 >> 3) + c;
      if (gm < M && (gi8 << 3) < I) {
        Y_u4[static_cast<size_t>(gm) * y_stride_u4 + gi8] =
            *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// Uniform Q4_K (`q4ku@t64`) High-Occupancy 2-CTA/SM Prefill (`Cand P-2`, M >= 128)
//   - `mlx_node_kquant_quantize_prefill_q4ku`: GS=256 int8 `xq [K/64, M_pad, 64]`
//     + `x_meta [K/256, M_pad] float2(scale, qsum_tot)` (1 warp / 256-elem group).
//   - `mlx_node_kquant_prefill_t64_q4ku_int8_128x64` (GEMM) and
//     `mlx_node_kquant_prefill_t64_q4ku_int8_128x32_swiglu` (SwiGLU):
//     41,984 B dyn SMEM (`carveout=100`), 2 CTAs/SM = 16 warps/SM, K=256 INT32
//     accum (0 s_ratio rescales), 0 B register spills.
// ============================================================================
__device__ __forceinline__ void kqp_mma_m16n8k32_s8_v(
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int& c0, int& c1, int& c2, int& c3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1;
  (void)c0; (void)c1; (void)c2; (void)c3;
#endif
}

extern "C" __global__ __launch_bounds__(256)
void mlx_node_kquant_quantize_prefill_q4ku(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ xq,
    float2* __restrict__ x_meta,
    int M, int M_pad, int K) {
  const int units = K >> 8;
  const long long total_groups = static_cast<long long>(M_pad) * units;
  const long long group =
      (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (group >= total_groups) return;
  const int unit = static_cast<int>(group / M_pad);
  const int row = static_cast<int>(group - static_cast<long long>(unit) * M_pad);
  const int s = lane >> 2;
  const int sub = lane & 3;
  const size_t base_xq =
      (static_cast<size_t>(unit * 4 + (s >> 1)) * M_pad + row) * 64 +
      (s & 1) * 32 + sub * 8;
  if (row >= M) {
    *reinterpret_cast<uint2*>(xq + base_xq) = make_uint2(0u, 0u);
    if (lane == 0) x_meta[group] = make_float2(0.0f, 0.0f);
    return;
  }
  const nv_bfloat16* x_ptr =
      x + static_cast<size_t>(row) * K + static_cast<size_t>(unit) * 256 + lane * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(x_ptr);
  const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(pairs[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, shift, 32));
  }
  const bool valid = (amax > 1e-17f) && isfinite(amax);
  const float inv = valid ? (127.0f / amax) : 0.0f;
  int q[8];
  int qsum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    q[k] = valid ? static_cast<int>(rintf(v[k] * inv)) : 0;
    qsum += q[k];
  }
#pragma unroll
  for (int shift = 1; shift < 32; shift <<= 1) {
    qsum += __shfl_xor_sync(0xffffffffu, qsum, shift, 32);
  }
  uint2 packed;
  packed.x = static_cast<unsigned int>(q[0] & 0xff) |
      (static_cast<unsigned int>(q[1] & 0xff) << 8) |
      (static_cast<unsigned int>(q[2] & 0xff) << 16) |
      (static_cast<unsigned int>(q[3] & 0xff) << 24);
  packed.y = static_cast<unsigned int>(q[4] & 0xff) |
      (static_cast<unsigned int>(q[5] & 0xff) << 8) |
      (static_cast<unsigned int>(q[6] & 0xff) << 16) |
      (static_cast<unsigned int>(q[7] & 0xff) << 24);
  *reinterpret_cast<uint2*>(xq + base_xq) = packed;
  if (lane == 0) {
    x_meta[group] =
        make_float2(valid ? (amax * (1.0f / 127.0f)) : 0.0f, static_cast<float>(qsum));
  }
}
)cuda"
R"cuda(
template <bool SWIGLU>
__device__ __forceinline__ void kqp_prefill_t64_q4ku_128x64_impl(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float2* __restrict__ x_meta,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int N_out, int K) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
  constexpr int bits = 4;
  const int num_m_tiles = (M_pad + 127) >> 7;
  const int num_n_tiles = SWIGLU ? (N_out >> 5) : (N_out >> 6);
  constexpr int BAND_M = 8;
  const int lin = static_cast<int>(blockIdx.x);
  const int tpb = BAND_M * num_n_tiles;
  const int band = lin / tpb;
  const int inb = lin - band * tpb;
  const int bm0 = band * BAND_M;
  const int brs = min(BAND_M, num_m_tiles - bm0);
  const int n_tile = inb / brs;
  const int m_tile = bm0 + (inb - n_tile * brs);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m0 = m_tile * 128;
  const int n0 = SWIGLU ? (n_tile * 32) : (n_tile * 64);
  const int units = K >> 8;
  const int units64 = K >> 6;
  const int units32 = K >> 5;

  const int tile_g = SWIGLU ? (n_tile >> 1) : n_tile;
  const int row_off = SWIGLU ? ((n_tile & 1) * 32) : 0;
  const int tile_u = SWIGLU ? (tile_g + (N_out >> 6)) : n_tile;
  if constexpr (!SWIGLU) {
    (void)row_off;
    (void)tile_u;
  }

  struct DynSmem {
    alignas(16) uint4 s_x[3][128][4];    // 24576 B (reused as s_out <= 18432 B)
    alignas(16) uint4 s_w[2][64][4];     //  8192 B
    alignas(16) uint4 s_wraw[3][2][64];  //  6144 B
    alignas(16) float s_dw[2][64];       //   512 B
    alignas(16) float s_dmw[2][64];      //   512 B
    alignas(16) float2 s_xmeta[2][128];  //  2048 B -> Total 41,984 B
  };
  extern __shared__ unsigned char dyn_smem[];
  DynSmem& sm = *reinterpret_cast<DynSmem*>(dyn_smem);

  auto cp_load = [&](int st3, int g64) {
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const bool valid = (gm < M_pad);
      const uint4* xp = valid
          ? (reinterpret_cast<const uint4*>(
                 xq + (static_cast<size_t>(g64) * M_pad + gm) * 64) + c)
          : reinterpret_cast<const uint4*>(xq);
      ptx_cp_async16_cg_zfill(&sm.s_x[st3][r][c ^ ((r >> 1) & 3)], xp, valid);
    }
    if (tid < 128) {
      if constexpr (!SWIGLU) {
        const int h = tid >> 6;
        const int loc = tid & 63;
        const uint4* wp = reinterpret_cast<const uint4*>(
            w + (static_cast<size_t>(tile_g) * units32 + g64 * 2 + h) * 64 * bits) + loc;
        ptx_cp_async16_cg(&sm.s_wraw[st3][h][loc], wp);
      } else {
        const int is_u = tid >> 6;
        const int h = (tid >> 5) & 1;
        const int loc = tid & 31;
        const int t64 = is_u ? tile_u : tile_g;
        const uint4* wp = reinterpret_cast<const uint4*>(
            w + ((static_cast<size_t>(t64) * units32 + g64 * 2 + h) * 64 + row_off) * bits) + loc;
        ptx_cp_async16_cg(&sm.s_wraw[st3][h][is_u * 32 + loc], wp);
      }
    }
    ptx_cp_commit();
  };

  auto load_meta = [&](int ub, int unit) {
    if (tid < 64) {
      size_t sb_idx;
      if constexpr (!SWIGLU) {
        sb_idx = (static_cast<size_t>(tile_g) * units + unit) * 64 + tid;
      } else {
        const int is_u = tid >> 5;
        const int loc = tid & 31;
        sb_idx = (static_cast<size_t>(is_u ? tile_u : tile_g) * units + unit) * 64 +
            row_off + loc;
      }
      const float2 bf = *reinterpret_cast<const float2*>(biases + sb_idx * 8);
      sm.s_dw[ub][tid] = bf.x;
      sm.s_dmw[ub][tid] = bf.y;
    } else if (tid >= 128) {
      const int r = tid - 128;
      const int gm = m0 + r;
      sm.s_xmeta[ub][r] = (gm < M_pad)
          ? x_meta[static_cast<size_t>(unit) * M_pad + gm]
          : make_float2(0.0f, 0.0f);
    }
  };

  const int unp_r = tid & 63;
  const int unp_kh = tid >> 6;
  const int unp_h = unp_kh >> 1;
  const int unp_sub = unp_kh & 1;
  const int unp_swz = (unp_r >> 1) & 3;
  auto unpack_stage = [&](int src3, int dst2) {
    const unsigned int* seg =
        reinterpret_cast<const unsigned int*>(sm.s_wraw[src3][unp_h]) +
        unp_r * bits + unp_sub * 2;
    const unsigned int s0 = seg[0], s1 = seg[1];
    uint4 v;
    v.x = kqp_unpack_four<0>(s0 & 0xffffu);
    v.y = kqp_unpack_four<0>(s0 >> 16);
    v.z = kqp_unpack_four<0>(s1 & 0xffffu);
    v.w = kqp_unpack_four<0>(s1 >> 16);
    sm.s_w[dst2][unp_r][unp_kh ^ unp_swz] = v;
  };

  float acc[4][2][4];
  int iacc[4][2][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
      iacc[i][j][0] = iacc[i][j][1] = iacc[i][j][2] = iacc[i][j][3] = 0;
    }
  }

  cp_load(0, 0);
  load_meta(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();
  if (units64 > 1) cp_load(1, 1);
  unpack_stage(0, 0);

  const int ld_a_r0 = wm * 64 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r0 = SWIGLU
      ? (((lane >> 4) * 32) + wn * 8 + (lane & 7))
      : (wn * 16 + (lane & 7) + (lane >> 4) * 8);
  const int ld_b_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int g64 = 0; g64 < units64; ++g64) {
    const int cur3 = g64 % 3;
    const int cur2 = g64 & 1;
    const int unit = g64 >> 2;
    const int p = g64 & 3;
    __syncthreads();
    if (g64 + 2 < units64) cp_load((g64 + 2) % 3, g64 + 2);
    if (p == 1 && unit + 1 < units) load_meta((unit + 1) & 1, unit + 1);

#pragma unroll
    for (int h = 0; h < 2; ++h) {
      unsigned int bf00, bf01, bf10, bf11;
      ptx_ldmatrix_x4(
          bf00, bf01, bf10, bf11,
          &sm.s_w[cur2][ld_b_r0][(h * 2 + ld_b_c) ^ ((ld_b_r0 >> 1) & 3)]);
      unsigned int af[2][4];
      ptx_ldmatrix_x4(
          af[0][0], af[0][1], af[0][2], af[0][3],
          &sm.s_x[cur3][ld_a_r0][(h * 2 + ld_a_c) ^ ((ld_a_r0 >> 1) & 3)]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (i + 1 < 4) {
          const int ar = ld_a_r0 + (i + 1) * 16;
          ptx_ldmatrix_x4(
              af[(i + 1) & 1][0], af[(i + 1) & 1][1],
              af[(i + 1) & 1][2], af[(i + 1) & 1][3],
              &sm.s_x[cur3][ar][(h * 2 + ld_a_c) ^ ((ar >> 1) & 3)]);
        }
        const int ca = i & 1;
        kqp_mma_m16n8k32_s8_v(
            af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf00, bf01,
            iacc[i][0][0], iacc[i][0][1], iacc[i][0][2], iacc[i][0][3]);
        kqp_mma_m16n8k32_s8_v(
            af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf10, bf11,
            iacc[i][1][0], iacc[i][1][1], iacc[i][1][2], iacc[i][1][3]);
      }
    }

    if (p == 3) {
      const int ub = unit & 1;
      const int c0_0 = SWIGLU ? (wn * 8 + 2 * t) : (wn * 16 + 2 * t);
      const int c0_1 = SWIGLU ? (32 + wn * 8 + 2 * t) : (wn * 16 + 8 + 2 * t);
      const float dw00 = sm.s_dw[ub][c0_0], dw01 = sm.s_dw[ub][c0_0 + 1];
      const float dm00 = sm.s_dmw[ub][c0_0], dm01 = sm.s_dmw[ub][c0_0 + 1];
      const float dw10 = sm.s_dw[ub][c0_1], dw11 = sm.s_dw[ub][c0_1 + 1];
      const float dm10 = sm.s_dmw[ub][c0_1], dm11 = sm.s_dmw[ub][c0_1 + 1];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl0 = wm * 64 + i * 16 + g;
        const float2 xm0 = sm.s_xmeta[ub][rl0];
        const float2 xm1 = sm.s_xmeta[ub][rl0 + 8];
        acc[i][0][0] = fmaf(xm0.x, fmaf(dw00, static_cast<float>(iacc[i][0][0]), dm00 * xm0.y), acc[i][0][0]);
        acc[i][0][1] = fmaf(xm0.x, fmaf(dw01, static_cast<float>(iacc[i][0][1]), dm01 * xm0.y), acc[i][0][1]);
        acc[i][0][2] = fmaf(xm1.x, fmaf(dw00, static_cast<float>(iacc[i][0][2]), dm00 * xm1.y), acc[i][0][2]);
        acc[i][0][3] = fmaf(xm1.x, fmaf(dw01, static_cast<float>(iacc[i][0][3]), dm01 * xm1.y), acc[i][0][3]);
        acc[i][1][0] = fmaf(xm0.x, fmaf(dw10, static_cast<float>(iacc[i][1][0]), dm10 * xm0.y), acc[i][1][0]);
        acc[i][1][1] = fmaf(xm0.x, fmaf(dw11, static_cast<float>(iacc[i][1][1]), dm11 * xm0.y), acc[i][1][1]);
        acc[i][1][2] = fmaf(xm1.x, fmaf(dw10, static_cast<float>(iacc[i][1][2]), dm10 * xm1.y), acc[i][1][2]);
        acc[i][1][3] = fmaf(xm1.x, fmaf(dw11, static_cast<float>(iacc[i][1][3]), dm11 * xm1.y), acc[i][1][3]);
        iacc[i][0][0] = iacc[i][0][1] = iacc[i][0][2] = iacc[i][0][3] = 0;
        iacc[i][1][0] = iacc[i][1][1] = iacc[i][1][2] = iacc[i][1][3] = 0;
      }
    }

    if (g64 + 1 < units64) {
      if (g64 + 2 < units64) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
      __syncthreads();
      unpack_stage((g64 + 1) % 3, (g64 + 1) & 1);
    }
  }
  ptx_cp_wait<0>();
  __syncthreads();

  nv_bfloat16* s_out = reinterpret_cast<nv_bfloat16*>(dyn_smem);
  const size_t y_stride_u4 = static_cast<size_t>(N_out) >> 3;
  uint4* Y_u4 = reinterpret_cast<uint4*>(out);
  if constexpr (!SWIGLU) {
    constexpr int S_STRIDE = 64 + 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl0 = wm * 64 + i * 16 + g;
      const int rl1 = rl0 + 8;
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int cl = wn * 16 + j * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
            __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + r;
      const int gn8 = (n0 >> 3) + c;
      if (gm < M && (gn8 << 3) < N_out) {
        Y_u4[static_cast<size_t>(gm) * y_stride_u4 + gn8] =
            *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
      }
    }
  } else {
    constexpr int S_STRIDE = 32 + 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl0 = wm * 64 + i * 16 + g;
      const int rl1 = rl0 + 8;
      const int cl = wn * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl0 * S_STRIDE + cl) =
          __floats2bfloat162_rn(
              kqp_swiglu_f32(acc[i][0][0], acc[i][1][0]),
              kqp_swiglu_f32(acc[i][0][1], acc[i][1][1]));
      *reinterpret_cast<__nv_bfloat162*>(s_out + rl1 * S_STRIDE + cl) =
          __floats2bfloat162_rn(
              kqp_swiglu_f32(acc[i][0][2], acc[i][1][2]),
              kqp_swiglu_f32(acc[i][0][3], acc[i][1][3]));
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      const int gi8 = (n0 >> 3) + c;
      if (gm < M && (gi8 << 3) < N_out) {
        Y_u4[static_cast<size_t>(gm) * y_stride_u4 + gi8] =
            *reinterpret_cast<const uint4*>(s_out + r * S_STRIDE + c * 8);
      }
    }
  }
#else
  (void)w; (void)biases; (void)xq; (void)x_meta; (void)out;
  (void)M; (void)M_pad; (void)N_out; (void)K;
#endif
}

extern "C" __global__ __launch_bounds__(256, 2)
void mlx_node_kquant_prefill_t64_q4ku_int8_128x64(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float2* __restrict__ x_meta,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int N, int K) {
  kqp_prefill_t64_q4ku_128x64_impl<false>(w, biases, xq, x_meta, out, M, M_pad, N, K);
}

extern "C" __global__ __launch_bounds__(256, 2)
void mlx_node_kquant_prefill_t64_q4ku_int8_128x32_swiglu(
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ biases,
    const unsigned char* __restrict__ xq,
    const float2* __restrict__ x_meta,
    nv_bfloat16* __restrict__ out,
    int M, int M_pad, int I, int K) {
  kqp_prefill_t64_q4ku_128x64_impl<true>(w, biases, xq, x_meta, out, M, M_pad, I, K);
}
)cuda"
