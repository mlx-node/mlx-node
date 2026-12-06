R"cuda(
#include <cuda_bf16.h>

// High-bandwidth BF16 -> BF16 small-row (M in 1..=32) GEMM kernels.
// Computes Y[M, N] = X[M, K] @ W[N, K]^T in FP32 accumulation, BF16 output.
//
// Three specialized paths cover the full M in 1..=32 range near the DRAM ceiling:
// 1. Primary path (sm_80+, K >= 128 && K % 16 == 0, N >= 512 for M <= 4 or N > 64 for M >= 5):
//    `mlx_node_bf16_gemm_few_mma<M_TILES, SPLIT_K>` (+ `_pair`)
//    2-stage cp.async.cg (K_TILE = 256 BF16 = 8 KB/stage, 2x 16B/thread) +
//    bank-conflict-free uint4 SMEM/X loads + 2 back-to-back m16n8k16 BF16 Tensor Core
//    MMAs per barrier + persistent CTA row loop with inter-row cp.async pipelining
//    and zero-bank-conflict reduction inside the consumed SMEM stage (16 KB total SMEM).
// 2. Tiny / narrow-N single-launch path (no Split-K, no malloc_async, no reduce):
//    `mlx_node_bf16_gemm_few_1row<M_CAP, NUM_WARPS>` (+ `_pair`)
//    1 CTA per output row, 4 or 8 warps cooperating across K with 2x pipelined
//    streaming uint4 loads and single-step parallel warp-0 reduction.
// 3. General fallback (sm < 80, K < 128, or K % 16 != 0 with N > 64):
//    `mlx_node_bf16_gemm_few_u4<M_CAP, NUM_WARPS, SPLIT_K>` (+ `_pair`)
//    1-row-per-warp streaming uint4 (0 B SMEM, 0 barriers) with optional Split-K.

__device__ __forceinline__ uint4 bf16f_ld_cs_u4(const uint4* ptr) {
  uint4 v;
  asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void bf16f_cp_async16_cg(
    void* smem_ptr, const void* glob_ptr) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  asm volatile(
      "cp.async.cg.shared.global [%0], [%1], 16;\n"
      :: "r"(addr), "l"(glob_ptr) : "memory");
#else
  (void)smem_ptr;
  (void)glob_ptr;
#endif
}

__device__ __forceinline__ void bf16f_cp_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void bf16f_cp_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void bf16f_mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
  (void)d0;
  (void)d1;
  (void)d2;
  (void)d3;
  (void)a0;
  (void)a1;
  (void)a2;
  (void)a3;
  (void)b0;
  (void)b1;
#endif
}

template <int M_CAP>
__device__ __forceinline__ void bf16f_u4_accum_step(
    const uint4& wv,
    const uint4* __restrict__ x_u4,
    size_t x_stride_u4,
    int kv,
    int M,
    float acc[M_CAP]) {
  const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 wf0 = __bfloat1622float2(wb[0]);
  const float2 wf1 = __bfloat1622float2(wb[1]);
  const float2 wf2 = __bfloat1622float2(wb[2]);
  const float2 wf3 = __bfloat1622float2(wb[3]);
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      const uint4 xv = x_u4[static_cast<size_t>(m) * x_stride_u4 + kv];
      const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 xf0 = __bfloat1622float2(xb[0]);
      const float2 xf1 = __bfloat1622float2(xb[1]);
      const float2 xf2 = __bfloat1622float2(xb[2]);
      const float2 xf3 = __bfloat1622float2(xb[3]);
      acc[m] = fmaf(xf0.x, wf0.x,
               fmaf(xf0.y, wf0.y,
               fmaf(xf1.x, wf1.x,
               fmaf(xf1.y, wf1.y, acc[m]))));
      acc[m] = fmaf(xf2.x, wf2.x,
               fmaf(xf2.y, wf2.y,
               fmaf(xf3.x, wf3.x,
               fmaf(xf3.y, wf3.y, acc[m]))));
    }
  }
}

template <int M_CAP, int NUM_WARPS>
__device__ __forceinline__ void bf16_gemm_few_1row_impl(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= N) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  constexpr int THREADS = NUM_WARPS * 32;

  const int k_vec = K >> 3;
  const uint4* w_row =
      reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * static_cast<size_t>(K));
  const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
  const size_t x_stride_u4 = static_cast<size_t>(k_vec);

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  if constexpr (M_CAP <= 8) {
    int kv = tid;
    for (; kv + THREADS < k_vec; kv += 2 * THREADS) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      const uint4 wv1 = bf16f_ld_cs_u4(w_row + kv + THREADS);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
      bf16f_u4_accum_step<M_CAP>(wv1, x_u4, x_stride_u4, kv + THREADS, M, acc);
    }
    if (kv < k_vec) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
    }
  } else {
    for (int kv = tid; kv < k_vec; kv += THREADS) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
    }
  }

  __shared__ float s_red[NUM_WARPS][M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        s_red[warp][m] = v;
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    float sum = 0.0f;
#pragma unroll
    for (int w = 0; w < NUM_WARPS; ++w) {
      sum += s_red[w][lane];
    }
    Y[static_cast<size_t>(lane) * static_cast<size_t>(N) + n] =
        __float2bfloat16_rn(sum);
  }
}

// Single-launch 1-row-per-CTA kernel for tiny/narrow N (no Split-K, no reduce).
// Grid: dim3(N), Block: dim3(32, NUM_WARPS).
template <int M_CAP, int NUM_WARPS>
__global__ __launch_bounds__(
    NUM_WARPS * 32,
    (NUM_WARPS == 4) ? ((M_CAP <= 4) ? 8 : ((M_CAP <= 16) ? 6 : 4))
                     : ((M_CAP <= 4) ? 4 : ((M_CAP <= 16) ? 3 : 2)))
void mlx_node_bf16_gemm_few_1row(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    nv_bfloat16* __restrict__ Y,
    int M, int N, int K) {
  bf16_gemm_few_1row_impl<M_CAP, NUM_WARPS>(X, W, Y, M, N, K);
}

// Batched 2-matrix 1-row-per-CTA kernel for tiny/narrow N.
// Grid: dim3(N, 2), Block: dim3(32, NUM_WARPS).
template <int M_CAP, int NUM_WARPS>
__global__ __launch_bounds__(
    NUM_WARPS * 32,
    (NUM_WARPS == 4) ? ((M_CAP <= 4) ? 8 : ((M_CAP <= 16) ? 6 : 4))
                     : ((M_CAP <= 4) ? 4 : ((M_CAP <= 16) ? 3 : 2)))
void mlx_node_bf16_gemm_few_1row_pair(
    const nv_bfloat16* __restrict__ X0,
    const nv_bfloat16* __restrict__ W0,
    nv_bfloat16* __restrict__ Y0,
    const nv_bfloat16* __restrict__ X1,
    const nv_bfloat16* __restrict__ W1,
    nv_bfloat16* __restrict__ Y1,
    int M, int N, int K) {
  const bool is1 = (blockIdx.y != 0);
  bf16_gemm_few_1row_impl<M_CAP, NUM_WARPS>(
      is1 ? X1 : X0, is1 ? W1 : W0, is1 ? Y1 : Y0, M, N, K);
}
)cuda"
R"cuda(
template <int M_CAP, int NUM_WARPS, bool SPLIT_K>
__device__ __forceinline__ void bf16_gemm_few_u4_impl(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    int split_idx, int num_splits) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int n = static_cast<int>(blockIdx.x) * NUM_WARPS + warp;
  if (n >= N) {
    return;
  }

  const int k_vec = K >> 3;  // K / 8 (each uint4 = 8 BF16s)
  const int k_chunks = (k_vec + 31) >> 5;  // 512B (32-uint4) aligned chunks
  const int chunk_start = SPLIT_K ? ((k_chunks * split_idx) / num_splits) : 0;
  const int chunk_end = SPLIT_K ? ((k_chunks * (split_idx + 1)) / num_splits) : k_chunks;
  const int kv_start = chunk_start << 5;
  const int kv_end_raw = chunk_end << 5;
  const int kv_end = (kv_end_raw < k_vec) ? kv_end_raw : k_vec;

  const uint4* w_row =
      reinterpret_cast<const uint4*>(W + static_cast<size_t>(n) * static_cast<size_t>(K));
  const uint4* x_u4 = reinterpret_cast<const uint4*>(X);
  const size_t x_stride_u4 = static_cast<size_t>(k_vec);

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  if constexpr (M_CAP <= 4) {
    float acc1[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      acc1[m] = 0.0f;
    }
    int kv = kv_start + lane;
    for (; kv + 32 < kv_end; kv += 64) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      const uint4 wv1 = bf16f_ld_cs_u4(w_row + kv + 32);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
      bf16f_u4_accum_step<M_CAP>(wv1, x_u4, x_stride_u4, kv + 32, M, acc1);
    }
    if (kv < kv_end) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
    }
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      acc[m] += acc1[m];
    }
  } else {
    for (int kv = kv_start + lane; kv < kv_end; kv += 32) {
      const uint4 wv0 = bf16f_ld_cs_u4(w_row + kv);
      bf16f_u4_accum_step<M_CAP>(wv0, x_u4, x_stride_u4, kv, M, acc);
    }
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      float v = acc[m];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
      }
      if (lane == 0) {
        if constexpr (SPLIT_K) {
          reinterpret_cast<float*>(Y)[(static_cast<size_t>(split_idx) * M + m) * N + n] = v;
        } else {
          reinterpret_cast<nv_bfloat16*>(Y)[static_cast<size_t>(m) * N + n] =
              __float2bfloat16_rn(v);
        }
      }
    }
  }
}

// General fallback streaming u4 kernel (sm < 80, K < 128, or K % 16 != 0).
// Grid: dim3((N + NUM_WARPS - 1) / NUM_WARPS, split_k), Block: dim3(32, NUM_WARPS).
template <int M_CAP, int NUM_WARPS, bool SPLIT_K>
__global__ __launch_bounds__(NUM_WARPS * 32, (M_CAP <= 4) ? 6 : 2)
void mlx_node_bf16_gemm_few_u4(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  bf16_gemm_few_u4_impl<M_CAP, NUM_WARPS, SPLIT_K>(
      X, W, Y, M, N, K, split_idx, num_splits);
}

// Batched 2-matrix general fallback streaming u4 kernel.
// Grid: dim3((N + NUM_WARPS - 1) / NUM_WARPS, split_k, 2), Block: dim3(32, NUM_WARPS).
template <int M_CAP, int NUM_WARPS, bool SPLIT_K>
__global__ __launch_bounds__(NUM_WARPS * 32, (M_CAP <= 4) ? 6 : 2)
void mlx_node_bf16_gemm_few_u4_pair(
    const nv_bfloat16* __restrict__ X0,
    const nv_bfloat16* __restrict__ W0,
    void* __restrict__ Y0,
    const nv_bfloat16* __restrict__ X1,
    const nv_bfloat16* __restrict__ W1,
    void* __restrict__ Y1,
    int M, int N, int K) {
  const bool is1 = (blockIdx.z != 0);
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  bf16_gemm_few_u4_impl<M_CAP, NUM_WARPS, SPLIT_K>(
      is1 ? X1 : X0, is1 ? W1 : W0, is1 ? Y1 : Y0,
      M, N, K, split_idx, num_splits);
}
)cuda"
R"cuda(
// 2-stage cp.async.cg (K_TILE = 256 BF16 = 8 KB/stage) + swizzled uint4 SMEM +
// 2x back-to-back m16n8k16 BF16 Tensor Core MMA + persistent CTA row loop with
// inter-row cp.async pipelining.
// Covers M in 1..=32 (M_TILES in 1..=4), sm_80+, K >= 128 && K % 16 == 0.
// Total SMEM = 16384 B (reduction aliases the consumed 8192 B stage while the
// next row's tile 0 streams into the opposite 8192 B stage).
template <int M_TILES, bool SPLIT_K>
__device__ __forceinline__ void bf16_gemm_few_mma_impl(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K,
    int split_idx, int num_splits) {
  const int row_start = static_cast<int>(blockIdx.x) * 16;
  if (row_start >= N) {
    return;
  }
  const int row_step = static_cast<int>(gridDim.x) * 16;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int num_tiles = K >> 8;  // full 256-BF16 tiles
  const int tail_k = K & 255;    // multiple of 16
  const int tile_start = SPLIT_K ? ((num_tiles * split_idx) / num_splits) : 0;
  const int tile_end = SPLIT_K ? ((num_tiles * (split_idx + 1)) / num_splits) : num_tiles;
  const int n_tiles_mine = tile_end - tile_start;
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 3;

  __shared__ uint4 s_w[2][16][32];  // 16384 B (2 stages x 8192 B, 0 bank conflicts)
  static_assert(sizeof(s_w[0]) >= 8 * 256 * sizeof(float), "stage must fit reduce buffer");

  const int ld_row = tid >> 4;
  const int ld_col = tid & 15;
  const int ld_rperm = ((ld_row & 1) << 2) | ((ld_row >> 1) & 3);
  const int ld_swz0 = ld_col ^ ld_rperm;

  const int col_u4 = warp * 4 + t;
  const int g_rperm = ((g & 1) << 2) | (g >> 1);
  const int swz_col = col_u4 ^ g_rperm;

  const uint4* w_base_u4 = reinterpret_cast<const uint4*>(W) + ld_col;
  const uint4* x_base_u4 = reinterpret_cast<const uint4*>(X) + col_u4;
  const uint4* x_g_u4 = x_base_u4 + static_cast<size_t>(g) * w_stride_u4;
  const size_t x_step8_u4 = w_stride_u4 * 8;

  const int init_ld_r = (row_start + ld_row < N) ? (row_start + ld_row) : (N - 1);
  const uint4* w_load_ptr = w_base_u4 + static_cast<size_t>(init_ld_r) * w_stride_u4;

  int stage = 0;
  if (n_tiles_mine > 0) {
    const uint4* w_init = w_load_ptr + static_cast<size_t>(tile_start) * 32;
    bf16f_cp_async16_cg(&s_w[0][ld_row][ld_swz0], w_init);
    bf16f_cp_async16_cg(&s_w[0][ld_row][ld_swz0 + 16], w_init + 16);
    bf16f_cp_commit();
    bf16f_cp_wait<0>();
    __syncthreads();
  }

  for (int row0 = row_start; row0 < N; row0 += row_step) {
    const int next_row0 = row0 + row_step;
    const bool has_next_row = (!SPLIT_K) && (next_row0 < N);

    float total[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      total[mt][0] = 0.0f;
      total[mt][1] = 0.0f;
      total[mt][2] = 0.0f;
      total[mt][3] = 0.0f;
    }

    int cur = stage;
    if (n_tiles_mine > 0) {
      for (int i = 0; i < n_tiles_mine; ++i) {
        const int nxt = cur ^ 1;
        if (i + 1 < n_tiles_mine) {
          const uint4* w_nxt =
              w_load_ptr + static_cast<size_t>(tile_start + i + 1) * 32;
          bf16f_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0], w_nxt);
          bf16f_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0 + 16], w_nxt + 16);
          bf16f_cp_commit();
        } else if (has_next_row) {
          const int next_ld_r =
              (next_row0 + ld_row < N) ? (next_row0 + ld_row) : (N - 1);
          w_load_ptr = w_base_u4 + static_cast<size_t>(next_ld_r) * w_stride_u4;
          const uint4* w_nxt =
              w_load_ptr + static_cast<size_t>(tile_start) * 32;
          bf16f_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0], w_nxt);
          bf16f_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0 + 16], w_nxt + 16);
          bf16f_cp_commit();
        }

        const uint4 w0 = s_w[cur][g][swz_col];
        const uint4 w1 = s_w[cur][g + 8][swz_col];
        const size_t x_tile_off = static_cast<size_t>(tile_start + i) * 32;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const uint4 xv = (m_idx < M)
              ? x_g_u4[static_cast<size_t>(mt) * x_step8_u4 + x_tile_off]
              : make_uint4(0u, 0u, 0u, 0u);
          bf16f_mma_m16n8k16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
          bf16f_mma_m16n8k16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }

        if (i + 1 < n_tiles_mine) {
          bf16f_cp_wait<0>();
          __syncthreads();
          cur = nxt;
        } else {
          stage = nxt;
        }
      }
    }

    // Tail (16..240 BF16s when K % 256 != 0) handled on the last split.
    if (tail_k > 0 && split_idx == num_splits - 1) {
      const int r0 = (row0 + g < N) ? (row0 + g) : (N - 1);
      const int r1 = (row0 + g + 8 < N) ? (row0 + g + 8) : (N - 1);
      for (int k_base = num_tiles * 256 + warp * 16; k_base < K; k_base += 128) {
        const int k_off = k_base + t * 4;
        const uint2 w0 = *reinterpret_cast<const uint2*>(
            W + static_cast<size_t>(r0) * static_cast<size_t>(K) + k_off);
        const uint2 w1 = *reinterpret_cast<const uint2*>(
            W + static_cast<size_t>(r1) * static_cast<size_t>(K) + k_off);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const uint2 xb = (m_idx < M)
              ? *reinterpret_cast<const uint2*>(
                    X + static_cast<size_t>(m_idx) * static_cast<size_t>(K) + k_off)
              : make_uint2(0u, 0u);
          bf16f_mma_m16n8k16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              w0.x, w1.x, w0.y, w1.y, xb.x, xb.y);
        }
      }
    }

    __syncthreads();
    float (*red)[256] = reinterpret_cast<float (*)[256]>(&s_w[cur][0][0]);
    const int red_slot = (t << 3) | g;
    const int out_n_loc = ((tid >> 2) & 8) | (tid & 7);
    const int out_ml = ((tid >> 3) & 8) | ((tid >> 2) & 6) | ((tid >> 7) & 1);
    const int n_col = row0 + out_n_loc;
#pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += 2) {
      if (mt_base > 0) {
        __syncthreads();
      }
      red[warp][0 + red_slot] = total[mt_base][0];
      red[warp][128 + red_slot] = total[mt_base][1];
      red[warp][32 + red_slot] = total[mt_base][2];
      red[warp][160 + red_slot] = total[mt_base][3];
      if constexpr (M_TILES > 1) {
        if (mt_base + 1 < M_TILES) {
          red[warp][64 + red_slot] = total[mt_base + 1][0];
          red[warp][192 + red_slot] = total[mt_base + 1][1];
          red[warp][96 + red_slot] = total[mt_base + 1][2];
          red[warp][224 + red_slot] = total[mt_base + 1][3];
        }
      }
      __syncthreads();

      const int m = mt_base * 8 + out_ml;
      if (m < M && n_col < N) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
          sum += red[ww][tid];
        }
        if constexpr (SPLIT_K) {
          reinterpret_cast<float*>(Y)[(static_cast<size_t>(split_idx) * M + m) * N + n_col] =
              sum;
        } else {
          reinterpret_cast<nv_bfloat16*>(Y)[static_cast<size_t>(m) * N + n_col] =
              __float2bfloat16_rn(sum);
        }
      }
    }

    if constexpr (SPLIT_K) {
      break;
    }
    if (has_next_row) {
      if (n_tiles_mine > 0) {
        bf16f_cp_wait<0>();
      }
      __syncthreads();
    }
  }
}

// Grid: dim3(num_ctas, split_k), Block: dim3(32, 8).
template <int M_TILES, bool SPLIT_K>
__global__ __launch_bounds__(256, M_TILES <= 2 ? 4 : 3)
void mlx_node_bf16_gemm_few_mma(
    const nv_bfloat16* __restrict__ X,
    const nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    int M, int N, int K) {
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  bf16_gemm_few_mma_impl<M_TILES, SPLIT_K>(
      X, W, Y, M, N, K, split_idx, num_splits);
}

// Batched 2-matrix BF16 Tensor Core MMA kernel.
// Grid: dim3(num_ctas, split_k, 2), Block: dim3(32, 8).
template <int M_TILES, bool SPLIT_K>
__global__ __launch_bounds__(256, M_TILES <= 2 ? 4 : 3)
void mlx_node_bf16_gemm_few_mma_pair(
    const nv_bfloat16* __restrict__ X0,
    const nv_bfloat16* __restrict__ W0,
    void* __restrict__ Y0,
    const nv_bfloat16* __restrict__ X1,
    const nv_bfloat16* __restrict__ W1,
    void* __restrict__ Y1,
    int M, int N, int K) {
  const bool is1 = (blockIdx.z != 0);
  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;
  bf16_gemm_few_mma_impl<M_TILES, SPLIT_K>(
      is1 ? X1 : X0, is1 ? W1 : W0, is1 ? Y1 : Y0,
      M, N, K, split_idx, num_splits);
}
)cuda"
R"cuda(
__device__ __forceinline__ void bf16_gemm_few_reduce_impl(
    const float* __restrict__ partials,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k) {
  const int total = M * N;
  const int idx =
      static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
      static_cast<int>(threadIdx.x);
  if ((total & 3) == 0) {
    const int total4 = total >> 2;
    if (idx < total4) {
      const float4* p4 = reinterpret_cast<const float4*>(partials);
      const size_t stride4 = static_cast<size_t>(total4);
      float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (split_k == 2) {
        const float4 a = p4[idx];
        const float4 b = p4[stride4 + idx];
        sum.x = a.x + b.x;
        sum.y = a.y + b.y;
        sum.z = a.z + b.z;
        sum.w = a.w + b.w;
      } else if (split_k == 3) {
        const float4 a = p4[idx];
        const float4 b = p4[stride4 + idx];
        const float4 c = p4[2 * stride4 + idx];
        sum.x = (a.x + b.x) + c.x;
        sum.y = (a.y + b.y) + c.y;
        sum.z = (a.z + b.z) + c.z;
        sum.w = (a.w + b.w) + c.w;
      } else {
        for (int s = 0; s < split_k; ++s) {
          const float4 v = p4[static_cast<size_t>(s) * stride4 + idx];
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
      }
      uint2 raw;
      const __nv_bfloat162 lo = __floats2bfloat162_rn(sum.x, sum.y);
      const __nv_bfloat162 hi = __floats2bfloat162_rn(sum.z, sum.w);
      raw.x = *reinterpret_cast<const unsigned int*>(&lo);
      raw.y = *reinterpret_cast<const unsigned int*>(&hi);
      reinterpret_cast<uint2*>(out)[idx] = raw;
    }
    return;
  }
  if (idx < total) {
    float sum = 0.0f;
    const size_t stride = static_cast<size_t>(total);
    for (int s = 0; s < split_k; ++s) {
      sum += partials[static_cast<size_t>(s) * stride + idx];
    }
    out[idx] = __float2bfloat16_rn(sum);
  }
}

// Deterministic Split-K partial reduction: [split_k, M, N] FP32 -> [M, N] BF16.
extern "C" __global__ __launch_bounds__(128, 4) void mlx_node_bf16_gemm_few_reduce(
    const float* __restrict__ partials,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k) {
  bf16_gemm_few_reduce_impl(partials, out, M, N, split_k);
}

// Batched 2-matrix Split-K partial reduction: Grid dim3((work + 127) / 128, 2).
extern "C" __global__ __launch_bounds__(128, 4) void mlx_node_bf16_gemm_few_reduce_pair(
    const float* __restrict__ partials0,
    nv_bfloat16* __restrict__ out0,
    const float* __restrict__ partials1,
    nv_bfloat16* __restrict__ out1,
    int M, int N, int split_k) {
  const bool is1 = (blockIdx.y != 0);
  bf16_gemm_few_reduce_impl(
      is1 ? partials1 : partials0, is1 ? out1 : out0, M, N, split_k);
}
)cuda"
