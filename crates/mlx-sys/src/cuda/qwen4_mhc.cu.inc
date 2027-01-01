R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// Qwen4 Fused mHC (Hyper-Connection) Mixer Kernels
// Supported Geometries:
//   - Qwen4-35B-A3B:     HC = 4, H = 2048, W = 8192,  R = 256
//   - Qwen3.8-Flash-Next: HC = 4, H = 2560, W = 10240, R = 320
// Quantization: Q8_0 (affine 8-bit, group_size=32, fp16 s+b),
//               MXFP8 (FP8 E4M3FN + UE8M0, group_size=32), AND dense BF16
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define Q4MHC_HAS_HW_BF16_CVT 1
#else
#define Q4MHC_HAS_HW_BF16_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define Q4MHC_HAS_HW_FP8_F16_CVT 1
#else
#define Q4MHC_HAS_HW_FP8_F16_CVT 0
#endif

// Exact UE8M0 scale byte -> FP32 (matches MLX / CUTLASS float_ue8m0_t):
//   e == 0      -> 2^-127 (0x00400000u)
//   e == 1..254 -> 2^(e - 127) (e << 23)
//   e == 255    -> quiet NaN (0x7FC00000u)
__device__ __forceinline__ float q4mhc_decode_ue8m0(unsigned int b) {
  const unsigned int e = b & 0xFFu;
  return __uint_as_float(
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23)));
}

__device__ __forceinline__ float2 q4mhc_decode_fp8_e4m3x2_unscaled(
    unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 =
      (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 =
      (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 q4mhc_e4m3x2_to_f2(unsigned short pair16) {
#if Q4MHC_HAS_HW_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q4MHC_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = q4mhc_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

template <int PAIR>
__device__ __forceinline__ unsigned int q4mhc_unpack_e4m3x2_bf16x2(unsigned int w) {
  const unsigned short pair16 =
      static_cast<unsigned short>((w >> (PAIR * 16)) & 0xFFFFu);
#if Q4MHC_HAS_HW_BF16_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return bf2;
#elif Q4MHC_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x, f.y);
  return *reinterpret_cast<const unsigned int*>(&bf);
#else
  const float2 f = q4mhc_decode_fp8_e4m3x2_unscaled(pair16);
  const __nv_bfloat162 bf = __floats2bfloat162_rn(f.x * 256.0f, f.y * 256.0f);
  return *reinterpret_cast<const unsigned int*>(&bf);
#endif
}

__device__ __forceinline__ float q4mhc_mxfp8_dot8_bf16x8(
    unsigned int u0, unsigned int u1, const uint4& xv) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 f0 = __bfloat1622float2(p[0]);
  const float2 f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]);
  const float2 f3 = __bfloat1622float2(p[3]);
  const float2 w0 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u0 & 0xFFFFu));
  const float2 w1 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u0 >> 16));
  const float2 w2 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u1 & 0xFFFFu));
  const float2 w3 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u1 >> 16));
  float d = fmaf(f0.x, w0.x, f0.y * w0.y);
  d = fmaf(f1.x, w1.x, fmaf(f1.y, w1.y, d));
  d = fmaf(f2.x, w2.x, fmaf(f2.y, w2.y, d));
  d = fmaf(f3.x, w3.x, fmaf(f3.y, w3.y, d));
  return d;
}

__device__ __forceinline__ float q4mhc_mxfp8_dot4_f32(
    unsigned int u, const float* sx) {
  const float2 w0 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u & 0xFFFFu));
  const float2 w1 = q4mhc_e4m3x2_to_f2(static_cast<unsigned short>(u >> 16));
  return fmaf(sx[0], w0.x, fmaf(sx[1], w0.y, fmaf(sx[2], w1.x, sx[3] * w1.y)));
}

template <bool IS_MXFP8>
struct Q4MhcDownN8Pipe;

template <>
struct Q4MhcDownN8Pipe<false> {
  uint4 w[2][8][128];   // 32,768 B
  __half sc[2][8][64];  // 2,048 B
  __half bi[2][8][64];  // 2,048 B
};

template <>
struct Q4MhcDownN8Pipe<true> {
  uint4 w[2][8][128];          // 32,768 B
  unsigned char sc[2][8][64];  // 1,024 B
};

template <bool IS_MXFP8, int ROW_U4, int GROUPS>
struct Q4MhcUpMmaStage;

template <int ROW_U4, int GROUPS>
struct Q4MhcUpMmaStage<false, ROW_U4, GROUPS> {
  uint4 w[4][16 * ROW_U4];
  __half sc[4][16 * GROUPS];
  __half bi[4][16 * GROUPS];
};

template <int ROW_U4, int GROUPS>
struct Q4MhcUpMmaStage<true, ROW_U4, GROUPS> {
  uint4 w[4][16 * ROW_U4];
  unsigned char sc[4][16 * GROUPS];
};

__device__ __forceinline__ float q4mhc_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ uint4 q4mhc_ld_cs_u4(const uint4* ptr) {
  return ptx_ld_cs_u4(ptr);
}

__device__ __forceinline__ void q4mhc_cp16(void* smem_ptr, const void* glob_ptr) {
  ptx_cp_async16_cg(smem_ptr, glob_ptr);
}

__device__ __forceinline__ void q4mhc_cp_commit() {
  ptx_cp_commit();
}

template <int N>
__device__ __forceinline__ void q4mhc_cp_wait() {
  ptx_cp_wait<N>();
}

__device__ __forceinline__ void q4mhc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  ptx_mma_m16n8k16_bf16_v(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
}

template <int PAIR>
__device__ __forceinline__ unsigned int q4mhc_unpack_u8x2_bf16x2(unsigned int w) {
  constexpr int shift = PAIR * 16;
  const float f0 = static_cast<float>((w >> shift) & 0xFFu);
  const float f1 = static_cast<float>((w >> (shift + 8)) & 0xFFu);
  const __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float q4mhc_sum_bf16x8(const uint4& v) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  const float2 f0 = __bfloat1622float2(p[0]);
  const float2 f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]);
  const float2 f3 = __bfloat1622float2(p[3]);
  return ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
}

__device__ __forceinline__ float q4mhc_precise_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + expf(fabsf(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ nv_bfloat16 q4mhc_bf16_sigmoid(nv_bfloat16 x) {
  return __float2bfloat16(q4mhc_precise_sigmoid_f32(__bfloat162float(x)));
}

__device__ __forceinline__ nv_bfloat16 q4mhc_bf16_silu(nv_bfloat16 x) {
  const nv_bfloat16 sig = q4mhc_bf16_sigmoid(x);
  return __float2bfloat16(__bfloat162float(x) * __bfloat162float(sig));
}

// ----------------------------------------------------------------------------
// Kernel 1: qwen4_inject_norm_cuda
// Fuses optional residual stream injection + per-stream RMSNorm over H in {2048, 2560}:
//   If HAS_INJECT:
//     x_out[m, s, h] = bf16(x[m, s, h] + bf16(branch[m, h] * inject_gate[m, s]))
//   normed[m, s, h] = bf16((float(r) / sqrtf(mean(r^2) + eps)) * (w[s, h] + w_off))
// Works for ANY M >= 1 (decode M=1..16 AND prefill M=1024+).
// Grid: dim3(4, M, 1), Block: dim3(H / 8, 1, 1) -> (H/8) threads * 8 BF16 = H!
// ----------------------------------------------------------------------------
template <int H, bool HAS_INJECT, bool W_FP32>
__global__ __launch_bounds__(H / 8, 4) void qwen4_inject_norm_cuda(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ branch,
    const nv_bfloat16* __restrict__ inject_gate,
    const void* __restrict__ norm_w,
    nv_bfloat16* __restrict__ x_out,
    nv_bfloat16* __restrict__ normed,
    int M,
    float eps,
    float weight_offset) {
  constexpr int W = 4 * H;
  constexpr int BLOCK = H / 8;
  constexpr int WARPS = BLOCK / 32;
  const int s = static_cast<int>(blockIdx.x);   // 0..3
  const int m = static_cast<int>(blockIdx.y);   // 0..M-1
  const int tid = static_cast<int>(threadIdx.x); // 0..BLOCK-1
  if (m >= M) {
    return;
  }

  const size_t stream_off = static_cast<size_t>(m) * W + static_cast<size_t>(s) * H;
  const uint4 xv = reinterpret_cast<const uint4*>(x + stream_off)[tid];
  float rf[8];
  float sq = 0.0f;

  if constexpr (HAS_INJECT) {
    const uint4 bv = reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * H)[tid];
    const float g = __bfloat162float(inject_gate[static_cast<size_t>(m) * 4 + s]);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
    const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
    uint4 rv;
    __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 xf = __bfloat1622float2(x2[j]);
      const float2 bf = __bfloat1622float2(b2[j]);
      const nv_bfloat16 sp0 = __float2bfloat16(bf.x * g);
      const nv_bfloat16 sp1 = __float2bfloat16(bf.y * g);
      const nv_bfloat16 r0 = __float2bfloat16(xf.x + __bfloat162float(sp0));
      const nv_bfloat16 r1 = __float2bfloat16(xf.y + __bfloat162float(sp1));
      r2[j] = __halves2bfloat162(r0, r1);
      const float f0 = __bfloat162float(r0);
      const float f1 = __bfloat162float(r1);
      rf[2 * j] = f0;
      rf[2 * j + 1] = f1;
      sq = fmaf(f0, f0, fmaf(f1, f1, sq));
    }
    ptx_st_cs_u4(reinterpret_cast<uint4*>(x_out + stream_off) + tid, rv);
  } else {
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(x2[j]);
      rf[2 * j] = f.x;
      rf[2 * j + 1] = f.y;
      sq = fmaf(f.x, f.x, fmaf(f.y, f.y, sq));
    }
  }

  __shared__ float warp_sums[WARPS];
  const int lane = tid & 31;
  const int warp = tid >> 5;
  sq = q4mhc_warp_sum(sq);
  if (lane == 0) {
    warp_sums[warp] = sq;
  }
  __syncthreads();

  if (warp == 0) {
    float tot = (lane < WARPS) ? warp_sums[lane] : 0.0f;
    tot = q4mhc_warp_sum(tot);
    if (lane == 0) {
      warp_sums[0] = 1.0f / sqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
    }
  }
  __syncthreads();
  const float inv_denom = warp_sums[0];

  const size_t w_base = static_cast<size_t>(s) * H + static_cast<size_t>(tid) * 8;
  uint4 nv;
  __nv_bfloat162* n2 = reinterpret_cast<__nv_bfloat162*>(&nv);

  if constexpr (W_FP32) {
    const float4 w0 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_w) + w_base);
    const float4 w1 = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(norm_w) + w_base + 4);
    const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      n2[j] = __floats2bfloat162_rn(
          (rf[2 * j] * inv_denom) * (wf[2 * j] + weight_offset),
          (rf[2 * j + 1] * inv_denom) * (wf[2 * j + 1] + weight_offset));
    }
  } else {
    const uint4 wv = *reinterpret_cast<const uint4*>(reinterpret_cast<const nv_bfloat16*>(norm_w) + w_base);
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 wf = __bfloat1622float2(w2[j]);
      n2[j] = __floats2bfloat162_rn(
          (rf[2 * j] * inv_denom) * (wf.x + weight_offset),
          (rf[2 * j + 1] * inv_denom) * (wf.y + weight_offset));
    }
  }
  reinterpret_cast<uint4*>(normed + stream_off)[tid] = nv;
}

// ----------------------------------------------------------------------------
// Kernel 1B: qwen4_inject_only_cuda
// Residual stream injection without RMSNorm:
//   x_out[m, s, h] = bf16(x[m, s, h] + bf16(branch[m, h] * inject_gate[m, s]))
// Grid: dim3(4, M, 1), Block: dim3(H / 8, 1, 1).
// ----------------------------------------------------------------------------
template <int H>
__global__ __launch_bounds__(H / 8, 4) void qwen4_inject_only_cuda(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ branch,
    const nv_bfloat16* __restrict__ inject_gate,
    nv_bfloat16* __restrict__ x_out,
    int M) {
  constexpr int W = 4 * H;
  const int s = static_cast<int>(blockIdx.x);   // 0..3
  const int m = static_cast<int>(blockIdx.y);   // 0..M-1
  const int tid = static_cast<int>(threadIdx.x); // 0..(H/8)-1
  if (m >= M) {
    return;
  }

  const size_t stream_off = static_cast<size_t>(m) * W + static_cast<size_t>(s) * H;
  const uint4 xv = reinterpret_cast<const uint4*>(x + stream_off)[tid];
  const uint4 bv = reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * H)[tid];
  const float g = __bfloat162float(inject_gate[static_cast<size_t>(m) * 4 + s]);
  uint4 rv;
  const nv_bfloat16* xe = reinterpret_cast<const nv_bfloat16*>(&xv);
  const nv_bfloat16* be = reinterpret_cast<const nv_bfloat16*>(&bv);
  nv_bfloat16* re = reinterpret_cast<nv_bfloat16*>(&rv);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const nv_bfloat16 sp = __float2bfloat16(__bfloat162float(be[j]) * g);
    re[j] = __float2bfloat16(__bfloat162float(xe[j]) + __bfloat162float(sp));
  }
  reinterpret_cast<uint4*>(x_out + stream_off)[tid] = rv;
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2A: qwen4_hc_down_act_u4_cuda (M_CAP in {1, 4} for M in 1..=4)
// Fuses Q8_0 (IS_MXFP8=false) or MXFP8 (IS_MXFP8=true) matmul:
//   down_act[m, n] = SiLU(bf16((normed[m] . W_down[n]) * 0.25f))    (n in 0..RANK-1)
//   inject_gate[m, s] = bf16(2.0f * sigmoid((normed[m] . W_inj[s]) * 0.25f)) (s in 0..3)
// INJ_MODE: 0=none, 1=same quant (Q8_0 or MXFP8), 2=dense BF16, 3=dense FP16, 4=dense FP32
// Grid: dim3(INJ_MODE ? (RANK+4) : RANK, 1, 1), Block: dim3(32, 4, 1).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int M_CAP, int INJ_MODE, bool IS_MXFP8 = false>
__global__ __launch_bounds__(128, 4) void qwen4_hc_down_act_u4_cuda(
    const nv_bfloat16* __restrict__ normed,
    const unsigned int* __restrict__ w_down,
    const void* __restrict__ sc_down,
    const __half* __restrict__ bi_down,
    const void* __restrict__ w_inj,
    const void* __restrict__ sc_inj,
    const __half* __restrict__ bi_inj,
    nv_bfloat16* __restrict__ down_act,
    nv_bfloat16* __restrict__ inject_gate,
    int M) {
  constexpr int K = W_DIM;
  constexpr int N_DOWN = RANK;
  constexpr int NUM_U4 = K >> 4;   // 640 (W=10240) or 512 (W=8192)
  constexpr int ITERS = NUM_U4 / 128; // 5 or 4
  constexpr int GROUPS = K >> 5;   // 320 or 256
  constexpr int X_U4 = K >> 3;     // 1280 or 1024

  const int bid = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const bool is_inj = (INJ_MODE != 0) && (bid >= N_DOWN);
  const int row = is_inj ? (bid - N_DOWN) : bid;

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  if (!is_inj || INJ_MODE == 1) {
    const uint4* w_row = is_inj
        ? (reinterpret_cast<const uint4*>(w_inj) + static_cast<size_t>(row) * NUM_U4)
        : (reinterpret_cast<const uint4*>(w_down) + static_cast<size_t>(row) * NUM_U4);
    if constexpr (IS_MXFP8) {
      const unsigned char* sc_row =
          reinterpret_cast<const unsigned char*>(is_inj ? sc_inj : sc_down) +
          static_cast<size_t>(row) * GROUPS;

#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        const int u = it * 128 + warp * 32 + lane;
        const uint4 wv = q4mhc_ld_cs_u4(w_row + u);
        const int g = u >> 1;
        const float sc = q4mhc_decode_ue8m0(sc_row[g]);
        const size_t x_off = static_cast<size_t>(u) * 2;

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
          if (M_CAP == 1 || m < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(normed) +
                static_cast<size_t>(m) * X_U4 + x_off;
            const uint4 x0 = xp[0];
            const uint4 x1 = xp[1];
            const float d = q4mhc_mxfp8_dot8_bf16x8(wv.x, wv.y, x0) +
                            q4mhc_mxfp8_dot8_bf16x8(wv.z, wv.w, x1);
            acc[m] = fmaf(sc, d, acc[m]);
          }
        }
      }
    } else {
      const __half* sc_row =
          reinterpret_cast<const __half*>(is_inj ? sc_inj : sc_down) +
          static_cast<size_t>(row) * GROUPS;
      const __half* bi_row = (is_inj ? bi_inj : bi_down) + static_cast<size_t>(row) * GROUPS;

#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        const int u = it * 128 + warp * 32 + lane;
        const uint4 wv = q4mhc_ld_cs_u4(w_row + u);
        const int g = u >> 1;
        const float sc = __half2float(sc_row[g]);
        const float bi = __half2float(bi_row[g]);
        const size_t x_off = static_cast<size_t>(u) * 2;

#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
          if (M_CAP == 1 || m < M) {
            const uint4* xp = reinterpret_cast<const uint4*>(normed) +
                static_cast<size_t>(m) * X_U4 + x_off;
            const uint4 x0 = xp[0];
            const uint4 x1 = xp[1];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            float d = 0.0f;
            float s = 0.0f;
            float2 f;
            unsigned int uu;

            uu = wv.x;
            f = __bfloat1622float2(p0[0]);
            d = fmaf(f.x, static_cast<float>(uu & 0xFFu),
                     fmaf(f.y, static_cast<float>((uu >> 8) & 0xFFu), d));
            s += f.x + f.y;
            f = __bfloat1622float2(p0[1]);
            d = fmaf(f.x, static_cast<float>((uu >> 16) & 0xFFu),
                     fmaf(f.y, static_cast<float>(uu >> 24), d));
            s += f.x + f.y;

            uu = wv.y;
            f = __bfloat1622float2(p0[2]);
            d = fmaf(f.x, static_cast<float>(uu & 0xFFu),
                     fmaf(f.y, static_cast<float>((uu >> 8) & 0xFFu), d));
            s += f.x + f.y;
            f = __bfloat1622float2(p0[3]);
            d = fmaf(f.x, static_cast<float>((uu >> 16) & 0xFFu),
                     fmaf(f.y, static_cast<float>(uu >> 24), d));
            s += f.x + f.y;

            uu = wv.z;
            f = __bfloat1622float2(p1[0]);
            d = fmaf(f.x, static_cast<float>(uu & 0xFFu),
                     fmaf(f.y, static_cast<float>((uu >> 8) & 0xFFu), d));
            s += f.x + f.y;
            f = __bfloat1622float2(p1[1]);
            d = fmaf(f.x, static_cast<float>((uu >> 16) & 0xFFu),
                     fmaf(f.y, static_cast<float>(uu >> 24), d));
            s += f.x + f.y;

            uu = wv.w;
            f = __bfloat1622float2(p1[2]);
            d = fmaf(f.x, static_cast<float>(uu & 0xFFu),
                     fmaf(f.y, static_cast<float>((uu >> 8) & 0xFFu), d));
            s += f.x + f.y;
            f = __bfloat1622float2(p1[3]);
            d = fmaf(f.x, static_cast<float>((uu >> 16) & 0xFFu),
                     fmaf(f.y, static_cast<float>(uu >> 24), d));
            s += f.x + f.y;

            acc[m] = fmaf(sc, d, fmaf(bi, s, acc[m]));
          }
        }
      }
    }
  } else {
    for (int idx = warp * 32 + lane; idx < X_U4; idx += 128) {
      float wf[8];
      if constexpr (INJ_MODE == 2) {
        const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(row) * X_U4 + idx];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(wp[j]);
          wf[2 * j] = f.x;
          wf[2 * j + 1] = f.y;
        }
      } else if constexpr (INJ_MODE == 3) {
        const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(row) * X_U4 + idx];
        const __half2* wp = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(wp[j]);
          wf[2 * j] = f.x;
          wf[2 * j + 1] = f.y;
        }
      } else {
        const float4* wp = reinterpret_cast<const float4*>(w_inj) +
            (static_cast<size_t>(row) * X_U4 + idx) * 2;
        const float4 a = wp[0];
        const float4 b = wp[1];
        wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
        wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
      }
#pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        if (M_CAP == 1 || m < M) {
          const uint4 xv = reinterpret_cast<const uint4*>(normed)[static_cast<size_t>(m) * X_U4 + idx];
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
          float d = 0.0f;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(xp[j]);
            d = fmaf(f.x, wf[2 * j], fmaf(f.y, wf[2 * j + 1], d));
          }
          acc[m] += d;
        }
      }
    }
  }

  __shared__ float smem[4][M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (M_CAP == 1 || m < M) {
      const float v = q4mhc_warp_sum(acc[m]);
      if (lane == 0) {
        smem[warp][m] = v;
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    const float sum = smem[0][lane] + smem[1][lane] + smem[2][lane] + smem[3][lane];
    const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
    if (is_inj) {
      const nv_bfloat16 sig = q4mhc_bf16_sigmoid(scaled);
      inject_gate[static_cast<size_t>(lane) * 4 + row] =
          __float2bfloat16(__bfloat162float(sig) * 2.0f);
    } else {
      down_act[static_cast<size_t>(lane) * N_DOWN + row] = q4mhc_bf16_silu(scaled);
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 2B: qwen4_hc_down_act_mma_n8_cuda (M >= 2, 2-stage cp.async.cg!)
// 100% full-width mma.m16n8k16 (A = X[16], B = W[8]):
//   - Supports Q8_0 (IS_MXFP8=false) and MXFP8 (IS_MXFP8=true)
//   - 8 output rows/CTA -> (RANK/8) CTAs + 1 inject CTA
//   - grid_y = (M + 15) / 16 supports verify (M <= 64) and larger M
// Grid: dim3(INJ_MODE ? (RANK/8 + 1) : (RANK/8), (M+15)/16, 1), Block: dim3(32, 8, 1).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int INJ_MODE, bool IS_MXFP8 = false>
__global__ __launch_bounds__(256, 3) void qwen4_hc_down_act_mma_n8_cuda(
    const nv_bfloat16* __restrict__ normed,
    const unsigned int* __restrict__ w_down,
    const void* __restrict__ sc_down,
    const __half* __restrict__ bi_down,
    const void* __restrict__ w_inj,
    const void* __restrict__ sc_inj,
    const __half* __restrict__ bi_inj,
    nv_bfloat16* __restrict__ down_act,
    nv_bfloat16* __restrict__ inject_gate,
    int M) {
  constexpr int K = W_DIM;
  constexpr int N_DOWN = RANK;
  constexpr int GROUPS = K >> 5;       // 320 (W=10240) or 256 (W=8192)
  constexpr int NUM_TILES = GROUPS / 64; // 5 or 4
  constexpr int W_U4 = K >> 4;         // 640 or 512
  constexpr int X_U4 = K >> 3;         // 1280 or 1024

  const int bid = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_cnt = (M - m_base < 16) ? (M - m_base) : 16;
  if (m_cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;  // 0..7
  const int t = lane & 3;   // 0..3

  const bool is_inj = (INJ_MODE != 0) && (bid == (N_DOWN / 8));
  const int row0 = is_inj ? 0 : (bid * 8);
  const int n_valid = is_inj ? 4 : 8;

  if (is_inj && INJ_MODE > 1) {
    __shared__ float red_inj[2][4][16];
    const int r = warp >> 1;    // 0..3
    const int sub = warp & 1;   // 0..1
    float acc_m[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc_m[m] = 0.0f;
    for (int idx = sub * 32 + lane; idx < X_U4; idx += 64) {
      float wf[8];
      if constexpr (INJ_MODE == 2) {
        const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(r) * X_U4 + idx];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(wp[j]);
          wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
        }
      } else if constexpr (INJ_MODE == 3) {
        const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(r) * X_U4 + idx];
        const __half2* wp = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(wp[j]);
          wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
        }
      } else {
        const float4* wp = reinterpret_cast<const float4*>(w_inj) +
            (static_cast<size_t>(r) * X_U4 + idx) * 2;
        const float4 a = wp[0]; const float4 b = wp[1];
        wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
        wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
      }
      for (int m = 0; m < m_cnt; ++m) {
        const uint4 xv = reinterpret_cast<const uint4*>(normed)[static_cast<size_t>(m_base + m) * X_U4 + idx];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(xp[j]);
          d = fmaf(f.x, wf[2 * j], fmaf(f.y, wf[2 * j + 1], d));
        }
        acc_m[m] += d;
      }
    }
    for (int m = 0; m < m_cnt; ++m) {
      const float v = q4mhc_warp_sum(acc_m[m]);
      if (lane == 0) red_inj[sub][r][m] = v;
    }
    __syncthreads();
    if (tid < m_cnt * 4) {
      const int m = tid >> 2;
      const int rr = tid & 3;
      const float sum = red_inj[0][rr][m] + red_inj[1][rr][m];
      const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
      inject_gate[static_cast<size_t>(m_base + m) * 4 + rr] =
          __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
    }
    return;
  }

  // 2-stage cp.async.cg buffer:
  //   Q8_0:  2 * (8*128*16B + 2*8*64*2B) = 36,864 B
  //   MXFP8: 2 * (8*128*16B +   8*64*1B) = 33,792 B
  union SharedDownN8 {
    Q4MhcDownN8Pipe<IS_MXFP8> pipe;
    float red[8][16][9];    // 4,608 B
  };
  __shared__ __align__(16) SharedDownN8 sh;

  const unsigned int* w_src = is_inj ? reinterpret_cast<const unsigned int*>(w_inj) : w_down;
  const void* sc_src = is_inj ? sc_inj : sc_down;
  const __half* bi_src = is_inj ? bi_inj : bi_down;

  // All 256 threads load 8 rows x 128 uint4 = 1024 uint4 (4 cp.async/thread, 16KB in flight!)
  const int ld_row0 = tid >> 7;        // 0..1
  const int ld_col = tid & 127;        // 0..127
  const int rl0 = (ld_row0 < n_valid) ? (row0 + ld_row0) : (row0 + n_valid - 1);
  const int rl1 = (ld_row0 + 2 < n_valid) ? (row0 + ld_row0 + 2) : (row0 + n_valid - 1);
  const int rl2 = (ld_row0 + 4 < n_valid) ? (row0 + ld_row0 + 4) : (row0 + n_valid - 1);
  const int rl3 = (ld_row0 + 6 < n_valid) ? (row0 + ld_row0 + 6) : (row0 + n_valid - 1);
  const uint4* w_ptr0 = reinterpret_cast<const uint4*>(w_src) + static_cast<size_t>(rl0) * W_U4 + ld_col;
  const uint4* w_ptr1 = reinterpret_cast<const uint4*>(w_src) + static_cast<size_t>(rl1) * W_U4 + ld_col;
  const uint4* w_ptr2 = reinterpret_cast<const uint4*>(w_src) + static_cast<size_t>(rl2) * W_U4 + ld_col;
  const uint4* w_ptr3 = reinterpret_cast<const uint4*>(w_src) + static_cast<size_t>(rl3) * W_U4 + ld_col;

  // Q8_0:  128 threads load 8x64 fp16 scales + 8x64 fp16 biases (16B each).
  // MXFP8:  32 threads load 8x64 u8 ue8m0 scales (16B each), zero bias loads!
  const bool is_sb = IS_MXFP8 ? (tid < 32) : (tid < 128);
  const int sb_is_bi = IS_MXFP8 ? 0 : ((tid >> 6) & 1);
  const int sb_row = IS_MXFP8 ? ((tid >> 2) & 7) : ((tid >> 3) & 7);
  const int sb_col = IS_MXFP8 ? ((tid & 3) * 16) : ((tid & 7) * 8);
  const int r_sb = (sb_row < n_valid) ? (row0 + sb_row) : (row0 + n_valid - 1);
  const unsigned char* sc_u8_ptr = IS_MXFP8
      ? (reinterpret_cast<const unsigned char*>(sc_src) +
         static_cast<size_t>(r_sb) * GROUPS + sb_col)
      : nullptr;
  const __half* sb_f16_ptr = (!IS_MXFP8)
      ? ((sb_is_bi ? bi_src : reinterpret_cast<const __half*>(sc_src)) +
         static_cast<size_t>(r_sb) * GROUPS + sb_col)
      : nullptr;

  auto issue_tile = [&](int stage, int tile) {
    const size_t off_u4 = static_cast<size_t>(tile) * 128;
    q4mhc_cp16(&sh.pipe.w[stage][ld_row0][ld_col], w_ptr0 + off_u4);
    q4mhc_cp16(&sh.pipe.w[stage][ld_row0 + 2][ld_col], w_ptr1 + off_u4);
    q4mhc_cp16(&sh.pipe.w[stage][ld_row0 + 4][ld_col], w_ptr2 + off_u4);
    q4mhc_cp16(&sh.pipe.w[stage][ld_row0 + 6][ld_col], w_ptr3 + off_u4);
    if (is_sb) {
      if constexpr (IS_MXFP8) {
        q4mhc_cp16(&sh.pipe.sc[stage][sb_row][sb_col],
                   sc_u8_ptr + static_cast<size_t>(tile) * 64);
      } else {
        __half* dst = sb_is_bi ? &sh.pipe.bi[stage][sb_row][sb_col]
                               : &sh.pipe.sc[stage][sb_row][sb_col];
        q4mhc_cp16(dst, sb_f16_ptr + static_cast<size_t>(tile) * 64);
      }
    }
    q4mhc_cp_commit();
  };

  issue_tile(0, 0);

  const bool valid_m0 = (g < m_cnt);
  const bool valid_m1 = (g + 8 < m_cnt);
  const uint4* x0_u4 = reinterpret_cast<const uint4*>(normed) +
      static_cast<size_t>(m_base + (valid_m0 ? g : 0)) * X_U4 + t;
  const uint4* x1_u4 = reinterpret_cast<const uint4*>(normed) +
      static_cast<size_t>(m_base + (valid_m1 ? (g + 8) : 0)) * X_U4 + t;

  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int tile = 0; tile < NUM_TILES; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if (tile + 1 < NUM_TILES) {
      issue_tile(nxt, tile + 1);
      q4mhc_cp_wait<1>();
    } else {
      q4mhc_cp_wait<0>();
    }
    __syncthreads();

    // Each of the 8 warps processes 8 groups of this 64-group tile!
#pragma unroll 2
    for (int dg = 0; dg < 8; ++dg) {
      const int local_grp = warp * 8 + dg;
      const int global_grp = tile * 64 + local_grp;
      const size_t x_grp_u4 = static_cast<size_t>(global_grp) * 4;

      const uint4 xv0 = valid_m0 ? x0_u4[x_grp_u4] : make_uint4(0, 0, 0, 0);
      const uint4 xv1 = valid_m1 ? x1_u4[x_grp_u4] : make_uint4(0, 0, 0, 0);
      const uint2 w2 = reinterpret_cast<const uint2*>(sh.pipe.w[cur][g])[local_grp * 4 + t];

      if constexpr (IS_MXFP8) {
        const unsigned int b0_0 = q4mhc_unpack_e4m3x2_bf16x2<0>(w2.x);
        const unsigned int b1_0 = q4mhc_unpack_e4m3x2_bf16x2<1>(w2.x);
        const unsigned int b0_1 = q4mhc_unpack_e4m3x2_bf16x2<0>(w2.y);
        const unsigned int b1_1 = q4mhc_unpack_e4m3x2_bf16x2<1>(w2.y);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4mhc_mma_m16n8k16_bf16(d0, d1, d2, d3, xv0.x, xv1.x, xv0.y, xv1.y, b0_0, b1_0);
        q4mhc_mma_m16n8k16_bf16(d0, d1, d2, d3, xv0.z, xv1.z, xv0.w, xv1.w, b0_1, b1_1);

        const float sc0 = q4mhc_decode_ue8m0(sh.pipe.sc[cur][2 * t][local_grp]);
        const float sc1 = q4mhc_decode_ue8m0(sh.pipe.sc[cur][2 * t + 1][local_grp]);
        total[0] = fmaf(sc0, d0, total[0]);
        total[1] = fmaf(sc1, d1, total[1]);
        total[2] = fmaf(sc0, d2, total[2]);
        total[3] = fmaf(sc1, d3, total[3]);
      } else {
        float s0 = valid_m0 ? q4mhc_sum_bf16x8(xv0) : 0.0f;
        float s1 = valid_m1 ? q4mhc_sum_bf16x8(xv1) : 0.0f;
        s0 += __shfl_xor_sync(0xffffffffu, s0, 1);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 2);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 1);
        s1 += __shfl_xor_sync(0xffffffffu, s1, 2);

        const unsigned int b0_0 = q4mhc_unpack_u8x2_bf16x2<0>(w2.x);
        const unsigned int b1_0 = q4mhc_unpack_u8x2_bf16x2<1>(w2.x);
        const unsigned int b0_1 = q4mhc_unpack_u8x2_bf16x2<0>(w2.y);
        const unsigned int b1_1 = q4mhc_unpack_u8x2_bf16x2<1>(w2.y);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        q4mhc_mma_m16n8k16_bf16(d0, d1, d2, d3, xv0.x, xv1.x, xv0.y, xv1.y, b0_0, b1_0);
        q4mhc_mma_m16n8k16_bf16(d0, d1, d2, d3, xv0.z, xv1.z, xv0.w, xv1.w, b0_1, b1_1);

        const float sc0 = __half2float(sh.pipe.sc[cur][2 * t][local_grp]);
        const float bi0 = __half2float(sh.pipe.bi[cur][2 * t][local_grp]);
        const float sc1 = __half2float(sh.pipe.sc[cur][2 * t + 1][local_grp]);
        const float bi1 = __half2float(sh.pipe.bi[cur][2 * t + 1][local_grp]);
        total[0] = fmaf(sc0, d0, fmaf(bi0, s0, total[0]));
        total[1] = fmaf(sc1, d1, fmaf(bi1, s0, total[1]));
        total[2] = fmaf(sc0, d2, fmaf(bi0, s1, total[2]));
        total[3] = fmaf(sc1, d3, fmaf(bi1, s1, total[3]));
      }
    }
    __syncthreads();
  }

  sh.red[warp][g][2 * t] = total[0];
  sh.red[warp][g][2 * t + 1] = total[1];
  sh.red[warp][g + 8][2 * t] = total[2];
  sh.red[warp][g + 8][2 * t + 1] = total[3];
  __syncthreads();

  if (tid < m_cnt * n_valid) {
    const int m = tid / n_valid;
    const int n_local = tid - m * n_valid;
    float sum = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      sum += sh.red[ww][m][n_local];
    }
    const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
    if (is_inj) {
      inject_gate[static_cast<size_t>(m_base + m) * 4 + n_local] =
          __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
    } else {
      down_act[static_cast<size_t>(m_base + m) * N_DOWN + row0 + n_local] = q4mhc_bf16_silu(scaled);
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3: qwen4_hc_up_mix_mma_cuda (ALL M in 1..=128 via M_TILES in {1, 2}!)
// Fuses Q8_0 (IS_MXFP8=false) or MXFP8 (IS_MXFP8=true) up-projection (K in {256, 320})
// + sigmoid(up)*normed + 4-stream mean:
//   mixed[m, h] = bf16(0.25f * sum_{s=0..3} bf16(sigmoid(bf16(down_act[m] . W_up[s*H+h]))
//                                                * normed[m, s*H+h]))
// NEVER writes [M, 4*H] to DRAM!
// Grid: dim3(H / 16, (M + M_BLK - 1) / M_BLK, 1), Block: dim3(32, 4, 1) -> 1 warp/stream!
// ----------------------------------------------------------------------------
template <int H, int RANK, int M_TILES, bool IS_MXFP8 = false>
__global__ __launch_bounds__(128, 3) void qwen4_hc_up_mix_mma_cuda(
    const nv_bfloat16* __restrict__ down_act,
    const unsigned int* __restrict__ w_up,
    const void* __restrict__ sc_up,
    const __half* __restrict__ bi_up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed,
    int M) {
  constexpr int W = 4 * H;
  constexpr int K = RANK;
  constexpr int GROUPS = K >> 5;        // 10 (RANK=320) or 8 (RANK=256)
  constexpr int ROW_U4 = K >> 4;        // 20 or 16
  constexpr int W_ITERS = (16 * ROW_U4) / 32; // 10 or 8
  constexpr int SB_U4 = IS_MXFP8 ? ((16 * GROUPS) / 16) : ((16 * GROUPS) / 8); // 8/10 or 16/20
  constexpr int X_ROW_U4 = K >> 3;      // 40 or 32
  constexpr int M_BLK = M_TILES * 8;

  const int h0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_BLK;
  const int m_cnt = (M - m0 < M_BLK) ? (M - m0) : M_BLK;
  if (m_cnt <= 0) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const int s = static_cast<int>(threadIdx.y); // stream 0..3
  const int tid = s * 32 + lane;
  const int g = lane >> 2; // 0..7
  const int t = lane & 3;  // 0..3

  union SharedUpMma {
    Q4MhcUpMmaStage<IS_MXFP8, ROW_U4, GROUPS> stage;
    float prod[4][M_BLK][16];
  };
  __shared__ __align__(16) SharedUpMma sh;
  __shared__ __align__(16) nv_bfloat16 sX[M_BLK][K];
  __shared__ float sXSum[IS_MXFP8 ? 1 : M_BLK][IS_MXFP8 ? 1 : GROUPS];

  // Issue ALL cold-DRAM W_up + scales (+ biases for Q8_0) cp.async.cg FIRST!
  const size_t w_row0 = static_cast<size_t>(s) * H + h0;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_up) + w_row0 * ROW_U4;
#pragma unroll
  for (int it = 0; it < W_ITERS; ++it) {
    const int idx = it * 32 + lane;
    q4mhc_cp16(&sh.stage.w[s][idx], w_base + idx);
  }
  if constexpr (IS_MXFP8) {
    const uint4* sc_base = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(sc_up) + w_row0 * GROUPS);
    if (lane < SB_U4) {
      q4mhc_cp16(&reinterpret_cast<uint4*>(sh.stage.sc[s])[lane], sc_base + lane);
    }
  } else {
    const uint4* sc_base = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __half*>(sc_up) + w_row0 * GROUPS);
    const uint4* bi_base = reinterpret_cast<const uint4*>(bi_up + w_row0 * GROUPS);
    if (lane < SB_U4) {
      q4mhc_cp16(&reinterpret_cast<uint4*>(sh.stage.sc[s])[lane], sc_base + lane);
      q4mhc_cp16(&reinterpret_cast<uint4*>(sh.stage.bi[s])[lane], bi_base + lane);
    }
  }
  q4mhc_cp_commit();

  // Overlap L2-hot down_act load (& group sum for Q8_0) while DRAM W_up cp.async is in flight!
  const int total_x_u4 = m_cnt * X_ROW_U4;
  for (int idx = tid; idx < total_x_u4; idx += 128) {
    const int lm = idx / X_ROW_U4;
    const int c8 = idx - lm * X_ROW_U4;
    reinterpret_cast<uint4*>(sX[lm])[c8] =
        reinterpret_cast<const uint4*>(down_act + static_cast<size_t>(m0 + lm) * K)[c8];
  }
  if constexpr (!IS_MXFP8) {
    __syncthreads();
    for (int idx = tid; idx < m_cnt * GROUPS; idx += 128) {
      const int lm = idx / GROUPS;
      const int grp = idx - lm * GROUPS;
      const uint4* xp = reinterpret_cast<const uint4*>(&sX[lm][grp * 32]);
      float sum = (q4mhc_sum_bf16x8(xp[0]) + q4mhc_sum_bf16x8(xp[1])) +
                  (q4mhc_sum_bf16x8(xp[2]) + q4mhc_sum_bf16x8(xp[3]));
      sXSum[lm][grp] = sum;
    }
  }

  q4mhc_cp_wait<0>();
  __syncthreads();

  float total0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float total1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const bool valid_b0 = (g < m_cnt);
  const bool valid_b1 = (M_TILES == 2) && (g + 8 < m_cnt);
  const uint2* sw_r0 = reinterpret_cast<const uint2*>(&sh.stage.w[s][g * ROW_U4]);
  const uint2* sw_r1 = reinterpret_cast<const uint2*>(&sh.stage.w[s][(g + 8) * ROW_U4]);
  const uint4* sx_b0 = valid_b0 ? reinterpret_cast<const uint4*>(sX[g]) : nullptr;
  const uint4* sx_b1 = valid_b1 ? reinterpret_cast<const uint4*>(sX[g + 8]) : nullptr;

#pragma unroll 2
  for (int grp = 0; grp < GROUPS; ++grp) {
    // Permuted-K uint2 W load + uint4 X load -> 0 branches, 2 MMAs per group!
    const uint2 w0 = sw_r0[grp * 4 + t];
    const uint2 w1 = sw_r1[grp * 4 + t];
    const unsigned int a0_0 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<0>(w0.x)
                                       : q4mhc_unpack_u8x2_bf16x2<0>(w0.x);
    const unsigned int a1_0 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<0>(w1.x)
                                       : q4mhc_unpack_u8x2_bf16x2<0>(w1.x);
    const unsigned int a2_0 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<1>(w0.x)
                                       : q4mhc_unpack_u8x2_bf16x2<1>(w0.x);
    const unsigned int a3_0 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<1>(w1.x)
                                       : q4mhc_unpack_u8x2_bf16x2<1>(w1.x);
    const unsigned int a0_1 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<0>(w0.y)
                                       : q4mhc_unpack_u8x2_bf16x2<0>(w0.y);
    const unsigned int a1_1 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<0>(w1.y)
                                       : q4mhc_unpack_u8x2_bf16x2<0>(w1.y);
    const unsigned int a2_1 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<1>(w0.y)
                                       : q4mhc_unpack_u8x2_bf16x2<1>(w0.y);
    const unsigned int a3_1 = IS_MXFP8 ? q4mhc_unpack_e4m3x2_bf16x2<1>(w1.y)
                                       : q4mhc_unpack_u8x2_bf16x2<1>(w1.y);

    const uint4 xv0 = valid_b0 ? sx_b0[grp * 4 + t] : make_uint4(0, 0, 0, 0);
    float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    q4mhc_mma_m16n8k16_bf16(d0[0], d0[1], d0[2], d0[3], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
    q4mhc_mma_m16n8k16_bf16(d0[0], d0[1], d0[2], d0[3], a0_1, a1_1, a2_1, a3_1, xv0.z, xv0.w);

    if constexpr (IS_MXFP8) {
      const float sc0 = q4mhc_decode_ue8m0(sh.stage.sc[s][g * GROUPS + grp]);
      const float sc1 = q4mhc_decode_ue8m0(sh.stage.sc[s][(g + 8) * GROUPS + grp]);
      total0[0] = fmaf(sc0, d0[0], total0[0]);
      total0[1] = fmaf(sc0, d0[1], total0[1]);
      total0[2] = fmaf(sc1, d0[2], total0[2]);
      total0[3] = fmaf(sc1, d0[3], total0[3]);

      if constexpr (M_TILES == 2) {
        const uint4 xv1 = valid_b1 ? sx_b1[grp * 4 + t] : make_uint4(0, 0, 0, 0);
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        q4mhc_mma_m16n8k16_bf16(d1[0], d1[1], d1[2], d1[3], a0_0, a1_0, a2_0, a3_0, xv1.x, xv1.y);
        q4mhc_mma_m16n8k16_bf16(d1[0], d1[1], d1[2], d1[3], a0_1, a1_1, a2_1, a3_1, xv1.z, xv1.w);
        total1[0] = fmaf(sc0, d1[0], total1[0]);
        total1[1] = fmaf(sc0, d1[1], total1[1]);
        total1[2] = fmaf(sc1, d1[2], total1[2]);
        total1[3] = fmaf(sc1, d1[3], total1[3]);
      }
    } else {
      const float sc0 = __half2float(sh.stage.sc[s][g * GROUPS + grp]);
      const float bi0 = __half2float(sh.stage.bi[s][g * GROUPS + grp]);
      const float sc1 = __half2float(sh.stage.sc[s][(g + 8) * GROUPS + grp]);
      const float bi1 = __half2float(sh.stage.bi[s][(g + 8) * GROUPS + grp]);

      const float xs00 = (2 * t < m_cnt) ? sXSum[2 * t][grp] : 0.0f;
      const float xs01 = (2 * t + 1 < m_cnt) ? sXSum[2 * t + 1][grp] : 0.0f;
      total0[0] = fmaf(sc0, d0[0], fmaf(bi0, xs00, total0[0]));
      total0[1] = fmaf(sc0, d0[1], fmaf(bi0, xs01, total0[1]));
      total0[2] = fmaf(sc1, d0[2], fmaf(bi1, xs00, total0[2]));
      total0[3] = fmaf(sc1, d0[3], fmaf(bi1, xs01, total0[3]));

      if constexpr (M_TILES == 2) {
        const uint4 xv1 = valid_b1 ? sx_b1[grp * 4 + t] : make_uint4(0, 0, 0, 0);
        float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        q4mhc_mma_m16n8k16_bf16(d1[0], d1[1], d1[2], d1[3], a0_0, a1_0, a2_0, a3_0, xv1.x, xv1.y);
        q4mhc_mma_m16n8k16_bf16(d1[0], d1[1], d1[2], d1[3], a0_1, a1_1, a2_1, a3_1, xv1.z, xv1.w);
        const float xs10 = (8 + 2 * t < m_cnt) ? sXSum[8 + 2 * t][grp] : 0.0f;
        const float xs11 = (8 + 2 * t + 1 < m_cnt) ? sXSum[8 + 2 * t + 1][grp] : 0.0f;
        total1[0] = fmaf(sc0, d1[0], fmaf(bi0, xs10, total1[0]));
        total1[1] = fmaf(sc0, d1[1], fmaf(bi0, xs11, total1[1]));
        total1[2] = fmaf(sc1, d1[2], fmaf(bi1, xs10, total1[2]));
        total1[3] = fmaf(sc1, d1[3], fmaf(bi1, xs11, total1[3]));
      }
    }
  }

  auto eval_prod = [&](int lm, int lr, float val) -> float {
    if (lm >= m_cnt) return 0.0f;
    const nv_bfloat16 sig = q4mhc_bf16_sigmoid(__float2bfloat16(val));
    const nv_bfloat16 nv = normed[static_cast<size_t>(m0 + lm) * W + w_row0 + lr];
    return __bfloat162float(__float2bfloat16(__bfloat162float(sig) * __bfloat162float(nv)));
  };
  const float p00 = eval_prod(2 * t, g, total0[0]);
  const float p01 = eval_prod(2 * t + 1, g, total0[1]);
  const float p02 = eval_prod(2 * t, g + 8, total0[2]);
  const float p03 = eval_prod(2 * t + 1, g + 8, total0[3]);
  float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
  if constexpr (M_TILES == 2) {
    p10 = eval_prod(8 + 2 * t, g, total1[0]);
    p11 = eval_prod(8 + 2 * t + 1, g, total1[1]);
    p12 = eval_prod(8 + 2 * t, g + 8, total1[2]);
    p13 = eval_prod(8 + 2 * t + 1, g + 8, total1[3]);
  }
  __syncthreads();

  sh.prod[s][2 * t][g] = p00;
  sh.prod[s][2 * t + 1][g] = p01;
  sh.prod[s][2 * t][g + 8] = p02;
  sh.prod[s][2 * t + 1][g + 8] = p03;
  if constexpr (M_TILES == 2) {
    sh.prod[s][8 + 2 * t][g] = p10;
    sh.prod[s][8 + 2 * t + 1][g] = p11;
    sh.prod[s][8 + 2 * t][g + 8] = p12;
    sh.prod[s][8 + 2 * t + 1][g + 8] = p13;
  }
  __syncthreads();

  for (int idx = tid; idx < m_cnt * 16; idx += 128) {
    const int lm = idx >> 4;
    const int lr = idx & 15;
    const float mean_v = 0.25f * (
        (sh.prod[0][lm][lr] + sh.prod[1][lm][lr]) +
        (sh.prod[2][lm][lr] + sh.prod[3][lm][lr]));
    mixed[static_cast<size_t>(m0 + lm) * H + h0 + lr] = __float2bfloat16(mean_v);
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 3B: qwen4_hc_up_mix_u4_m1_cuda (Ultra-high-occupancy M=1 streaming)
// Fuses Q8_0 (IS_MXFP8=false) or MXFP8 (IS_MXFP8=true) up-projection + sigmoid(up)*normed + mean.
// Grid: dim3(H / 8, 1, 1) (8 consecutive h per CTA), Block: dim3(32, 4, 1).
// ----------------------------------------------------------------------------
template <int H, int RANK, bool IS_MXFP8 = false>
__global__ __launch_bounds__(128, 6) void qwen4_hc_up_mix_u4_m1_cuda(
    const nv_bfloat16* __restrict__ down_act,
    const unsigned int* __restrict__ w_up,
    const void* __restrict__ sc_up,
    const __half* __restrict__ bi_up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed) {
  constexpr int K = RANK;
  constexpr int GROUPS = K >> 5;
  constexpr int ROW_U4 = K >> 4;
  constexpr int ITERS = ROW_U4 / 4; // 5 (RANK=320) or 4 (RANK=256)
  constexpr int X_U4 = K >> 3;      // 40 or 32

  const int h0 = static_cast<int>(blockIdx.x) * 8;
  const int lane = static_cast<int>(threadIdx.x);
  const int s = static_cast<int>(threadIdx.y);
  const int tid = s * 32 + lane;

  __shared__ float s_x[K];
  __shared__ float s_prod[4][8];

  if (tid < X_U4) {
    const uint4 xv = reinterpret_cast<const uint4*>(down_act)[tid];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      s_x[tid * 8 + j * 2] = f.x;
      s_x[tid * 8 + j * 2 + 1] = f.y;
    }
  }
  __syncthreads();

  const int h_sub = lane >> 2;  // 0..7
  const int kp = lane & 3;      // 0..3
  const size_t row = static_cast<size_t>(s) * H + h0 + h_sub;
  const uint4* w_row = reinterpret_cast<const uint4*>(w_up) + row * ROW_U4;

  float acc = 0.0f;
  if constexpr (IS_MXFP8) {
    const unsigned char* sc_row =
        reinterpret_cast<const unsigned char*>(sc_up) + row * GROUPS;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int u = it * 4 + kp;
      const uint4 wv = q4mhc_ld_cs_u4(w_row + u);
      const float* sx = s_x + u * 16;
      const float d = q4mhc_mxfp8_dot4_f32(wv.x, sx) +
                      q4mhc_mxfp8_dot4_f32(wv.y, sx + 4) +
                      q4mhc_mxfp8_dot4_f32(wv.z, sx + 8) +
                      q4mhc_mxfp8_dot4_f32(wv.w, sx + 12);
      const int grp = u >> 1;
      const float sc = q4mhc_decode_ue8m0(sc_row[grp]);
      acc = fmaf(sc, d, acc);
    }
  } else {
    const __half* sc_row = reinterpret_cast<const __half*>(sc_up) + row * GROUPS;
    const __half* bi_row = bi_up + row * GROUPS;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
      const int u = it * 4 + kp;
      const uint4 wv = q4mhc_ld_cs_u4(w_row + u);
      const float* sx = s_x + u * 16;
      float d = 0.0f;
      float xs = 0.0f;
      unsigned int uu;
      uu = wv.x;
      d = fmaf(sx[0], static_cast<float>(uu & 0xFFu),
          fmaf(sx[1], static_cast<float>((uu >> 8) & 0xFFu),
          fmaf(sx[2], static_cast<float>((uu >> 16) & 0xFFu),
          fmaf(sx[3], static_cast<float>(uu >> 24), d))));
      xs += (sx[0] + sx[1]) + (sx[2] + sx[3]);
      uu = wv.y;
      d = fmaf(sx[4], static_cast<float>(uu & 0xFFu),
          fmaf(sx[5], static_cast<float>((uu >> 8) & 0xFFu),
          fmaf(sx[6], static_cast<float>((uu >> 16) & 0xFFu),
          fmaf(sx[7], static_cast<float>(uu >> 24), d))));
      xs += (sx[4] + sx[5]) + (sx[6] + sx[7]);
      uu = wv.z;
      d = fmaf(sx[8], static_cast<float>(uu & 0xFFu),
          fmaf(sx[9], static_cast<float>((uu >> 8) & 0xFFu),
          fmaf(sx[10], static_cast<float>((uu >> 16) & 0xFFu),
          fmaf(sx[11], static_cast<float>(uu >> 24), d))));
      xs += (sx[8] + sx[9]) + (sx[10] + sx[11]);
      uu = wv.w;
      d = fmaf(sx[12], static_cast<float>(uu & 0xFFu),
          fmaf(sx[13], static_cast<float>((uu >> 8) & 0xFFu),
          fmaf(sx[14], static_cast<float>((uu >> 16) & 0xFFu),
          fmaf(sx[15], static_cast<float>(uu >> 24), d))));
      xs += (sx[12] + sx[13]) + (sx[14] + sx[15]);
      const int grp = u >> 1;
      const float sc = __half2float(sc_row[grp]);
      const float bi = __half2float(bi_row[grp]);
      acc = fmaf(sc, d, fmaf(bi, xs, acc));
    }
  }

  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);

  if (kp == 0) {
    const nv_bfloat16 sig = q4mhc_bf16_sigmoid(__float2bfloat16(acc));
    const nv_bfloat16 nv = normed[row];
    s_prod[s][h_sub] =
        __bfloat162float(__float2bfloat16(__bfloat162float(sig) * __bfloat162float(nv)));
  }
  __syncthreads();

  if (s == 0 && lane < 8) {
    const float mean_v = 0.25f * (
        (s_prod[0][lane] + s_prod[1][lane]) +
        (s_prod[2][lane] + s_prod[3][lane]));
    mixed[h0 + lane] = __float2bfloat16(mean_v);
  }
}

// ----------------------------------------------------------------------------
// Kernel 4: qwen4_router_topk_cuda (1-warp register softmax + top-k + normalize)
// Replaces 6 separate MLX ops per MoE layer across all 48 layers (M >= 1, E <= 512).
// Zero __syncthreads(), zero SMEM, exact PREFER_LOWER_ID tie-breaking!
// Grid: dim3(M, 1, 1), Block: dim3(32, 1, 1).
// ----------------------------------------------------------------------------
template <bool IS_FP32, bool SMALL_E>
__global__ __launch_bounds__(32, 16) void qwen4_router_topk_cuda(
    const void* __restrict__ logits,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_scores,
    int M,
    int E,
    int top_k) {
  constexpr int MAX_ITEMS = SMALL_E ? 8 : 16;
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int lane = static_cast<int>(threadIdx.x);
  const size_t row_off = static_cast<size_t>(m) * E;

  float v[MAX_ITEMS];
  float rmax = -1e30f;
#pragma unroll
  for (int i = 0; i < MAX_ITEMS; ++i) {
    const int idx = i * 32 + lane;
    float val = -1e30f;
    if (idx < E) {
      if constexpr (IS_FP32) {
        val = reinterpret_cast<const float*>(logits)[row_off + idx];
      } else {
        val = __bfloat162float(
            reinterpret_cast<const nv_bfloat16*>(logits)[row_off + idx]);
      }
    }
    v[i] = val;
    rmax = fmaxf(rmax, val);
  }

#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));
  }

  float rsum = 0.0f;
#pragma unroll
  for (int i = 0; i < MAX_ITEMS; ++i) {
    const int idx = i * 32 + lane;
    const float e = (idx < E) ? expf(v[i] - rmax) : 0.0f;
    v[i] = e;
    rsum += e;
  }
  rsum = q4mhc_warp_sum(rsum);
  const bool valid_sum = (rsum > 0.0f) && isfinite(rsum);
  const float inv_sum = valid_sum ? (1.0f / rsum) : 0.0f;

#pragma unroll
  for (int i = 0; i < MAX_ITEMS; ++i) {
    const int idx = i * 32 + lane;
    if (idx < E) {
      const float p = valid_sum ? (v[i] * inv_sum) : 0.0f;
      v[i] = (p == p) ? p : 0.0f;
    } else {
      v[i] = -1.0f;
    }
  }

  unsigned int my_top_id = 0u;
  float my_top_val = 0.0f;
  float top_sum = 0.0f;

  for (int k = 0; k < top_k; ++k) {
    float bv = -2.0f;
    int bi = E;
#pragma unroll
    for (int i = 0; i < MAX_ITEMS; ++i) {
      const float val = v[i];
      const int idx = i * 32 + lane;
      if (val > bv) {
        bv = val;
        bi = idx;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
      }
    }
    if (bi >= E) {
      bi = k;
      bv = 0.0f;
    }
    if (lane == k) {
      my_top_id = static_cast<unsigned int>(bi);
      my_top_val = bv;
    }
    top_sum += bv;
    if ((bi & 31) == lane) {
      const int slot = bi >> 5;
#pragma unroll
      for (int i = 0; i < MAX_ITEMS; ++i) {
        if (i == slot) v[i] = -1.0f;
      }
    }
  }

  if (lane < top_k) {
    const size_t base = static_cast<size_t>(m) * top_k + lane;
    out_ids[base] = my_top_id;
    out_scores[base] = (top_sum > 0.0f) ? (my_top_val / top_sum) : 0.0f;
  }
}

)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 6: qwen4_prefill_hc_mix_cuda (Prefill M >= 1, H in {2048, 2560})
// Fuses sigmoid(up) * normed + 4-stream mean(-2) without materializing [M, W]!
// Grid: dim3(1, M), Block: dim3(H / 8) -> (H/8) threads * 8 bf16 = H cols/token.
// ----------------------------------------------------------------------------
template <int H>
__global__ __launch_bounds__(H / 8) void qwen4_prefill_hc_mix_cuda(
    const nv_bfloat16* __restrict__ up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed,
    int M) {
  constexpr int W = 4 * H;
  constexpr int H_U4 = H / 8;
  const int m = static_cast<int>(blockIdx.y);
  const int c8 = static_cast<int>(threadIdx.x);
  if (m >= M || c8 >= H_U4) return;

  const uint4* up_u4 = reinterpret_cast<const uint4*>(up + static_cast<size_t>(m) * W);
  const uint4* nm_u4 = reinterpret_cast<const uint4*>(normed + static_cast<size_t>(m) * W);
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
  for (int s = 0; s < 4; ++s) {
    const uint4 uv = up_u4[s * H_U4 + c8];
    const uint4 nv = nm_u4[s * H_U4 + c8];
    const __nv_bfloat162* up2 = reinterpret_cast<const __nv_bfloat162*>(&uv);
    const __nv_bfloat162* nm2 = reinterpret_cast<const __nv_bfloat162*>(&nv);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 uf = __bfloat1622float2(up2[k]);
      const float2 nf = __bfloat1622float2(nm2[k]);
      const float sx = 1.0f / (1.0f + expf(-uf.x));
      const float sy = 1.0f / (1.0f + expf(-uf.y));
      acc[2 * k]     += __bfloat162float(__float2bfloat16(sx * nf.x));
      acc[2 * k + 1] += __bfloat162float(__float2bfloat16(sy * nf.y));
    }
  }

  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    op[k] = __floats2bfloat162_rn(acc[2 * k] * 0.25f, acc[2 * k + 1] * 0.25f);
  }
  reinterpret_cast<uint4*>(mixed + static_cast<size_t>(m) * H)[c8] = out_v;
}

// ----------------------------------------------------------------------------
// Kernel 7: qwen4_stream_mean_cuda (HiddenTaps stream_mean, W = 4*H -> H)
// Exact stream-order (0, 1, 2, 3) FP32 sum / 4 -> BF16 in 1 vectorized launch!
// Grid: dim3(1, M), Block: dim3(H / 8).
// ----------------------------------------------------------------------------
template <int H>
__global__ __launch_bounds__(H / 8) void qwen4_stream_mean_cuda(
    const nv_bfloat16* __restrict__ x,
    nv_bfloat16* __restrict__ out,
    int M) {
  constexpr int W = 4 * H;
  constexpr int H_U4 = H / 8;
  const int m = static_cast<int>(blockIdx.y);
  const int c8 = static_cast<int>(threadIdx.x);
  if (m >= M || c8 >= H_U4) return;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * W);
  const uint4 v0 = x_u4[0 * H_U4 + c8];
  const uint4 v1 = x_u4[1 * H_U4 + c8];
  const uint4 v2 = x_u4[2 * H_U4 + c8];
  const uint4 v3 = x_u4[3 * H_U4 + c8];
  const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
  const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
  const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&v2);
  const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&v3);

  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f0 = __bfloat1622float2(p0[k]);
    const float2 f1 = __bfloat1622float2(p1[k]);
    const float2 f2 = __bfloat1622float2(p2[k]);
    const float2 f3 = __bfloat1622float2(p3[k]);
    const float sx = (((f0.x + f1.x) + f2.x) + f3.x) * 0.25f;
    const float sy = (((f0.y + f1.y) + f2.y) + f3.y) * 0.25f;
    op[k] = __floats2bfloat162_rn(sx, sy);
  }
  reinterpret_cast<uint4*>(out + static_cast<size_t>(m) * H)[c8] = out_v;
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 8: qwen4_dequant_q8_bf16_cuda (1-pass Affine/Symmetric Q8_0 g32 -> BF16)
// Eliminates the intermediate FP16 allocation + astype(BF16) copy on cold prefill!
// SB_DTYPE: 0 = float16, 1 = bfloat16, 2 = float32.
// SYM: false = affine (q_u8 * sc + bi), true = symmetric Q8_0 (int8(q_u8 ^ 0x80) * sc).
// Grid: dim3(N, (K/8 + 255) / 256, 1), Block: dim3(256).
// (row in blockIdx.x supports N > 65535 such as lm_head N = 201024.)
// ----------------------------------------------------------------------------
template <int SB_DTYPE, bool SYM>
__global__ __launch_bounds__(256) void qwen4_dequant_q8_bf16_cuda(
    const unsigned int* __restrict__ w,
    const void* __restrict__ scales,
    const void* __restrict__ biases,
    nv_bfloat16* __restrict__ out,
    int N,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  const int c8 = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
  const int k8 = K >> 3;
  if (row >= N || c8 >= k8) return;

  const int groups = K >> 5;
  const int grp = c8 >> 2;
  const size_t sb_idx = static_cast<size_t>(row) * groups + grp;
  float sc = 0.0f;
  [[maybe_unused]] float bi = 0.0f;
  if constexpr (SB_DTYPE == 0) {
    sc = __half2float(static_cast<const __half*>(scales)[sb_idx]);
    if constexpr (!SYM) {
      bi = __half2float(static_cast<const __half*>(biases)[sb_idx]);
    }
  } else if constexpr (SB_DTYPE == 1) {
    sc = __bfloat162float(static_cast<const nv_bfloat16*>(scales)[sb_idx]);
    if constexpr (!SYM) {
      bi = __bfloat162float(static_cast<const nv_bfloat16*>(biases)[sb_idx]);
    }
  } else {
    sc = static_cast<const float*>(scales)[sb_idx];
    if constexpr (!SYM) {
      bi = static_cast<const float*>(biases)[sb_idx];
    }
  }

  const uint2 w2 = reinterpret_cast<const uint2*>(
      w + static_cast<size_t>(row) * (K >> 2))[c8];
  uint4 out_v;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
  if constexpr (SYM) {
    const unsigned int u0 = w2.x ^ 0x80808080u;
    const unsigned int u1 = w2.y ^ 0x80808080u;
    op[0] = __floats2bfloat162_rn(
        sc * static_cast<float>(static_cast<signed char>(u0 & 0xFFu)),
        sc * static_cast<float>(static_cast<signed char>((u0 >> 8) & 0xFFu)));
    op[1] = __floats2bfloat162_rn(
        sc * static_cast<float>(static_cast<signed char>((u0 >> 16) & 0xFFu)),
        sc * static_cast<float>(static_cast<signed char>(u0 >> 24)));
    op[2] = __floats2bfloat162_rn(
        sc * static_cast<float>(static_cast<signed char>(u1 & 0xFFu)),
        sc * static_cast<float>(static_cast<signed char>((u1 >> 8) & 0xFFu)));
    op[3] = __floats2bfloat162_rn(
        sc * static_cast<float>(static_cast<signed char>((u1 >> 16) & 0xFFu)),
        sc * static_cast<float>(static_cast<signed char>(u1 >> 24)));
  } else {
    const unsigned int u0 = w2.x;
    const unsigned int u1 = w2.y;
    op[0] = __floats2bfloat162_rn(
        fmaf(sc, static_cast<float>(u0 & 0xFFu), bi),
        fmaf(sc, static_cast<float>((u0 >> 8) & 0xFFu), bi));
    op[1] = __floats2bfloat162_rn(
        fmaf(sc, static_cast<float>((u0 >> 16) & 0xFFu), bi),
        fmaf(sc, static_cast<float>(u0 >> 24), bi));
    op[2] = __floats2bfloat162_rn(
        fmaf(sc, static_cast<float>(u1 & 0xFFu), bi),
        fmaf(sc, static_cast<float>((u1 >> 8) & 0xFFu), bi));
    op[3] = __floats2bfloat162_rn(
        fmaf(sc, static_cast<float>((u1 >> 16) & 0xFFu), bi),
        fmaf(sc, static_cast<float>(u1 >> 24), bi));
  }
  reinterpret_cast<uint4*>(out + static_cast<size_t>(row) * K)[c8] = out_v;
}
)cuda"
R"cuda(
// ============================================================================
// BF16 mHC Kernels (for NVFP4 / BF16 checkpoints where w_down, w_up, w_inj are BF16)
// ============================================================================

// ----------------------------------------------------------------------------
// Kernel 9A: qwen4_hc_down_act_bf16_u4_cuda (M in 1..=8 via M_CAP in {1, 8})
// 0 weight SMEM, 1 __syncthreads(), 2-deep software-pipelined ld.cs.u4,
// w_inj scheduled at bid = 0..3 so tail wave is purely uniform w_down!
// INJ_MODE: 0=none, 2=BF16 w_inj, 3=FP16 w_inj, 4=FP32 w_inj
// Grid: dim3(INJ_MODE ? (RANK + 4) : RANK, 1, 1), Block: dim3(32, 4, 1).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int M_CAP, int INJ_MODE>
__global__ __launch_bounds__(128, 8) void qwen4_hc_down_act_bf16_u4_cuda(
    const nv_bfloat16* __restrict__ normed,
    const nv_bfloat16* __restrict__ w_down,
    const void* __restrict__ w_inj,
    nv_bfloat16* __restrict__ down_act,
    nv_bfloat16* __restrict__ inject_gate,
    int M) {
  constexpr int X_U4 = W_DIM >> 3;     // 1024 (W=8192) or 1280 (W=10240)
  constexpr int ITERS = X_U4 / 128;    // 8 or 10

  const int bid = static_cast<int>(blockIdx.x);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const bool is_inj = (INJ_MODE != 0) && (bid < 4);
  const int row = (INJ_MODE != 0) ? (is_inj ? bid : (bid - 4)) : bid;

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }
  const uint4* x_u4 = reinterpret_cast<const uint4*>(normed);

  if (!is_inj || INJ_MODE == 2) {
    const uint4* w_row = is_inj
        ? (reinterpret_cast<const uint4*>(w_inj) + static_cast<size_t>(row) * X_U4)
        : (reinterpret_cast<const uint4*>(w_down) + static_cast<size_t>(row) * X_U4);
    if constexpr (M_CAP == 1) {
      uint4 w0_v = q4mhc_ld_cs_u4(w_row + tid);
      uint4 w1_v = q4mhc_ld_cs_u4(w_row + 128 + tid);
#pragma unroll
      for (int it = 0; it < ITERS; ++it) {
        const int idx = it * 128 + tid;
        uint4 w2_v;
        if (it + 2 < ITERS) {
          w2_v = q4mhc_ld_cs_u4(w_row + idx + 256);
        }
        const uint4 xv = __ldg(x_u4 + idx);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w0_v);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 wf = __bfloat1622float2(wp[j]);
          const float2 xf = __bfloat1622float2(xp[j]);
          acc[0] = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc[0]));
        }
        w0_v = w1_v;
        if (it + 2 < ITERS) {
          w1_v = w2_v;
        }
      }
    } else {
      uint4 w_cur = q4mhc_ld_cs_u4(w_row + tid);
#pragma unroll 1
      for (int it = 0; it < ITERS; ++it) {
        const int idx = it * 128 + tid;
        uint4 w_nxt;
        if (it + 1 < ITERS) {
          w_nxt = q4mhc_ld_cs_u4(w_row + idx + 128);
        }
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w_cur);
        const float2 wf0 = __bfloat1622float2(wp[0]);
        const float2 wf1 = __bfloat1622float2(wp[1]);
        const float2 wf2 = __bfloat1622float2(wp[2]);
        const float2 wf3 = __bfloat1622float2(wp[3]);
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
          if (m < M) {
            const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * X_U4 + idx);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 xf0 = __bfloat1622float2(xp[0]);
            const float2 xf1 = __bfloat1622float2(xp[1]);
            const float2 xf2 = __bfloat1622float2(xp[2]);
            const float2 xf3 = __bfloat1622float2(xp[3]);
            acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                     fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                     fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                     fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]))))))));
          }
        }
        if (it + 1 < ITERS) {
          w_cur = w_nxt;
        }
      }
    }
  } else {
#pragma unroll 1
    for (int idx = tid; idx < X_U4; idx += 128) {
      float wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7;
      if constexpr (INJ_MODE == 3) {
        const uint4 wv = q4mhc_ld_cs_u4(
            reinterpret_cast<const uint4*>(w_inj) + static_cast<size_t>(row) * X_U4 + idx);
        const __half2* wp = reinterpret_cast<const __half2*>(&wv);
        const float2 f0 = __half22float2(wp[0]);
        const float2 f1 = __half22float2(wp[1]);
        const float2 f2 = __half22float2(wp[2]);
        const float2 f3 = __half22float2(wp[3]);
        wf0 = f0.x; wf1 = f0.y; wf2 = f1.x; wf3 = f1.y;
        wf4 = f2.x; wf5 = f2.y; wf6 = f3.x; wf7 = f3.y;
      } else {
        const float4* wp = reinterpret_cast<const float4*>(w_inj) +
            (static_cast<size_t>(row) * X_U4 + idx) * 2;
        const float4 a = wp[0];
        const float4 b = wp[1];
        wf0 = a.x; wf1 = a.y; wf2 = a.z; wf3 = a.w;
        wf4 = b.x; wf5 = b.y; wf6 = b.z; wf7 = b.w;
      }
#pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        if (M_CAP == 1 || m < M) {
          const uint4 xv = __ldg(x_u4 + static_cast<size_t>(m) * X_U4 + idx);
          const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
          const float2 x0 = __bfloat1622float2(xp[0]);
          const float2 x1 = __bfloat1622float2(xp[1]);
          const float2 x2 = __bfloat1622float2(xp[2]);
          const float2 x3 = __bfloat1622float2(xp[3]);
          acc[m] = fmaf(x0.x, wf0, fmaf(x0.y, wf1, fmaf(x1.x, wf2, fmaf(x1.y, wf3, acc[m]))));
          acc[m] = fmaf(x2.x, wf4, fmaf(x2.y, wf5, fmaf(x3.x, wf6, fmaf(x3.y, wf7, acc[m]))));
        }
      }
    }
  }

  __shared__ float smem[4][M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (M_CAP == 1 || m < M) {
      const float v = q4mhc_warp_sum(acc[m]);
      if (lane == 0) {
        smem[warp][m] = v;
      }
    }
  }
  __syncthreads();

  if (warp == 0 && (M_CAP == 1 ? (lane == 0) : (lane < M))) {
    const float sum = (smem[0][lane] + smem[1][lane]) + (smem[2][lane] + smem[3][lane]);
    const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
    if (is_inj) {
      inject_gate[static_cast<size_t>(lane) * 4 + row] =
          __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
    } else {
      down_act[static_cast<size_t>(lane) * RANK + row] = q4mhc_bf16_silu(scaled);
    }
  }
}

)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 9B: qwen4_hc_down_act_bf16_mma_cuda (M >= 2, both verify & prefill!)
// 2-stage cp.async.cg + bank-conflict-free XOR swizzle + BF16 TC m16n8k16!
// Grid: dim3(INJ_MODE ? (RANK/8 + 1) : (RANK/8), (M + 15) / 16, 1), Block: dim3(32, 8, 1).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int INJ_MODE>
__global__ __launch_bounds__(256, 4) void qwen4_hc_down_act_bf16_mma_cuda(
    const nv_bfloat16* __restrict__ normed,
    const nv_bfloat16* __restrict__ w_down,
    const void* __restrict__ w_inj,
    nv_bfloat16* __restrict__ down_act,
    nv_bfloat16* __restrict__ inject_gate,
    int M) {
  constexpr int X_U4 = W_DIM >> 3;        // 1024 (W=8192) or 1280 (W=10240)
  constexpr int NUM_TILES = W_DIM / 512;  // 16 or 20 (64 uint4 = 512 BF16 / tile)

  const int bid = static_cast<int>(blockIdx.x);
  const int m_base = static_cast<int>(blockIdx.y) * 16;
  const int m_cnt = (M - m_base < 16) ? (M - m_base) : 16;
  if (m_cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const bool is_inj = (INJ_MODE != 0) && (bid == (RANK / 8));
  const int row0 = is_inj ? 0 : (bid * 8);
  const int n_valid = is_inj ? 4 : 8;

  if (is_inj && INJ_MODE > 2) {
    __shared__ float red_inj[2][4][16];
    const int r = warp >> 1;
    const int sub = warp & 1;
    float acc_m[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc_m[m] = 0.0f;
    for (int idx = sub * 32 + lane; idx < X_U4; idx += 64) {
      float wf[8];
      if constexpr (INJ_MODE == 3) {
        const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(r) * X_U4 + idx];
        const __half2* wp = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __half22float2(wp[j]);
          wf[2 * j] = f.x; wf[2 * j + 1] = f.y;
        }
      } else {
        const float4* wp = reinterpret_cast<const float4*>(w_inj) +
            (static_cast<size_t>(r) * X_U4 + idx) * 2;
        const float4 a = wp[0]; const float4 b = wp[1];
        wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
        wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
      }
      for (int m = 0; m < m_cnt; ++m) {
        const uint4 xv = reinterpret_cast<const uint4*>(normed)[static_cast<size_t>(m_base + m) * X_U4 + idx];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(xp[j]);
          d = fmaf(f.x, wf[2 * j], fmaf(f.y, wf[2 * j + 1], d));
        }
        acc_m[m] += d;
      }
    }
    for (int m = 0; m < m_cnt; ++m) {
      const float v = q4mhc_warp_sum(acc_m[m]);
      if (lane == 0) red_inj[sub][r][m] = v;
    }
    __syncthreads();
    if (tid < m_cnt * 4) {
      const int m = tid >> 2;
      const int rr = tid & 3;
      const float sum = red_inj[0][rr][m] + red_inj[1][rr][m];
      const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
      inject_gate[static_cast<size_t>(m_base + m) * 4 + rr] =
          __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
    }
    return;
  }

  // 2-stage cp.async.cg buffer: 2 * 8 * 64 * 16B = 16,384 B SMEM!
  union SharedBf16Down {
    uint4 w[2][8][64];
    float red[8][16][9];
  };
  __shared__ __align__(16) SharedBf16Down sh;

  const uint4* w_src = is_inj
      ? reinterpret_cast<const uint4*>(w_inj)
      : reinterpret_cast<const uint4*>(w_down);

  const int ld_row0 = tid >> 6;  // 0..3
  const int ld_col = tid & 63;   // 0..63
  const int rl0 = (ld_row0 < n_valid) ? (row0 + ld_row0) : (row0 + n_valid - 1);
  const int rl1 = (ld_row0 + 4 < n_valid) ? (row0 + ld_row0 + 4) : (row0 + n_valid - 1);
  const uint4* w_ptr0 = w_src + static_cast<size_t>(rl0) * X_U4 + ld_col;
  const uint4* w_ptr1 = w_src + static_cast<size_t>(rl1) * X_U4 + ld_col;
  const int swz0 = ld_col ^ (ld_row0 & 7);
  const int swz1 = ld_col ^ ((ld_row0 + 4) & 7);

  auto issue_tile = [&](int stage, int tile) {
    const size_t off_u4 = static_cast<size_t>(tile) * 64;
    q4mhc_cp16(&sh.w[stage][ld_row0][swz0], w_ptr0 + off_u4);
    q4mhc_cp16(&sh.w[stage][ld_row0 + 4][swz1], w_ptr1 + off_u4);
    q4mhc_cp_commit();
  };

  issue_tile(0, 0);

  const bool valid_m0 = (g < m_cnt);
  const bool valid_m1 = (g + 8 < m_cnt);
  const uint4* x0_u4 = reinterpret_cast<const uint4*>(normed) +
      static_cast<size_t>(m_base + (valid_m0 ? g : 0)) * X_U4 + t;
  const uint4* x1_u4 = reinterpret_cast<const uint4*>(normed) +
      static_cast<size_t>(m_base + (valid_m1 ? (g + 8) : 0)) * X_U4 + t;

  float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  for (int tile = 0; tile < NUM_TILES; ++tile) {
    const int cur = tile & 1;
    const int nxt = cur ^ 1;
    if (tile + 1 < NUM_TILES) {
      issue_tile(nxt, tile + 1);
      q4mhc_cp_wait<1>();
    } else {
      q4mhc_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int dg = 0; dg < 2; ++dg) {
      const int local_grp = warp * 2 + dg;
      const int global_grp = tile * 16 + local_grp;
      const size_t x_grp_u4 = static_cast<size_t>(global_grp) * 4;
      const uint4 xv0 = valid_m0 ? x0_u4[x_grp_u4] : make_uint4(0, 0, 0, 0);
      const uint4 xv1 = valid_m1 ? x1_u4[x_grp_u4] : make_uint4(0, 0, 0, 0);
      const uint4 wv = sh.w[cur][g][(local_grp * 4 + t) ^ (g & 7)];
      q4mhc_mma_m16n8k16_bf16(total[0], total[1], total[2], total[3],
                              xv0.x, xv1.x, xv0.y, xv1.y, wv.x, wv.y);
      q4mhc_mma_m16n8k16_bf16(total[0], total[1], total[2], total[3],
                              xv0.z, xv1.z, xv0.w, xv1.w, wv.z, wv.w);
    }
    __syncthreads();
  }

  sh.red[warp][g][2 * t] = total[0];
  sh.red[warp][g][2 * t + 1] = total[1];
  sh.red[warp][g + 8][2 * t] = total[2];
  sh.red[warp][g + 8][2 * t + 1] = total[3];
  __syncthreads();

  if (tid < m_cnt * n_valid) {
    const int m = tid / n_valid;
    const int n_local = tid - m * n_valid;
    float sum = 0.0f;
#pragma unroll
    for (int ww = 0; ww < 8; ++ww) {
      sum += sh.red[ww][m][n_local];
    }
    const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) * 0.25f);
    if (is_inj) {
      inject_gate[static_cast<size_t>(m_base + m) * 4 + n_local] =
          __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
    } else {
      down_act[static_cast<size_t>(m_base + m) * RANK + row0 + n_local] = q4mhc_bf16_silu(scaled);
    }
  }
}

)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 10A: qwen4_hc_up_mix_bf16_u4_cuda (M in 1..=8 via M_CAP in {1, 8})
// 4 h/CTA (grid = H/4 = 512 CTAs), 8 lanes/row = 128B full-line ld.cs.u4 bursts,
// 2-deep pipelined wv, s_x[M_CAP][ROW_U4] (<= 4KB for R=256), vectorized uint2 store!
// Grid: dim3(H / 4, 1, 1), Block: dim3(32, 4, 1) (1 warp/stream).
// ----------------------------------------------------------------------------
template <int H, int RANK, int M_CAP>
__global__ __launch_bounds__(128, 8) void qwen4_hc_up_mix_bf16_u4_cuda(
    const nv_bfloat16* __restrict__ down_act,
    const nv_bfloat16* __restrict__ w_up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed,
    int M) {
  constexpr int W = 4 * H;
  constexpr int ROW_U4 = RANK >> 3;   // 32 (RANK=256) or 40 (RANK=320)
  constexpr int ITERS = ROW_U4 / 8;   // 4 or 5 (8 lanes/row = 128B burst!)

  const int h0 = static_cast<int>(blockIdx.x) * 4;
  const int lane = static_cast<int>(threadIdx.x);
  const int s = static_cast<int>(threadIdx.y);
  const int tid = s * 32 + lane;

  __shared__ alignas(16) uint4 s_x[M_CAP][ROW_U4];
  __shared__ float s_prod[4][M_CAP][4];

  const uint4* down_u4 = reinterpret_cast<const uint4*>(down_act);
  if constexpr (M_CAP == 1) {
    if (tid < ROW_U4) {
      s_x[0][tid] = down_u4[tid];
    }
  } else {
    const int total_x_u4 = M * ROW_U4;
    for (int idx = tid; idx < total_x_u4; idx += 128) {
      const int lm = idx / ROW_U4;
      const int c = idx - lm * ROW_U4;
      s_x[lm][c] = down_u4[idx];
    }
  }
  __syncthreads();

  const int h_sub = lane >> 3; // 0..3 (4 rows/warp)
  const int kp = lane & 7;     // 0..7 (8 lanes/row = 128B full cache line!)
  const size_t row = static_cast<size_t>(s) * H + h0 + h_sub;
  const uint4* w_row = reinterpret_cast<const uint4*>(w_up) + row * ROW_U4;

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  uint4 w0_v = q4mhc_ld_cs_u4(w_row + kp);
  uint4 w1_v = q4mhc_ld_cs_u4(w_row + 8 + kp);
#pragma unroll
  for (int it = 0; it < ITERS; ++it) {
    const int u = it * 8 + kp;
    uint4 w2_v;
    if (it + 2 < ITERS) {
      w2_v = q4mhc_ld_cs_u4(w_row + u + 16);
    }
    const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&w0_v);
    const float2 wf0 = __bfloat1622float2(wp[0]);
    const float2 wf1 = __bfloat1622float2(wp[1]);
    const float2 wf2 = __bfloat1622float2(wp[2]);
    const float2 wf3 = __bfloat1622float2(wp[3]);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (M_CAP == 1 || m < M) {
        const uint4 xv = s_x[m][u];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 xf0 = __bfloat1622float2(xp[0]);
        const float2 xf1 = __bfloat1622float2(xp[1]);
        const float2 xf2 = __bfloat1622float2(xp[2]);
        const float2 xf3 = __bfloat1622float2(xp[3]);
        acc[m] = fmaf(xf0.x, wf0.x, fmaf(xf0.y, wf0.y,
                 fmaf(xf1.x, wf1.x, fmaf(xf1.y, wf1.y,
                 fmaf(xf2.x, wf2.x, fmaf(xf2.y, wf2.y,
                 fmaf(xf3.x, wf3.x, fmaf(xf3.y, wf3.y, acc[m]))))))));
      }
    }
    w0_v = w1_v;
    if (it + 2 < ITERS) {
      w1_v = w2_v;
    }
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (M_CAP == 1 || m < M) {
      float v = acc[m];
      v += __shfl_xor_sync(0xffffffffu, v, 4);
      v += __shfl_xor_sync(0xffffffffu, v, 2);
      v += __shfl_xor_sync(0xffffffffu, v, 1);
      if (kp == 0) {
        const nv_bfloat16 sig = q4mhc_bf16_sigmoid(__float2bfloat16(v));
        const nv_bfloat16 nv = normed[static_cast<size_t>(m) * W + row];
        s_prod[s][m][h_sub] =
            __bfloat162float(__float2bfloat16(__bfloat162float(sig) * __bfloat162float(nv)));
      }
    }
  }
  __syncthreads();

  if (s == 0 && (M_CAP == 1 ? (lane == 0) : (lane < M))) {
    const int lm = (M_CAP == 1) ? 0 : lane;
    const float m0 = 0.25f * ((s_prod[0][lm][0] + s_prod[1][lm][0]) +
                              (s_prod[2][lm][0] + s_prod[3][lm][0]));
    const float m1 = 0.25f * ((s_prod[0][lm][1] + s_prod[1][lm][1]) +
                              (s_prod[2][lm][1] + s_prod[3][lm][1]));
    const float m2 = 0.25f * ((s_prod[0][lm][2] + s_prod[1][lm][2]) +
                              (s_prod[2][lm][2] + s_prod[3][lm][2]));
    const float m3 = 0.25f * ((s_prod[0][lm][3] + s_prod[1][lm][3]) +
                              (s_prod[2][lm][3] + s_prod[3][lm][3]));
    uint2 out_v;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
    op[0] = __halves2bfloat162(__float2bfloat16(m0), __float2bfloat16(m1));
    op[1] = __halves2bfloat162(__float2bfloat16(m2), __float2bfloat16(m3));
    reinterpret_cast<uint2*>(mixed + static_cast<size_t>(lm) * H + h0)[0] = out_v;
  }
}

)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 10B: qwen4_hc_up_mix_bf16_mma_cuda (M >= 2, both verify & prefill!)
// Fuses BF16 up-projection + sigmoid(up)*normed + 4-stream mean.
// NEVER materializes [M, W] to DRAM!
// 2-stage cp.async.cg (64 BF16/chunk = 8 uint4/row) + XOR swizzle -> ~27 KB SMEM!
// Grid: dim3(H / 16, (M + M_BLK - 1) / M_BLK, 1), Block: dim3(32, 4, 1).
// ----------------------------------------------------------------------------
template <int H, int RANK, int M_TILES>
__global__ __launch_bounds__(128, 3) void qwen4_hc_up_mix_bf16_mma_cuda(
    const nv_bfloat16* __restrict__ down_act,
    const nv_bfloat16* __restrict__ w_up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed,
    int M) {
  constexpr int W = 4 * H;
  constexpr int K = RANK;
  constexpr int ROW_U4 = K >> 3;        // 32 (RANK=256) or 40 (RANK=320)
  constexpr int NUM_CHUNKS = K / 64;    // 4 or 5 (8 uint4/row per chunk)
  constexpr int M_BLK = M_TILES * 8;

  const int h0 = static_cast<int>(blockIdx.x) * 16;
  const int m0 = static_cast<int>(blockIdx.y) * M_BLK;
  const int m_cnt = (M - m0 < M_BLK) ? (M - m0) : M_BLK;
  if (m_cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int s = static_cast<int>(threadIdx.y);
  const int tid = s * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBf16Up {
    uint4 w[2][4][16][8];        // 16,384 B
    float prod[4][M_BLK][16];    // <= 4,096 B
  };
  __shared__ __align__(16) SharedBf16Up sh;
  __shared__ __align__(16) nv_bfloat16 sX[M_BLK][K]; // <= 10,240 B

  const size_t w_row0 = static_cast<size_t>(s) * H + h0;
  const uint4* w_base = reinterpret_cast<const uint4*>(w_up) + w_row0 * ROW_U4;
  const int ld_r0 = lane >> 3; // 0..3
  const int ld_c = lane & 7;   // 0..7
  const int swz0 = ld_c ^ (ld_r0 & 7);
  const int swz1 = ld_c ^ ((ld_r0 + 4) & 7);

  auto issue_chunk = [&](int stage, int chunk) {
    const size_t col_off = static_cast<size_t>(chunk) * 8 + ld_c;
    q4mhc_cp16(&sh.w[stage][s][ld_r0][swz0],      w_base + static_cast<size_t>(ld_r0) * ROW_U4 + col_off);
    q4mhc_cp16(&sh.w[stage][s][ld_r0 + 4][swz1],  w_base + static_cast<size_t>(ld_r0 + 4) * ROW_U4 + col_off);
    q4mhc_cp16(&sh.w[stage][s][ld_r0 + 8][swz0],  w_base + static_cast<size_t>(ld_r0 + 8) * ROW_U4 + col_off);
    q4mhc_cp16(&sh.w[stage][s][ld_r0 + 12][swz1], w_base + static_cast<size_t>(ld_r0 + 12) * ROW_U4 + col_off);
    q4mhc_cp_commit();
  };

  issue_chunk(0, 0);

  const int total_x_u4 = m_cnt * ROW_U4;
  for (int idx = tid; idx < total_x_u4; idx += 128) {
    const int lm = idx / ROW_U4;
    const int c8 = idx - lm * ROW_U4;
    reinterpret_cast<uint4*>(sX[lm])[c8] =
        reinterpret_cast<const uint4*>(down_act + static_cast<size_t>(m0 + lm) * K)[c8];
  }

  float total0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float total1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const bool valid_b0 = (g < m_cnt);
  const bool valid_b1 = (M_TILES == 2) && (g + 8 < m_cnt);
  const uint4* sx_b0 = valid_b0 ? reinterpret_cast<const uint4*>(sX[g]) : nullptr;
  const uint4* sx_b1 = valid_b1 ? reinterpret_cast<const uint4*>(sX[g + 8]) : nullptr;

  for (int chunk = 0; chunk < NUM_CHUNKS; ++chunk) {
    const int cur = chunk & 1;
    const int nxt = cur ^ 1;
    if (chunk + 1 < NUM_CHUNKS) {
      issue_chunk(nxt, chunk + 1);
      q4mhc_cp_wait<1>();
    } else {
      q4mhc_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int cg = 0; cg < 2; ++cg) {
      const int swz_c = (cg * 4 + t) ^ (g & 7);
      const uint4 w0 = sh.w[cur][s][g][swz_c];
      const uint4 w1 = sh.w[cur][s][g + 8][swz_c];
      const int x_idx = (chunk * 2 + cg) * 4 + t;
      const uint4 xv0 = valid_b0 ? sx_b0[x_idx] : make_uint4(0, 0, 0, 0);
      q4mhc_mma_m16n8k16_bf16(total0[0], total0[1], total0[2], total0[3],
                              w0.x, w1.x, w0.y, w1.y, xv0.x, xv0.y);
      q4mhc_mma_m16n8k16_bf16(total0[0], total0[1], total0[2], total0[3],
                              w0.z, w1.z, w0.w, w1.w, xv0.z, xv0.w);
      if constexpr (M_TILES == 2) {
        const uint4 xv1 = valid_b1 ? sx_b1[x_idx] : make_uint4(0, 0, 0, 0);
        q4mhc_mma_m16n8k16_bf16(total1[0], total1[1], total1[2], total1[3],
                                w0.x, w1.x, w0.y, w1.y, xv1.x, xv1.y);
        q4mhc_mma_m16n8k16_bf16(total1[0], total1[1], total1[2], total1[3],
                                w0.z, w1.z, w0.w, w1.w, xv1.z, xv1.w);
      }
    }
    __syncthreads();
  }

  auto eval_prod = [&](int lm, int lr, float val) -> float {
    if (lm >= m_cnt) return 0.0f;
    const nv_bfloat16 sig = q4mhc_bf16_sigmoid(__float2bfloat16(val));
    const nv_bfloat16 nv = normed[static_cast<size_t>(m0 + lm) * W + w_row0 + lr];
    return __bfloat162float(__float2bfloat16(__bfloat162float(sig) * __bfloat162float(nv)));
  };
  const float p00 = eval_prod(2 * t, g, total0[0]);
  const float p01 = eval_prod(2 * t + 1, g, total0[1]);
  const float p02 = eval_prod(2 * t, g + 8, total0[2]);
  const float p03 = eval_prod(2 * t + 1, g + 8, total0[3]);
  float p10 = 0.0f, p11 = 0.0f, p12 = 0.0f, p13 = 0.0f;
  if constexpr (M_TILES == 2) {
    p10 = eval_prod(8 + 2 * t, g, total1[0]);
    p11 = eval_prod(8 + 2 * t + 1, g, total1[1]);
    p12 = eval_prod(8 + 2 * t, g + 8, total1[2]);
    p13 = eval_prod(8 + 2 * t + 1, g + 8, total1[3]);
  }
  __syncthreads();

  sh.prod[s][2 * t][g] = p00;
  sh.prod[s][2 * t + 1][g] = p01;
  sh.prod[s][2 * t][g + 8] = p02;
  sh.prod[s][2 * t + 1][g + 8] = p03;
  if constexpr (M_TILES == 2) {
    sh.prod[s][8 + 2 * t][g] = p10;
    sh.prod[s][8 + 2 * t + 1][g] = p11;
    sh.prod[s][8 + 2 * t][g + 8] = p12;
    sh.prod[s][8 + 2 * t + 1][g + 8] = p13;
  }
  __syncthreads();

  for (int idx = tid; idx < m_cnt * 16; idx += 128) {
    const int lm = idx >> 4;
    const int lr = idx & 15;
    const float mean_v = 0.25f * (
        (sh.prod[0][lm][lr] + sh.prod[1][lm][lr]) +
        (sh.prod[2][lm][lr] + sh.prod[3][lm][lr]));
    mixed[static_cast<size_t>(m0 + lm) * H + h0 + lr] = __float2bfloat16(mean_v);
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 9C: qwen4_hc_down_act_bf16_prefill_cuda (M > 16, single-pass BF16 TC!)
// - BM=64, BN=RANK (256 or 320), BK=32, 8 warps (256 threads), 2-stage cp.async.
// - Static SMEM: 40,960 B (R=256) or 49,152 B (R=320) <= 48 KiB (2 CTAs/SM!).
// - Reads normed ONCE per 64-token M-tile; computes ALL RANK down cols +
//   optional 4 w_inj rows (INJ_MODE: 0=none, 2=BF16, 3=FP16, 4=FP32) in 1 pass!
// - Zero-bank-conflict XOR swizzle c ^ ((r >> 1) & 3) + ldmatrix.x4/.x2 + MMA.
// - Grid: dim3((M + 63) / 64, 1, 1), Block: dim3(256, 1, 1).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int INJ_MODE>
__global__ __launch_bounds__(256, 2) void qwen4_hc_down_act_bf16_prefill_cuda(
    const nv_bfloat16* __restrict__ normed,
    const nv_bfloat16* __restrict__ w_down,
    const void* __restrict__ w_inj,
    nv_bfloat16* __restrict__ down_act,
    nv_bfloat16* __restrict__ inject_gate,
    int M) {
  constexpr int BM = 64;
  constexpr int BN = RANK;
  constexpr int BK = 32;
  constexpr int K_STEPS = W_DIM / BK;          // 256 (W=8192) or 320 (W=10240)
  constexpr int X_U4 = W_DIM >> 3;             // 1024 or 1280
  constexpr int W_LOAD_ITERS = (BN * 4) / 256; // 4 (R=256) or 5 (R=320)
  constexpr int WARP_N = BN / 8;               // 32 or 40
  constexpr int J_ITERS = WARP_N / 8;          // 4 or 5

  const int m0 = static_cast<int>(blockIdx.x) * BM;
  if (m0 >= M) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Stage {
    alignas(16) uint4 x[BM][4];
    alignas(16) uint4 w[BN][4];
  };
  __shared__ Stage smem[2];

  const uint4* x_u4 = reinterpret_cast<const uint4*>(normed);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_down);

  const int xr = tid >> 2; // 0..63
  const int xk = tid & 3;  // 0..3
  const int gm_x = m0 + xr;
  const bool x_valid = (gm_x < M);
  const uint4* x_ptr_base = x_u4 + static_cast<size_t>(x_valid ? gm_x : 0) * X_U4 + xk;
  const int x_swz = xk ^ ((xr >> 1) & 3);

  auto load_stage = [&](int s_idx, int step) {
    ptx_cp_async16_cg_zfill(&smem[s_idx].x[xr][x_swz], x_ptr_base + step * 4, x_valid);
#pragma unroll
    for (int it = 0; it < W_LOAD_ITERS; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 2;
      const int c = idx & 3;
      ptx_cp_async16_cg(&smem[s_idx].w[r][c ^ ((r >> 1) & 3)],
                        w_u4 + static_cast<size_t>(r) * X_U4 + step * 4 + c);
    }
    ptx_cp_commit();
  };

  float acc[4][J_ITERS][4];
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int j = 0; j < J_ITERS; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  float inj_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  load_stage(0, 0);

  const int ld_a_r = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b4_r = (lane & 7) + (lane >> 4) * 8;
  const int ld_b4_c = (lane >> 3) & 1;
  const int ld_b2_r = lane & 7;
  const int ld_b2_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      unsigned int a0[4], a1[4], a2[4], a3[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int r = i * 16 + ld_a_r;
        ptx_ldmatrix_x4(a0[i], a1[i], a2[i], a3[i],
                        &smem[cur].x[r][(kh * 2 + ld_a_c) ^ ((r >> 1) & 3)]);
      }
#pragma unroll
      for (int jp = 0; jp < (J_ITERS / 2); ++jp) {
        const int j0 = jp * 2;
        const int j1 = j0 + 1;
        const int br = warp * WARP_N + j0 * 8 + ld_b4_r;
        unsigned int b00, b01, b10, b11;
        ptx_ldmatrix_x4(b00, b01, b10, b11,
                        &smem[cur].w[br][(kh * 2 + ld_b4_c) ^ ((br >> 1) & 3)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ptx_mma_m16n8k16_bf16(acc[i][j0][0], acc[i][j0][1], acc[i][j0][2], acc[i][j0][3],
                                a0[i], a1[i], a2[i], a3[i], b00, b01);
          ptx_mma_m16n8k16_bf16(acc[i][j1][0], acc[i][j1][1], acc[i][j1][2], acc[i][j1][3],
                                a0[i], a1[i], a2[i], a3[i], b10, b11);
        }
      }
      if constexpr ((J_ITERS & 1) != 0) {
        constexpr int jt = J_ITERS - 1;
        const int br = warp * WARP_N + jt * 8 + ld_b2_r;
        unsigned int b0, b1;
        ptx_ldmatrix_x2(b0, b1,
                        &smem[cur].w[br][(kh * 2 + ld_b2_c) ^ ((br >> 1) & 3)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          ptx_mma_m16n8k16_bf16(acc[i][jt][0], acc[i][jt][1], acc[i][jt][2], acc[i][jt][3],
                                a0[i], a1[i], a2[i], a3[i], b0, b1);
        }
      }
    }

    if constexpr (INJ_MODE != 0) {
      if (x_valid) {
        const uint4 xv = smem[cur].x[xr][x_swz];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        float xf[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 f = __bfloat1622float2(xp[k]);
          xf[2 * k] = f.x;
          xf[2 * k + 1] = f.y;
        }
        const int x_col_u4 = step * 4 + xk;
        if constexpr (INJ_MODE == 2) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(s) * X_U4 + x_col_u4];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 f = __bfloat1622float2(wp[k]);
              d = fmaf(xf[2 * k], f.x, fmaf(xf[2 * k + 1], f.y, d));
            }
            inj_acc[s] += d;
          }
        } else if constexpr (INJ_MODE == 3) {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const uint4 wv = reinterpret_cast<const uint4*>(w_inj)[static_cast<size_t>(s) * X_U4 + x_col_u4];
            const __half2* wp = reinterpret_cast<const __half2*>(&wv);
            float d = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 f = __half22float2(wp[k]);
              d = fmaf(xf[2 * k], f.x, fmaf(xf[2 * k + 1], f.y, d));
            }
            inj_acc[s] += d;
          }
        } else {
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            const float4* wp = reinterpret_cast<const float4*>(w_inj) +
                (static_cast<size_t>(s) * X_U4 + x_col_u4) * 2;
            const float4 a = wp[0];
            const float4 b = wp[1];
            float d = fmaf(xf[0], a.x, fmaf(xf[1], a.y, fmaf(xf[2], a.z, fmaf(xf[3], a.w, 0.0f))));
            d = fmaf(xf[4], b.x, fmaf(xf[5], b.y, fmaf(xf[6], b.z, fmaf(xf[7], b.w, d))));
            inj_acc[s] += d;
          }
        }
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r0 = m0 + i * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < J_ITERS; ++j) {
      const int col = warp * WARP_N + j * 8 + 2 * t;
      if (r0 < M) {
        const nv_bfloat16 s0 = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[i][j][0])) * 0.25f);
        const nv_bfloat16 s1 = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[i][j][1])) * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(down_act + static_cast<size_t>(r0) * BN + col) =
            __halves2bfloat162(q4mhc_bf16_silu(s0), q4mhc_bf16_silu(s1));
      }
      if (r1 < M) {
        const nv_bfloat16 s2 = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[i][j][2])) * 0.25f);
        const nv_bfloat16 s3 = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[i][j][3])) * 0.25f);
        *reinterpret_cast<__nv_bfloat162*>(down_act + static_cast<size_t>(r1) * BN + col) =
            __halves2bfloat162(q4mhc_bf16_silu(s2), q4mhc_bf16_silu(s3));
      }
    }
  }

  if constexpr (INJ_MODE != 0) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      inj_acc[s] += __shfl_xor_sync(0xffffffffu, inj_acc[s], 1, 4);
      inj_acc[s] += __shfl_xor_sync(0xffffffffu, inj_acc[s], 2, 4);
    }
    if (xk == 0 && x_valid) {
      nv_bfloat16* dst = inject_gate + static_cast<size_t>(gm_x) * 4;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const nv_bfloat16 scaled = __float2bfloat16(__bfloat162float(__float2bfloat16(inj_acc[s])) * 0.25f);
        dst[s] = __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) * 2.0f);
      }
    }
  } else {
    (void)inj_acc;
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Kernel 10C: qwen4_hc_up_mix_bf16_prefill_cuda (M > 16, fused BF16 TC up-mix!)
// - BM=64, BH=32 (BN=128 across 4 streams), BK=32, 8 warps (256 threads).
// - 2-stage cp.async + union SMEM = 24,576 B (24 KB -> 3-4 CTAs/SM!).
// - Zero [M, W] DRAM intermediate; exact BF16 rounding parity with mma kernel!
// - Grid: dim3(((M + 63) / 64) * (H / 32), 1, 1), Block: dim3(256, 1, 1).
// ----------------------------------------------------------------------------
template <int H, int RANK>
__global__ __launch_bounds__(256, 3) void qwen4_hc_up_mix_bf16_prefill_cuda(
    const nv_bfloat16* __restrict__ down_act,
    const nv_bfloat16* __restrict__ w_up,
    const nv_bfloat16* __restrict__ normed,
    nv_bfloat16* __restrict__ mixed,
    int M) {
  constexpr int W = 4 * H;
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int BK = 32;
  constexpr int K_STEPS = RANK / BK;    // 8 (R=256) or 10 (R=320)
  constexpr int X_U4 = RANK >> 3;       // 32 or 40
  constexpr int num_h_tiles = H / BH;   // 64 (H=2048) or 80 (H=2560)

  const int num_m_tiles = (M + BM - 1) / BM;
  const int lin = static_cast<int>(blockIdx.x);
  constexpr int BAND_M = 8;
  const int tiles_per_band = BAND_M * num_h_tiles;
  const int band = lin / tiles_per_band;
  const int in_band = lin - band * tiles_per_band;
  const int band_m0 = band * BAND_M;
  const int band_rows = (num_m_tiles - band_m0 < BAND_M) ? (num_m_tiles - band_m0) : BAND_M;
  const int h_tile = in_band / band_rows;
  const int m_tile = band_m0 + (in_band - h_tile * band_rows);
  if (h_tile >= num_h_tiles || m_tile >= num_m_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2; // 0..1 (32 M-rows each)
  const int st = warp & 3;  // 0..3 (stream 0..3)
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int h0 = h_tile * BH;

  struct Stage {
    alignas(16) uint4 x[BM][4];   // 4,096 B
    alignas(16) uint4 w[128][4];  // 8,192 B
  };
  union SmemU {
    Stage st[2];                  // 24,576 B (24 KB)
    float red[2][4][16][BH + 1];  // 16,896 B (stride 33 -> 0 read bank conflicts)
  };
  __shared__ SmemU smem_u;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(down_act);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_up);

  const int xr = tid >> 2; // 0..63
  const int xk = tid & 3;  // 0..3
  const int gm_x = m0 + xr;
  const bool x_valid = (gm_x < M);
  const uint4* x_ptr_base = x_u4 + static_cast<size_t>(x_valid ? gm_x : 0) * X_U4 + xk;
  const int x_swz = xk ^ ((xr >> 1) & 3);

  auto load_stage = [&](int s_idx, int step) {
    ptx_cp_async16_cg_zfill(&smem_u.st[s_idx].x[xr][x_swz], x_ptr_base + step * 4, x_valid);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 2; // 0..127
      const int c = idx & 3;  // 0..3
      const int row_g = (r >> 5) * H + h0 + (r & 31);
      ptx_cp_async16_cg(&smem_u.st[s_idx].w[r][c ^ ((r >> 1) & 3)],
                        w_u4 + static_cast<size_t>(row_g) * X_U4 + step * 4 + c);
    }
    ptx_cp_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  load_stage(0, 0);

  const int ld_a_r = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b4_r = (lane & 7) + (lane >> 4) * 8;
  const int ld_b4_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      unsigned int a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = ld_a_r + i * 16;
        ptx_ldmatrix_x4(a0[i], a1[i], a2[i], a3[i],
                        &smem_u.st[cur].x[r][(kh * 2 + ld_a_c) ^ ((r >> 1) & 3)]);
      }
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int j0 = jp * 2;
        const int j1 = j0 + 1;
        const int br = st * 32 + jp * 16 + ld_b4_r;
        unsigned int b00, b01, b10, b11;
        ptx_ldmatrix_x4(b00, b01, b10, b11,
                        &smem_u.st[cur].w[br][(kh * 2 + ld_b4_c) ^ ((br >> 1) & 3)]);
        ptx_mma_m16n8k16_bf16(acc[0][j0][0], acc[0][j0][1], acc[0][j0][2], acc[0][j0][3],
                              a0[0], a1[0], a2[0], a3[0], b00, b01);
        ptx_mma_m16n8k16_bf16(acc[1][j0][0], acc[1][j0][1], acc[1][j0][2], acc[1][j0][3],
                              a0[1], a1[1], a2[1], a3[1], b00, b01);
        ptx_mma_m16n8k16_bf16(acc[0][j1][0], acc[0][j1][1], acc[0][j1][2], acc[0][j1][3],
                              a0[0], a1[0], a2[0], a3[0], b10, b11);
        ptx_mma_m16n8k16_bf16(acc[1][j1][0], acc[1][j1][1], acc[1][j1][2], acc[1][j1][3],
                              a0[1], a1[1], a2[1], a3[1], b10, b11);
      }
    }
    __syncthreads();
  }

  auto eval_prod2 = [&](int r, size_t n_off, float a0, float a1, float& p0, float& p1) {
    if (r < M) {
      const __nv_bfloat162 nv = *reinterpret_cast<const __nv_bfloat162*>(
          normed + static_cast<size_t>(r) * W + n_off);
      const float2 nf = __bfloat1622float2(nv);
      const nv_bfloat16 s0 = q4mhc_bf16_sigmoid(__float2bfloat16(a0));
      const nv_bfloat16 s1 = q4mhc_bf16_sigmoid(__float2bfloat16(a1));
      p0 = __bfloat162float(__float2bfloat16(__bfloat162float(s0) * nf.x));
      p1 = __bfloat162float(__float2bfloat16(__bfloat162float(s1) * nf.y));
    } else {
      p0 = 0.0f;
      p1 = 0.0f;
    }
  };

#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r0 = m0 + wm * 32 + i * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * 8 + 2 * t;
      const size_t n_off = static_cast<size_t>(st) * H + h0 + col;
      float v00, v01, v10, v11;
      eval_prod2(r0, n_off, acc[i][j][0], acc[i][j][1], v00, v01);
      eval_prod2(r1, n_off, acc[i][j][2], acc[i][j][3], v10, v11);
      smem_u.red[wm][st][g][col] = v00;
      smem_u.red[wm][st][g][col + 1] = v01;
      smem_u.red[wm][st][g + 8][col] = v10;
      smem_u.red[wm][st][g + 8][col + 1] = v11;
    }
    __syncthreads();
    if (st < 2) {
      const int r_in = st * 8 + (lane >> 2);
      const int q4 = lane & 3;
      const int gm = m0 + wm * 32 + i * 16 + r_in;
      if (gm < M) {
        const int c0 = q4 * 8;
        uint4 out_v;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float m0v = 0.25f * ((smem_u.red[wm][0][r_in][c0 + 2 * k] + smem_u.red[wm][1][r_in][c0 + 2 * k]) +
                                     (smem_u.red[wm][2][r_in][c0 + 2 * k] + smem_u.red[wm][3][r_in][c0 + 2 * k]));
          const float m1v = 0.25f * ((smem_u.red[wm][0][r_in][c0 + 2 * k + 1] + smem_u.red[wm][1][r_in][c0 + 2 * k + 1]) +
                                     (smem_u.red[wm][2][r_in][c0 + 2 * k + 1] + smem_u.red[wm][3][r_in][c0 + 2 * k + 1]));
          op[k] = __floats2bfloat162_rn(m0v, m1v);
        }
        reinterpret_cast<uint4*>(mixed + static_cast<size_t>(gm) * H + h0)[q4] = out_v;
      }
    }
    if (i == 0) __syncthreads();
  }
}
)cuda"
R"cuda(
// ============================================================================
// Fused L2-Tiled + 2-Stream Ping-Pong Prefill Slice Kernels
// ============================================================================

// ----------------------------------------------------------------------------
// Slice Kernel 1: qwen4_inject_norm_4stream_slice_cuda<H, HAS_INJECT, W_FP32>
// Persistent CTA over slice tokens [0..cur_m), reading x[m_offset+lm] via
// ld.cs.u4, reading branch[m_offset+lm] ONCE via ld.cs.u4 (when HAS_INJECT),
// writing x_out[m_offset+lm] via st.cs.u4, reducing all 4 streams in 1 pair of
// __syncthreads(), and writing L2-hot normed_slice[lm] with normal cached store.
// Grid: dim3(min(cur_m, 16 or 96), 1, 1), Block: dim3(H / 8, 1, 1).
// ----------------------------------------------------------------------------
template <int H, bool HAS_INJECT, bool W_FP32>
__global__ __launch_bounds__(H / 8, (H <= 2048) ? 4 : 3) void qwen4_inject_norm_4stream_slice_cuda(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ branch,
    const nv_bfloat16* __restrict__ inject_gate,
    const void* __restrict__ norm_w,
    nv_bfloat16* __restrict__ x_out,
    nv_bfloat16* __restrict__ normed_slice,
    int m_offset,
    int cur_m,
    float eps,
    float weight_offset) {
  constexpr int W = 4 * H;
  constexpr int BLOCK = H / 8;
  constexpr int WARPS = BLOCK / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ float warp_sums[4][WARPS];
  __shared__ float inv_denom[4];

  for (int lm = static_cast<int>(blockIdx.x); lm < cur_m;
       lm += static_cast<int>(gridDim.x)) {
    const int gm = m_offset + lm;
    [[maybe_unused]] uint4 bv = make_uint4(0u, 0u, 0u, 0u);
    [[maybe_unused]] float g[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if constexpr (HAS_INJECT) {
      bv = ptx_ld_cs_u4(
          reinterpret_cast<const uint4*>(branch + static_cast<size_t>(gm) * H) +
          tid);
      const nv_bfloat16* gp = inject_gate + static_cast<size_t>(gm) * 4;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        g[s] = __bfloat162float(gp[s]);
      }
    }

    uint4 rv[4];
    float sq[4];
    const size_t x_row_base = static_cast<size_t>(gm) * W;

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const size_t stream_off = x_row_base + static_cast<size_t>(s) * H;
      const uint4 xv = ptx_ld_cs_u4(
          reinterpret_cast<const uint4*>(x + stream_off) + tid);
      float sq_s = 0.0f;
      if constexpr (HAS_INJECT) {
        const float gs = g[s];
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* b2 = reinterpret_cast<const __nv_bfloat162*>(&bv);
        __nv_bfloat162* r2 = reinterpret_cast<__nv_bfloat162*>(&rv[s]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 xf = __bfloat1622float2(x2[j]);
          const float2 bf = __bfloat1622float2(b2[j]);
          const nv_bfloat16 sp0 = __float2bfloat16(bf.x * gs);
          const nv_bfloat16 sp1 = __float2bfloat16(bf.y * gs);
          const nv_bfloat16 r0 = __float2bfloat16(xf.x + __bfloat162float(sp0));
          const nv_bfloat16 r1 = __float2bfloat16(xf.y + __bfloat162float(sp1));
          r2[j] = __halves2bfloat162(r0, r1);
          const float f0 = __bfloat162float(r0);
          const float f1 = __bfloat162float(r1);
          sq_s = fmaf(f0, f0, fmaf(f1, f1, sq_s));
        }
        ptx_st_cs_u4(reinterpret_cast<uint4*>(x_out + stream_off) + tid, rv[s]);
      } else {
        rv[s] = xv;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 f = __bfloat1622float2(x2[j]);
          sq_s = fmaf(f.x, f.x, fmaf(f.y, f.y, sq_s));
        }
      }
      sq[s] = sq_s;
    }

#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float ws = q4mhc_warp_sum(sq[s]);
      if (lane == 0) {
        warp_sums[s][warp] = ws;
      }
    }
    __syncthreads();

    if (warp < 4) {
      float tot = (lane < WARPS) ? warp_sums[warp][lane] : 0.0f;
      tot = q4mhc_warp_sum(tot);
      if (lane == 0) {
        inv_denom[warp] =
            1.0f / sqrtf(tot * (1.0f / static_cast<float>(H)) + eps);
      }
    }
    __syncthreads();

    const size_t n_row_base = static_cast<size_t>(lm) * W;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      const float id = inv_denom[s];
      const __nv_bfloat162* r2 =
          reinterpret_cast<const __nv_bfloat162*>(&rv[s]);
      const size_t w_base =
          static_cast<size_t>(s) * H + static_cast<size_t>(tid) * 8;
      uint4 nv;
      __nv_bfloat162* n2 = reinterpret_cast<__nv_bfloat162*>(&nv);
      if constexpr (W_FP32) {
        const float4 w0 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(norm_w) + w_base);
        const float4 w1 = *reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(norm_w) + w_base + 4);
        const float wf[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 rf = __bfloat1622float2(r2[j]);
          n2[j] = __floats2bfloat162_rn(
              (rf.x * id) * (wf[2 * j] + weight_offset),
              (rf.y * id) * (wf[2 * j + 1] + weight_offset));
        }
      } else {
        const uint4 wv = *reinterpret_cast<const uint4*>(
            reinterpret_cast<const nv_bfloat16*>(norm_w) + w_base);
        const __nv_bfloat162* w2 =
            reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float2 rf = __bfloat1622float2(r2[j]);
          const float2 wf = __bfloat1622float2(w2[j]);
          n2[j] = __floats2bfloat162_rn(
              (rf.x * id) * (wf.x + weight_offset),
              (rf.y * id) * (wf.y + weight_offset));
        }
      }
      reinterpret_cast<uint4*>(
          normed_slice + n_row_base + static_cast<size_t>(s) * H)[tid] = nv;
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Slice Kernel 2: qwen4_hc_down_act_bf16_slice_cuda<W_DIM, RANK, INJ_MODE>
// - BM=32, BN=64, BK=64, 8 warps (2x4 warp grid -> 8 float acc regs/thread!).
// - 24 KiB SMEM (2-stage cp.async.cg + zero-bank-conflict c ^ (r & 7) swizzle).
// - Zero Split-K reduce kernel; 32 CTAs for M_SLICE=256, R=256 (fills 48 SMs
//   together with 16 persistent CTAs on s_aux!).
// - Optional w_inj CTAs (scheduled first at bid < m_tiles): BF16 uses TC MMA
//   (BK=128 split across 8 warps), FP16/FP32 uses L2-hot vectorized FP32 dot.
// - INJ_MODE: 0=none, 2=BF16, 3=FP16, 4=FP32.
// - Grid: dim3(m_tiles * (RANK / 64 + (INJ_MODE ? 1 : 0)), 1, 1), Block: dim3(256).
// ----------------------------------------------------------------------------
template <int W_DIM, int RANK, int INJ_MODE>
__global__ __launch_bounds__(256, 3) void qwen4_hc_down_act_bf16_slice_cuda(
    const nv_bfloat16* __restrict__ normed_slice,
    const nv_bfloat16* __restrict__ w_down,
    const void* __restrict__ w_inj,
    nv_bfloat16* __restrict__ down_slice,
    nv_bfloat16* __restrict__ inject_gate,
    int m_offset,
    int cur_m) {
  constexpr int BM = 32;
  constexpr int BN = 64;
  constexpr int BK = 64;
  constexpr int X_U4 = W_DIM >> 3;        // 1024 (W=8192) or 1280 (W=10240)
  constexpr int N_TILES = RANK / BN;      // 4 (R=256) or 5 (R=320)
  constexpr int K_STEPS = W_DIM / BK;     // 128 or 160

  const int m_tiles = (cur_m + BM - 1) / BM;
  const int bid = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct DownStage {
    alignas(16) uint4 x[BM][8];  // 4,096 B
    alignas(16) uint4 w[BN][8];  // 8,192 B
  };
  struct InjStage {
    alignas(16) uint4 x[BM][16]; // 8,192 B
    alignas(16) uint4 w[8][16];  // 2,048 B
  };
  union SmemDownSlice {
    DownStage d[2];              // 24,576 B
    InjStage inj[2];             // 20,480 B
    float inj_red[8][BM][5];     // 5,120 B
  };
  __shared__ SmemDownSlice sh;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(normed_slice);

  if constexpr (INJ_MODE != 0) {
    if (bid < m_tiles) {
      const int m0 = bid * BM;
      const int m_cnt = (cur_m - m0 < BM) ? (cur_m - m0) : BM;
      if (m_cnt <= 0) return;

      if constexpr (INJ_MODE == 2) {
        constexpr int K_STEPS_INJ = W_DIM / 128; // 64 or 80
        const uint4* wi_u4 = reinterpret_cast<const uint4*>(w_inj);
        const int xr0 = tid >> 4; // 0..15
        const int xr1 = xr0 + 16; // 16..31
        const int xc = tid & 15;  // 0..15
        const bool v0 = (xr0 < m_cnt);
        const bool v1 = (xr1 < m_cnt);
        const uint4* xp0 =
            x_u4 + static_cast<size_t>(v0 ? (m0 + xr0) : 0) * X_U4 + xc;
        const uint4* xp1 =
            x_u4 + static_cast<size_t>(v1 ? (m0 + xr1) : 0) * X_U4 + xc;
        const int xsw0 = xc ^ (xr0 & 7);
        const int xsw1 = xc ^ (xr1 & 7);

        const bool ld_w = (tid < 128);
        const int wr = tid >> 4; // 0..7
        const int wr_clamped = (wr < 4) ? wr : 3;
        const uint4* wp =
            wi_u4 + static_cast<size_t>(wr_clamped) * X_U4 + xc;
        const int wsw = xc ^ (wr & 7);

        auto load_inj_stage = [&](int s_idx, int step) {
          const int k_off = step * 16;
          ptx_cp_async16_cg_zfill(&sh.inj[s_idx].x[xr0][xsw0], xp0 + k_off, v0);
          ptx_cp_async16_cg_zfill(&sh.inj[s_idx].x[xr1][xsw1], xp1 + k_off, v1);
          if (ld_w) {
            ptx_cp_async16_cg(&sh.inj[s_idx].w[wr][wsw], wp + k_off);
          }
          ptx_cp_commit();
        };

        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        load_inj_stage(0, 0);

        const int ld_a_r = lane & 15;
        const int ld_a_c = warp * 2 + (lane >> 4);
        const int ld_b2_r = lane & 7;
        const int ld_b2_c = warp * 2 + ((lane >> 3) & 1);
        const int a_swz = ld_a_c ^ (ld_a_r & 7);
        const int b_swz = ld_b2_c ^ (ld_b2_r & 7);

#pragma unroll 1
        for (int step = 0; step < K_STEPS_INJ; ++step) {
          const int cur = step & 1;
          const int nxt = cur ^ 1;
          if (step + 1 < K_STEPS_INJ) {
            load_inj_stage(nxt, step + 1);
            ptx_cp_wait<1>();
          } else {
            ptx_cp_wait<0>();
          }
          __syncthreads();

          unsigned int a0_0, a1_0, a2_0, a3_0;
          unsigned int a0_1, a1_1, a2_1, a3_1;
          unsigned int b0, b1;
          ptx_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                          &sh.inj[cur].x[ld_a_r][a_swz]);
          ptx_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                          &sh.inj[cur].x[16 + ld_a_r][a_swz]);
          ptx_ldmatrix_x2(b0, b1, &sh.inj[cur].w[ld_b2_r][b_swz]);

          ptx_mma_m16n8k16_bf16(acc0[0], acc0[1], acc0[2], acc0[3],
                                a0_0, a1_0, a2_0, a3_0, b0, b1);
          ptx_mma_m16n8k16_bf16(acc1[0], acc1[1], acc1[2], acc1[3],
                                a0_1, a1_1, a2_1, a3_1, b0, b1);
          __syncthreads();
        }

        if (t < 2) {
          sh.inj_red[warp][g][2 * t] = acc0[0];
          sh.inj_red[warp][g][2 * t + 1] = acc0[1];
          sh.inj_red[warp][g + 8][2 * t] = acc0[2];
          sh.inj_red[warp][g + 8][2 * t + 1] = acc0[3];
          sh.inj_red[warp][g + 16][2 * t] = acc1[0];
          sh.inj_red[warp][g + 16][2 * t + 1] = acc1[1];
          sh.inj_red[warp][g + 24][2 * t] = acc1[2];
          sh.inj_red[warp][g + 24][2 * t + 1] = acc1[3];
        }
        __syncthreads();

        if (tid < m_cnt * 4) {
          const int lm_in = tid >> 2;
          const int rr = tid & 3;
          float sum = 0.0f;
#pragma unroll
          for (int ww = 0; ww < 8; ++ww) {
            sum += sh.inj_red[ww][lm_in][rr];
          }
          const nv_bfloat16 scaled = __float2bfloat16(
              __bfloat162float(__float2bfloat16(sum)) * 0.25f);
          inject_gate[static_cast<size_t>(m_offset + m0 + lm_in) * 4 + rr] =
              __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) *
                               2.0f);
        }
        return;
      } else {
        // INJ_MODE == 3 (FP16) or 4 (FP32): 8 warps = 4 rows x 2 halves of 16 tokens
        const int r = warp & 3;
        const int mh = warp >> 2;
        const int m_sub0 = mh * 16;
        const int m_sub = (m_cnt - m_sub0 > 16)
                              ? 16
                              : ((m_cnt - m_sub0 > 0) ? (m_cnt - m_sub0) : 0);
        if (m_sub <= 0) return;

        float acc_m[16];
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          acc_m[m] = 0.0f;
        }
        for (int idx = lane; idx < X_U4; idx += 32) {
          float wf[8];
          if constexpr (INJ_MODE == 3) {
            const uint4 wv = reinterpret_cast<const uint4*>(w_inj)
                [static_cast<size_t>(r) * X_U4 + idx];
            const __half2* wp = reinterpret_cast<const __half2*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const float2 f = __half22float2(wp[j]);
              wf[2 * j] = f.x;
              wf[2 * j + 1] = f.y;
            }
          } else {
            const float4* wp = reinterpret_cast<const float4*>(w_inj) +
                (static_cast<size_t>(r) * X_U4 + idx) * 2;
            const float4 a = wp[0];
            const float4 b = wp[1];
            wf[0] = a.x; wf[1] = a.y; wf[2] = a.z; wf[3] = a.w;
            wf[4] = b.x; wf[5] = b.y; wf[6] = b.z; wf[7] = b.w;
          }
#pragma unroll
          for (int m = 0; m < 16; ++m) {
            if (m < m_sub) {
              const uint4 xv =
                  x_u4[static_cast<size_t>(m0 + m_sub0 + m) * X_U4 + idx];
              const __nv_bfloat162* xp =
                  reinterpret_cast<const __nv_bfloat162*>(&xv);
              float d = 0.0f;
#pragma unroll
              for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(xp[j]);
                d = fmaf(f.x, wf[2 * j], fmaf(f.y, wf[2 * j + 1], d));
              }
              acc_m[m] += d;
            }
          }
        }
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m < m_sub) {
            const float sum = q4mhc_warp_sum(acc_m[m]);
            if (lane == 0) {
              const nv_bfloat16 scaled = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(sum)) * 0.25f);
              inject_gate[static_cast<size_t>(m_offset + m0 + m_sub0 + m) * 4 +
                          r] =
                  __float2bfloat16(__bfloat162float(q4mhc_bf16_sigmoid(scaled)) *
                                   2.0f);
            }
          }
        }
        return;
      }
    }
  }

  // w_down tile: BM=32, BN=64, BK=64, 2x4 warp grid (16x16 per warp)
  const int d_bid = (INJ_MODE != 0) ? (bid - m_tiles) : bid;
  const int m_tile = d_bid / N_TILES;
  const int n_tile = d_bid - m_tile * N_TILES;
  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  if (m0 >= cur_m) return;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_down);
  const int xr = tid >> 3; // 0..31
  const int xk = tid & 7;  // 0..7
  const int lm_x = m0 + xr;
  const bool x_valid = (lm_x < cur_m);
  const uint4* x_ptr = x_u4 + static_cast<size_t>(x_valid ? lm_x : 0) * X_U4 + xk;
  const uint4* w_ptr0 = w_u4 + static_cast<size_t>(n0 + xr) * X_U4 + xk;
  const uint4* w_ptr1 = w_u4 + static_cast<size_t>(n0 + xr + 32) * X_U4 + xk;
  const int swz = xk ^ (xr & 7);

  auto load_down_stage = [&](int s_idx, int step) {
    const int k_off = step * 8;
    ptx_cp_async16_cg_zfill(&sh.d[s_idx].x[xr][swz], x_ptr + k_off, x_valid);
    ptx_cp_async16_cg(&sh.d[s_idx].w[xr][swz], w_ptr0 + k_off);
    ptx_cp_async16_cg(&sh.d[s_idx].w[xr + 32][swz], w_ptr1 + k_off);
    ptx_cp_commit();
  };

  float acc[2][4] = {
      {0.0f, 0.0f, 0.0f, 0.0f},
      {0.0f, 0.0f, 0.0f, 0.0f},
  };
  load_down_stage(0, 0);

  const int wm = warp >> 2; // 0..1
  const int wn = warp & 3;  // 0..3
  const int ar = wm * 16 + (lane & 15);
  const int ac_base = lane >> 4;
  const int br = wn * 16 + (lane & 7) + (lane >> 4) * 8;
  const int bc_base = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) {
      load_down_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 4; ++kh) {
      unsigned int a0, a1, a2, a3;
      unsigned int b00, b01, b10, b11;
      ptx_ldmatrix_x4(a0, a1, a2, a3,
                      &sh.d[cur].x[ar][(kh * 2 + ac_base) ^ (ar & 7)]);
      ptx_ldmatrix_x4(b00, b01, b10, b11,
                      &sh.d[cur].w[br][(kh * 2 + bc_base) ^ (br & 7)]);
      ptx_mma_m16n8k16_bf16(acc[0][0], acc[0][1], acc[0][2], acc[0][3],
                            a0, a1, a2, a3, b00, b01);
      ptx_mma_m16n8k16_bf16(acc[1][0], acc[1][1], acc[1][2], acc[1][3],
                            a0, a1, a2, a3, b10, b11);
    }
    __syncthreads();
  }

  const int r0 = m0 + wm * 16 + g;
  const int r1 = r0 + 8;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const int col = n0 + wn * 16 + j * 8 + 2 * t;
    if (r0 < cur_m) {
      const nv_bfloat16 s0 = __float2bfloat16(
          __bfloat162float(__float2bfloat16(acc[j][0])) * 0.25f);
      const nv_bfloat16 s1 = __float2bfloat16(
          __bfloat162float(__float2bfloat16(acc[j][1])) * 0.25f);
      *reinterpret_cast<__nv_bfloat162*>(
          down_slice + static_cast<size_t>(r0) * RANK + col) =
          __halves2bfloat162(q4mhc_bf16_silu(s0), q4mhc_bf16_silu(s1));
    }
    if (r1 < cur_m) {
      const nv_bfloat16 s2 = __float2bfloat16(
          __bfloat162float(__float2bfloat16(acc[j][2])) * 0.25f);
      const nv_bfloat16 s3 = __float2bfloat16(
          __bfloat162float(__float2bfloat16(acc[j][3])) * 0.25f);
      *reinterpret_cast<__nv_bfloat162*>(
          down_slice + static_cast<size_t>(r1) * RANK + col) =
          __halves2bfloat162(q4mhc_bf16_silu(s2), q4mhc_bf16_silu(s3));
    }
  }
}
)cuda"
R"cuda(
// ----------------------------------------------------------------------------
// Slice Kernel 3: qwen4_hc_up_mix_bf16_slice_cuda<H, RANK>
// - BM=64, BH=32, BK=32, 8 warps, 24 KiB union SMEM (3-4 CTAs/SM!).
// - Stages BF16 sig across both i=0,1 into smem_u.sig[2][4][32][40] (0 write
//   bank conflicts, 16B-aligned rows) with 1 single __syncthreads()!
// - All 8 warps active in epilogue: coalesced 16B uint4 loads from L2-hot
//   normed_slice + exact BF16 sigmoid*normed + 4-stream mean + st.cs.u4 store!
// - Grid: dim3(((cur_m + 63) / 64) * (H / 32), 1, 1), Block: dim3(256, 1, 1).
// ----------------------------------------------------------------------------
template <int H, int RANK>
__global__ __launch_bounds__(256, 3) void qwen4_hc_up_mix_bf16_slice_cuda(
    const nv_bfloat16* __restrict__ down_slice,
    const nv_bfloat16* __restrict__ w_up,
    const nv_bfloat16* __restrict__ normed_slice,
    nv_bfloat16* __restrict__ mixed,
    int m_offset,
    int cur_m) {
  constexpr int W = 4 * H;
  constexpr int H_U4 = H >> 3;
  constexpr int BM = 64;
  constexpr int BH = 32;
  constexpr int BK = 32;
  constexpr int K_STEPS = RANK / BK;  // 8 (R=256) or 10 (R=320)
  constexpr int X_U4 = RANK >> 3;     // 32 or 40
  constexpr int num_h_tiles = H / BH; // 64 (H=2048) or 80 (H=2560)

  const int num_m_tiles = (cur_m + BM - 1) / BM;
  const int lin = static_cast<int>(blockIdx.x);
  constexpr int BAND_M = 8;
  const int tiles_per_band = BAND_M * num_h_tiles;
  const int band = lin / tiles_per_band;
  const int in_band = lin - band * tiles_per_band;
  const int band_m0 = band * BAND_M;
  const int band_rows =
      (num_m_tiles - band_m0 < BAND_M) ? (num_m_tiles - band_m0) : BAND_M;
  const int h_tile = in_band / band_rows;
  const int m_tile = band_m0 + (in_band - h_tile * band_rows);
  if (h_tile >= num_h_tiles || m_tile >= num_m_tiles) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 2; // 0..1 (32 M-rows each)
  const int st = warp & 3;  // 0..3 (stream 0..3)
  const int g = lane >> 2;
  const int t = lane & 3;

  const int m0 = m_tile * BM;
  const int h0 = h_tile * BH;

  struct Stage {
    alignas(16) uint4 x[BM][4];   // 4,096 B
    alignas(16) uint4 w[128][4];  // 8,192 B
  };
  union SmemU {
    Stage st[2];                                // 24,576 B (24 KB)
    alignas(16) nv_bfloat16 sig[2][4][32][40];  // 20,480 B (16B-aligned, 0 write conflicts)
  };
  __shared__ SmemU smem_u;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(down_slice);
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_up);

  const int xr = tid >> 2; // 0..63
  const int xk = tid & 3;  // 0..3
  const int lm_x = m0 + xr;
  const bool x_valid = (lm_x < cur_m);
  const uint4* x_ptr_base =
      x_u4 + static_cast<size_t>(x_valid ? lm_x : 0) * X_U4 + xk;
  const int x_swz = xk ^ ((xr >> 1) & 3);

  auto load_stage = [&](int s_idx, int step) {
    ptx_cp_async16_cg_zfill(&smem_u.st[s_idx].x[xr][x_swz],
                            x_ptr_base + step * 4, x_valid);
#pragma unroll
    for (int it = 0; it < 2; ++it) {
      const int idx = it * 256 + tid;
      const int r = idx >> 2; // 0..127
      const int c = idx & 3;  // 0..3
      const int row_g = (r >> 5) * H + h0 + (r & 31);
      ptx_cp_async16_cg(&smem_u.st[s_idx].w[r][c ^ ((r >> 1) & 3)],
                        w_u4 + static_cast<size_t>(row_g) * X_U4 + step * 4 + c);
    }
    ptx_cp_commit();
  };

  float acc[2][4][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j)
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;

  load_stage(0, 0);

  const int ld_a_r = wm * 32 + (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b4_r = (lane & 7) + (lane >> 4) * 8;
  const int ld_b4_c = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
      unsigned int a0[2], a1[2], a2[2], a3[2];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = ld_a_r + i * 16;
        ptx_ldmatrix_x4(a0[i], a1[i], a2[i], a3[i],
                        &smem_u.st[cur].x[r][(kh * 2 + ld_a_c) ^ ((r >> 1) & 3)]);
      }
#pragma unroll
      for (int jp = 0; jp < 2; ++jp) {
        const int j0 = jp * 2;
        const int j1 = j0 + 1;
        const int br = st * 32 + jp * 16 + ld_b4_r;
        unsigned int b00, b01, b10, b11;
        ptx_ldmatrix_x4(b00, b01, b10, b11,
                        &smem_u.st[cur].w[br][(kh * 2 + ld_b4_c) ^ ((br >> 1) & 3)]);
        ptx_mma_m16n8k16_bf16(acc[0][j0][0], acc[0][j0][1], acc[0][j0][2], acc[0][j0][3],
                              a0[0], a1[0], a2[0], a3[0], b00, b01);
        ptx_mma_m16n8k16_bf16(acc[1][j0][0], acc[1][j0][1], acc[1][j0][2], acc[1][j0][3],
                              a0[1], a1[1], a2[1], a3[1], b00, b01);
        ptx_mma_m16n8k16_bf16(acc[0][j1][0], acc[0][j1][1], acc[0][j1][2], acc[0][j1][3],
                              a0[0], a1[0], a2[0], a3[0], b10, b11);
        ptx_mma_m16n8k16_bf16(acc[1][j1][0], acc[1][j1][1], acc[1][j1][2], acc[1][j1][3],
                              a0[1], a1[1], a2[1], a3[1], b10, b11);
      }
    }
    __syncthreads();
  }

  // Stage all 64x32 BF16 sigmoids across both i=0,1 before ONE __syncthreads()!
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int r0 = i * 16 + g;
    const int r1 = r0 + 8;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = j * 8 + 2 * t;
      *reinterpret_cast<__nv_bfloat162*>(&smem_u.sig[wm][st][r0][col]) =
          __halves2bfloat162(
              q4mhc_bf16_sigmoid(__float2bfloat16(acc[i][j][0])),
              q4mhc_bf16_sigmoid(__float2bfloat16(acc[i][j][1])));
      *reinterpret_cast<__nv_bfloat162*>(&smem_u.sig[wm][st][r1][col]) =
          __halves2bfloat162(
              q4mhc_bf16_sigmoid(__float2bfloat16(acc[i][j][2])),
              q4mhc_bf16_sigmoid(__float2bfloat16(acc[i][j][3])));
    }
  }
  __syncthreads();

  // All 8 warps active: 256 threads = 64 rows * 4 uint4s (coalesced 16B L2 loads!)
  const int r_loc = tid >> 2; // 0..63
  const int q4 = tid & 3;     // 0..3
  const int lm = m0 + r_loc;
  if (lm < cur_m) {
    const int r_wm = r_loc >> 5;
    const int r_in = r_loc & 31;
    const uint4* nm_row = reinterpret_cast<const uint4*>(
        normed_slice + static_cast<size_t>(lm) * W + h0);
    float p01[8];
    float p23[8];
    {
      const uint4 sv0 =
          reinterpret_cast<const uint4*>(&smem_u.sig[r_wm][0][r_in][0])[q4];
      const uint4 sv1 =
          reinterpret_cast<const uint4*>(&smem_u.sig[r_wm][1][r_in][0])[q4];
      const uint4 nv0 = nm_row[0 * H_U4 + q4];
      const uint4 nv1 = nm_row[1 * H_U4 + q4];
      const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&sv0);
      const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&sv1);
      const __nv_bfloat162* n0 = reinterpret_cast<const __nv_bfloat162*>(&nv0);
      const __nv_bfloat162* n1 = reinterpret_cast<const __nv_bfloat162*>(&nv1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 sf0 = __bfloat1622float2(s0[k]);
        const float2 nf0 = __bfloat1622float2(n0[k]);
        const float2 sf1 = __bfloat1622float2(s1[k]);
        const float2 nf1 = __bfloat1622float2(n1[k]);
        p01[2 * k] = __bfloat162float(__float2bfloat16(sf0.x * nf0.x)) +
                     __bfloat162float(__float2bfloat16(sf1.x * nf1.x));
        p01[2 * k + 1] = __bfloat162float(__float2bfloat16(sf0.y * nf0.y)) +
                         __bfloat162float(__float2bfloat16(sf1.y * nf1.y));
      }
    }
    {
      const uint4 sv2 =
          reinterpret_cast<const uint4*>(&smem_u.sig[r_wm][2][r_in][0])[q4];
      const uint4 sv3 =
          reinterpret_cast<const uint4*>(&smem_u.sig[r_wm][3][r_in][0])[q4];
      const uint4 nv2 = nm_row[2 * H_U4 + q4];
      const uint4 nv3 = nm_row[3 * H_U4 + q4];
      const __nv_bfloat162* s2 = reinterpret_cast<const __nv_bfloat162*>(&sv2);
      const __nv_bfloat162* s3 = reinterpret_cast<const __nv_bfloat162*>(&sv3);
      const __nv_bfloat162* n2 = reinterpret_cast<const __nv_bfloat162*>(&nv2);
      const __nv_bfloat162* n3 = reinterpret_cast<const __nv_bfloat162*>(&nv3);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 sf2 = __bfloat1622float2(s2[k]);
        const float2 nf2 = __bfloat1622float2(n2[k]);
        const float2 sf3 = __bfloat1622float2(s3[k]);
        const float2 nf3 = __bfloat1622float2(n3[k]);
        p23[2 * k] = __bfloat162float(__float2bfloat16(sf2.x * nf2.x)) +
                     __bfloat162float(__float2bfloat16(sf3.x * nf3.x));
        p23[2 * k + 1] = __bfloat162float(__float2bfloat16(sf2.y * nf2.y)) +
                         __bfloat162float(__float2bfloat16(sf3.y * nf3.y));
      }
    }
    uint4 out_v;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_v);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      op[k] = __floats2bfloat162_rn(
          0.25f * (p01[2 * k] + p23[2 * k]),
          0.25f * (p01[2 * k + 1] + p23[2 * k + 1]));
    }
    ptx_st_cs_u4(
        reinterpret_cast<uint4*>(mixed + static_cast<size_t>(m_offset + lm) * H +
                                 h0) +
            q4,
        out_v);
  }
}
)cuda"
