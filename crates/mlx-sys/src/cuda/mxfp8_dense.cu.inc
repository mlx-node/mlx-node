R"cuda(
// ============================================================================
// CUDA MXFP8 (FP8 E4M3 + UE8M0 group_size=32) Dense Linear & Prefill Kernels
//   Requires ptx_helpers.cu.inc and hy4_fp4_helpers.cu.inc prepended.
//   Dual-target PTX:
//     - Blackwell CUDA 13.2+ (sm_120a/sm_121a): PTX 9.2 cvt.rn.bf16x2.e4m3x2
//     - Ada/Hopper/Blackwell (sm_89+, CUDA 12.1+): PTX 8.1 cvt.rn.f16x2.e4m3x2
//       and cvt.rn.satfinite.e4m3x2.f32
//     - Ampere (sm_80) and older: exact IEEE software decode/encode fallback
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define MXFP8_HAS_HW_BF16_E4M3_CVT 1
#else
#define MXFP8_HAS_HW_BF16_E4M3_CVT 0
#endif

// Exact UE8M0 scale byte -> FP32 (matches MLX / CUTLASS float_ue8m0_t):
//   b == 0   -> 2^-127 (0x00400000u)
//   b == 1..254 -> 2^(b - 127) (b << 23)
//   b == 255 -> quiet NaN (0x7FC00000u)
__device__ __forceinline__ float mxfp8_decode_ue8m0(unsigned int b) {
  const unsigned int e = b & 0xFFu;
  return __uint_as_float(
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23)));
}

__device__ __forceinline__ unsigned int mxfp8_mul_bf16x2_u32(
    unsigned int a, unsigned int b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
  unsigned int out;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
#else
  const float2 fa = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&a));
  const float2 fb = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b));
  const __nv_bfloat162 r = __floats2bfloat162_rn(fa.x * fb.x, fa.y * fb.y);
  return *reinterpret_cast<const unsigned int*>(&r);
#endif
}

__device__ __forceinline__ void mxfp8_prescale_w_bf16(
    unsigned int a_lo[4], unsigned int a_hi[4],
    unsigned int sb0, unsigned int sb1) {
  const unsigned int s0_bf2 = (sb0 << 7u) | (sb0 << 23u);
  const unsigned int s1_bf2 = (sb1 << 7u) | (sb1 << 23u);
  a_lo[0] = mxfp8_mul_bf16x2_u32(a_lo[0], s0_bf2);
  a_lo[1] = mxfp8_mul_bf16x2_u32(a_lo[1], s1_bf2);
  a_lo[2] = mxfp8_mul_bf16x2_u32(a_lo[2], s0_bf2);
  a_lo[3] = mxfp8_mul_bf16x2_u32(a_lo[3], s1_bf2);
  a_hi[0] = mxfp8_mul_bf16x2_u32(a_hi[0], s0_bf2);
  a_hi[1] = mxfp8_mul_bf16x2_u32(a_hi[1], s1_bf2);
  a_hi[2] = mxfp8_mul_bf16x2_u32(a_hi[2], s0_bf2);
  a_hi[3] = mxfp8_mul_bf16x2_u32(a_hi[3], s1_bf2);
}

// Exact 2x signed FP8 E4M3FN -> packed bf16x2 (low byte -> low bf16, high byte -> high bf16).
__device__ __forceinline__ unsigned int mxfp8_e4m3x2_to_bf16x2(unsigned short pair16) {
#if MXFP8_HAS_HW_BF16_E4M3_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return bf2;
#elif HY4_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  return hy4_pack_bf16x2(f.x, f.y);
#else
  const float2 f = hy4_decode_fp8_e4m3x2_unscaled(pair16);
  return hy4_pack_bf16x2(f.x * 256.0f, f.y * 256.0f);
#endif
}

// Exact software round-to-nearest-even non-negative FP32 -> unsigned E4M3 magnitude (0x00..0x7E).
__device__ __forceinline__ unsigned int mxfp8_f32_to_ue4m3_sw(float val) {
  if (!(val > 0.0f)) {
    return 0u;
  }
  if (val >= 448.0f) {
    return 0x7Eu;
  }
  const unsigned int u = __float_as_uint(val);
  const int exp32 = static_cast<int>((u >> 23) & 0xFFu);
  const unsigned int mant32 = u & 0x7FFFFFu;
  int e8 = exp32 - 120;
  if (e8 > 0) {
    unsigned int m3 = mant32 >> 20;
    const unsigned int rem = mant32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
      ++m3;
      if (m3 == 8u) {
        m3 = 0u;
        ++e8;
      }
    }
    const unsigned int res = (static_cast<unsigned int>(e8) << 3) | m3;
    return (res > 0x7Eu) ? 0x7Eu : res;
  }
  int k = __float2int_rn(val * 512.0f);
  if (k < 0) k = 0;
  if (k > 8) k = 8;
  return static_cast<unsigned int>(k);
}

// Pack two floats -> signed FP8 E4M3x2 (low byte = x0, high byte = x1).
// NaNs map to 0.0f and finite clamping to [-448.0f, 448.0f] prevents 0x7F/0xFF NaN bytes.
__device__ __forceinline__ unsigned short mxfp8_pack_f32x2_to_e4m3x2(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if HY4_HAS_HW_FP8_F16_CVT
  // PTX operand order: first src (%2 = a1) -> high byte, second src (%1 = a0) -> low byte.
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = mxfp8_f32_to_ue4m3_sw(fabsf(a0));
  const unsigned int m1 = mxfp8_f32_to_ue4m3_sw(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

__device__ __forceinline__ unsigned int mxfp8_pack_f32x4_to_e4m3x4(
    float x0, float x1, float x2, float x3) {
  const unsigned short lo = mxfp8_pack_f32x2_to_e4m3x2(x0, x1);
  const unsigned short hi = mxfp8_pack_f32x2_to_e4m3x2(x2, x3);
  return static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}

// Exact power-of-2 ceiling UE8M0 scale matching MLX / CUTLASS float_ue8m0_t:
//   target = amax / 448.0f -> ceil to 2^(exp - 127), clamped to exp <= 254.
//   out_inv_scale = 2^(127 - exp) = (exp == 254) ? 0x00400000u : ((254 - exp) << 23).
__device__ __forceinline__ void mxfp8_f32_to_ue8m0_ceil(
    float amax, unsigned int& out_byte, float& out_inv_scale) {
  if (!isfinite(amax) || !(amax > 0.0f)) {
    out_byte = 0u;
    out_inv_scale = 0.0f;
    return;
  }
  const float target = __fdiv_rn(amax, 448.0f);
  const unsigned int u = __float_as_uint(target);
  unsigned int exp = (u >> 23) & 0xFFu;
  const unsigned int mant = u & 0x7FFFFFu;
  if (exp >= 254u) {
    exp = 254u;
  } else if (mant > 0u && !(exp == 0u && mant <= 0x00400000u)) {
    ++exp;
  }
  out_byte = exp;
  out_inv_scale = __uint_as_float(
      (exp == 254u) ? 0x00400000u : ((254u - exp) << 23));
}

__device__ __forceinline__ void mxfp8_unpack8_f2(
    unsigned int u0, unsigned int u1, float2 wf[4]) {
  wf[0] = hy4_fast_e4m3x2_to_f2(static_cast<unsigned short>(u0 & 0xFFFFu));
  wf[1] = hy4_fast_e4m3x2_to_f2(static_cast<unsigned short>(u0 >> 16));
  wf[2] = hy4_fast_e4m3x2_to_f2(static_cast<unsigned short>(u1 & 0xFFFFu));
  wf[3] = hy4_fast_e4m3x2_to_f2(static_cast<unsigned short>(u1 >> 16));
}

__device__ __forceinline__ void mxfp8_dot8_preunpacked(
    const float2 wf[4], const uint4& xv, float& d) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const float2 f0 = __bfloat1622float2(p[0]);
  const float2 f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]);
  const float2 f3 = __bfloat1622float2(p[3]);
  d = fmaf(f0.x, wf[0].x, fmaf(f0.y, wf[0].y, d));
  d = fmaf(f1.x, wf[1].x, fmaf(f1.y, wf[1].y, d));
  d = fmaf(f2.x, wf[2].x, fmaf(f2.y, wf[2].y, d));
  d = fmaf(f3.x, wf[3].x, fmaf(f3.y, wf[3].y, d));
}

template <int M_CAP>
__device__ __forceinline__ void mxfp8_u4_step(
    const uint4& wv,
    float sc,
    const uint4* __restrict__ x_u4,
    size_t x_stride_u4,
    size_t x_off,
    int M,
    float acc[M_CAP]) {
  const uint4* x_col = x_u4 + x_off;
  if constexpr (M_CAP == 1) {
    float2 wf[4];
    float d = 0.0f;
    mxfp8_unpack8_f2(wv.x, wv.y, wf);
    mxfp8_dot8_preunpacked(wf, x_col[0], d);
    mxfp8_unpack8_f2(wv.z, wv.w, wf);
    mxfp8_dot8_preunpacked(wf, x_col[1], d);
    acc[0] = fmaf(sc, d, acc[0]);
  } else {
    float d[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      d[m] = 0.0f;
    }
    float2 wf[4];
    mxfp8_unpack8_f2(wv.x, wv.y, wf);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m < M) {
        mxfp8_dot8_preunpacked(wf, x_col[static_cast<size_t>(m) * x_stride_u4], d[m]);
      }
    }
    mxfp8_unpack8_f2(wv.z, wv.w, wf);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m < M) {
        mxfp8_dot8_preunpacked(wf, x_col[static_cast<size_t>(m) * x_stride_u4 + 1], d[m]);
        acc[m] = fmaf(sc, d[m], acc[m]);
      }
    }
  }
}

__device__ __forceinline__ void mxfp8_unpack_w_g32(
    unsigned int r0_u0, unsigned int r0_u1,
    unsigned int r1_u0, unsigned int r1_u1,
    unsigned int a_lo[4], unsigned int a_hi[4]) {
  a_lo[0] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 & 0xFFFFu));
  a_lo[1] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 & 0xFFFFu));
  a_lo[2] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 >> 16));
  a_lo[3] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 >> 16));

  a_hi[0] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 & 0xFFFFu));
  a_hi[1] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 & 0xFFFFu));
  a_hi[2] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 >> 16));
  a_hi[3] = mxfp8_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 >> 16));
}

template <bool HAS_CLAMP>
__device__ __forceinline__ nv_bfloat16 mxfp8_epilogue(
    float acc, float clamp_scale) {
  if constexpr (!HAS_CLAMP) {
    (void)clamp_scale;
    return __float2bfloat16_rn(acc);
  } else {
    if (!(clamp_scale > 0.0f)) {
      return __float2bfloat16_rn(acc);
    }
    const float v = __bfloat162float(__float2bfloat16_rn(acc));
    if (!(v > 0.0f)) {
      return __float2bfloat16_rn(0.0f);
    }
    const float t = clamp_scale * tanhf(fminf(v / clamp_scale, 20.0f));
    return __float2bfloat16_rn(__fmul_rn(t, t));
  }
}
)cuda"
R"cuda(
// ============================================================================
// 1a. MXFP8 Streaming uint4 1-Warp-Per-Row GEMV (M <= 4, N >= 128, K >= 512)
//     Zero SMEM, zero __syncthreads(), 2x unrolled ld.global.cs.v4.u32.
//     NUM_WARPS=4 for M<=2, NUM_WARPS=8 for M=3..4.
//     Grid: dim3((N + NUM_WARPS - 1) / NUM_WARPS, 1, 1), Block: dim3(32, NUM_WARPS, 1)
// ============================================================================
template <int M_CAP, int NUM_WARPS>
__global__ __launch_bounds__(
    NUM_WARPS * 32,
    (NUM_WARPS == 4) ? ((M_CAP >= 4) ? 6 : 8) : ((M_CAP >= 4) ? 3 : 4)) void mxfp8_few_u4_1warp(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K, float clamp_scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int n = static_cast<int>(blockIdx.x) * NUM_WARPS + warp;
  if (n >= N) {
    return;
  }

  const int num_u4 = K >> 4;
  const int groups = K >> 5;
  const uint4* w_row =
      reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n) * num_u4;
  const unsigned char* s_row = scales + static_cast<size_t>(n) * groups;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  int u = lane;
#pragma unroll 1
  for (; u + 32 < num_u4; u += 64) {
    const uint4 wv0 = ptx_ld_cs_u4(w_row + u);
    const uint4 wv1 = ptx_ld_cs_u4(w_row + u + 32);
    const float sc0 = mxfp8_decode_ue8m0(s_row[u >> 1]);
    mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
    const float sc1 = mxfp8_decode_ue8m0(s_row[(u + 32) >> 1]);
    mxfp8_u4_step<M_CAP>(
        wv1, sc1, x_u4, x_stride_u4, static_cast<size_t>(u + 32) * 2, M, acc);
  }
  if (u < num_u4) {
    const uint4 wv0 = ptx_ld_cs_u4(w_row + u);
    const float sc0 = mxfp8_decode_ue8m0(s_row[u >> 1]);
    mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      const float v = hy4_warp_sum(acc[m]);
      if (lane == 0) {
        out[static_cast<size_t>(m) * N + n] = mxfp8_epilogue<true>(v, clamp_scale);
      }
    }
  }
}

// ============================================================================
// 1b. MXFP8 Streaming uint4 1-Row-Per-CTA GEMV (narrow N<128, K<512, or sm<80)
//     Grid: dim3(N, 1, 1), Block: dim3(32, NUM_WARPS, 1)
// ============================================================================
template <int M_CAP, int NUM_WARPS>
__global__ __launch_bounds__(NUM_WARPS * 32, 4) void mxfp8_few_u4_1row(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K, float clamp_scale) {
  const int n = static_cast<int>(blockIdx.x);
  if (n >= N) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);

  const int num_u4 = K >> 4;
  const int groups = K >> 5;
  const uint4* w_row =
      reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n) * num_u4;
  const unsigned char* s_row = scales + static_cast<size_t>(n) * groups;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  float acc[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc[m] = 0.0f;
  }

  for (int u = warp * 32 + lane; u < num_u4; u += NUM_WARPS * 32) {
    const uint4 wv = ptx_ld_cs_u4(w_row + u);
    const float sc = mxfp8_decode_ue8m0(s_row[u >> 1]);
    mxfp8_u4_step<M_CAP>(wv, sc, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
  }

  __shared__ float smem[NUM_WARPS][M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      const float v = hy4_warp_sum(acc[m]);
      if (lane == 0) {
        smem[warp][m] = v;
      }
    }
  }
  __syncthreads();
  if (warp == 0 && lane < M) {
    float sum = 0.0f;
#pragma unroll
    for (int ww = 0; ww < NUM_WARPS; ++ww) {
      sum += smem[ww][lane];
    }
    out[static_cast<size_t>(lane) * N + n] = mxfp8_epilogue<true>(sum, clamp_scale);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 1c. MXFP8 2-Stage BK=256 cp.async.cg + BF16 Tensor Core MMA (M = 5..32)
//     8 warps (256 thr), 16 output rows/CTA, 8 groups (256 weights) per K-tile,
//     XOR-swizzled SMEM (0 bank conflicts), M_TILES in {1, 2, 3, 4} covering
//     M <= 8, 16, 24, 32 in a single pass, optional deterministic Split-K.
//     Grid: dim3((N + 15) / 16, split_k, 1), Block: dim3(32, 8, 1)
// ============================================================================
template <int M_TILES, bool SPLIT_K, bool HAS_CLAMP>
__global__ __launch_bounds__(256, 2) void mxfp8_few_mma(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    void* __restrict__ out,
    int M, int N, int K, float clamp_scale) {
  const int row0 = static_cast<int>(blockIdx.x) * 16;
  if (row0 >= N) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  const int split_idx = SPLIT_K ? static_cast<int>(blockIdx.y) : 0;
  const int num_splits = SPLIT_K ? static_cast<int>(gridDim.y) : 1;

  const int num_groups = K >> 5;         // K / 32
  const int num_tiles = num_groups >> 3; // full 8-group (256-elem) tiles
  const int tail_groups = num_groups & 7;
  const int tile_start = (num_tiles * split_idx) / num_splits;
  const int tile_end = (num_tiles * (split_idx + 1)) / num_splits;
  const int n_tiles_mine = tile_end - tile_start;

  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;
  const size_t sc_stride_u64 = static_cast<size_t>(K) >> 8;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  const bool sc_aligned8 =
      ((K & 255) == 0) && ((reinterpret_cast<unsigned long long>(scales) & 7u) == 0);

  constexpr int REDUCE_M = (M_TILES == 1) ? 8 : 16;
  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][16][16];             // 8,192 B (XOR swizzled)
      alignas(16) unsigned long long sc[2][16];   // 256 B (8 u8 scales/row)
    } pipe;
    float reduce[8][REDUCE_M][17];
  };
  __shared__ SharedBuf sh;

  const int ld_row = tid >> 4;  // 0..15
  const int ld_col = tid & 15;  // 0..15
  const int ld_swz = ld_col ^ ld_row;
  const int ld_r = (row0 + ld_row < N) ? (row0 + ld_row) : (N - 1);
  const uint4* w_load_ptr =
      reinterpret_cast<const uint4*>(w) + static_cast<size_t>(ld_r) * w_stride_u4 + ld_col;

  const int sc8_r = (row0 + tid < N) ? (row0 + tid) : (N - 1);
  const unsigned long long* sc8_load_ptr =
      reinterpret_cast<const unsigned long long*>(scales) +
      static_cast<size_t>(sc8_r) * sc_stride_u64;

  const int sb_row = (tid >> 3) & 15;
  const int sb_grp = tid & 7;

  const uint4* x_base_u4 = reinterpret_cast<const uint4*>(x) + t;

  float total[M_TILES][4];
#pragma unroll
  for (int mt = 0; mt < M_TILES; ++mt) {
    total[mt][0] = 0.0f;
    total[mt][1] = 0.0f;
    total[mt][2] = 0.0f;
    total[mt][3] = 0.0f;
  }

  const int col_u4 = warp * 2 + (t >> 1);
  const int half_u2 = t & 1;
  const int swz_r0 = col_u4 ^ g;
  const int swz_r1 = col_u4 ^ (g + 8);

  const int stagger = (n_tiles_mine > 1)
      ? ((static_cast<int>(blockIdx.x) >> 2) % n_tiles_mine)
      : 0;
  auto map_tile = [&](int idx) -> int {
    int loc = idx + stagger;
    if (loc >= n_tiles_mine) {
      loc -= n_tiles_mine;
    }
    return tile_start + loc;
  };

  auto issue_stage = [&](int st, int tile_idx) {
    const size_t nt = static_cast<size_t>(tile_idx);
    ptx_cp_async16_cg(&sh.pipe.w[st][ld_row][ld_swz], w_load_ptr + nt * 16);
    if (sc_aligned8) {
      if (tid < 16) {
        ptx_cp_async8_ca(&sh.pipe.sc[st][tid], sc8_load_ptr + nt);
      }
      ptx_cp_commit();
    } else {
      ptx_cp_commit();
      if (tid < 128) {
        const int sb_r = (row0 + sb_row < N) ? (row0 + sb_row) : (N - 1);
        const size_t sb_idx =
            static_cast<size_t>(sb_r) * static_cast<size_t>(num_groups) + nt * 8 + sb_grp;
        reinterpret_cast<unsigned char*>(&sh.pipe.sc[st][sb_row])[sb_grp] = scales[sb_idx];
      }
    }
  };

  if (n_tiles_mine > 0) {
    issue_stage(0, map_tile(0));
    ptx_cp_wait<0>();
    __syncthreads();

    for (int i = 0; i < n_tiles_mine; ++i) {
      const int cur = i & 1;
      const int nxt = cur ^ 1;
      if (i + 1 < n_tiles_mine) {
        issue_stage(nxt, map_tile(i + 1));
      }

      const int tile_idx = map_tile(i);
      const uint2 w0 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][g][swz_r0])[half_u2];
      const uint2 w1 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][g + 8][swz_r1])[half_u2];

      unsigned int a_lo[4], a_hi[4];
      mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

      const unsigned int sb0 =
          reinterpret_cast<const unsigned char*>(&sh.pipe.sc[cur][g])[warp];
      const unsigned int sb1 =
          reinterpret_cast<const unsigned char*>(&sh.pipe.sc[cur][g + 8])[warp];
      const bool in_range = (sb0 >= 10u && sb0 <= 246u && sb1 >= 10u && sb1 <= 246u);

      const size_t x_off = static_cast<size_t>(tile_idx * 8 + warp) * 4;
      if (__all_sync(0xFFFFFFFFu, in_range)) {
        // 0-ULP exact lossless BF16 pre-scaling (E4M3FN exp in [-9, 8] -> normal BF16 for sb in [10, 246]).
        mxfp8_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const bool valid_m = (m_idx < M);
          const uint4 xv = valid_m
              ? x_base_u4[static_cast<size_t>(m_idx) * x_stride_u4 + x_off]
              : make_uint4(0u, 0u, 0u, 0u);
          ptx_mma_m16n8k16_bf16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
        }
      } else {
        const float sc0 = mxfp8_decode_ue8m0(sb0);
        const float sc1 = mxfp8_decode_ue8m0(sb1);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const bool valid_m = (m_idx < M);
          const uint4 xv = valid_m
              ? x_base_u4[static_cast<size_t>(m_idx) * x_stride_u4 + x_off]
              : make_uint4(0u, 0u, 0u, 0u);
          float d0, d1, d2, d3;
          ptx_mma_m16n8k16_bf16_z(
              d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
          total[mt][0] = fmaf(sc0, d0, total[mt][0]);
          total[mt][1] = fmaf(sc0, d1, total[mt][1]);
          total[mt][2] = fmaf(sc1, d2, total[mt][2]);
          total[mt][3] = fmaf(sc1, d3, total[mt][3]);
        }
      }

      if (i + 1 < n_tiles_mine) {
        ptx_cp_wait<0>();
      }
      __syncthreads();
    }
  }

  // Tail groups (1..7 groups when K % 256 != 0) on the last split.
  if (tail_groups > 0 && split_idx == num_splits - 1 && warp < tail_groups) {
    const int grp_idx = num_tiles * 8 + warp;
    const int r0 = (row0 + g < N) ? (row0 + g) : (N - 1);
    const int r1 = (row0 + g + 8 < N) ? (row0 + g + 8) : (N - 1);
    const size_t w_stride_u2 = static_cast<size_t>(K) >> 3;
    const uint2 w0 = reinterpret_cast<const uint2*>(
        w)[static_cast<size_t>(r0) * w_stride_u2 + static_cast<size_t>(grp_idx) * 4 + t];
    const uint2 w1 = reinterpret_cast<const uint2*>(
        w)[static_cast<size_t>(r1) * w_stride_u2 + static_cast<size_t>(grp_idx) * 4 + t];

    unsigned int a_lo[4], a_hi[4];
    mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

    const unsigned int sb0 = scales[static_cast<size_t>(r0) * num_groups + grp_idx];
    const unsigned int sb1 = scales[static_cast<size_t>(r1) * num_groups + grp_idx];
    const bool in_range = (sb0 >= 10u && sb0 <= 246u && sb1 >= 10u && sb1 <= 246u);
    const size_t x_off = static_cast<size_t>(grp_idx) * 4;

    if (__all_sync(0xFFFFFFFFu, in_range)) {
      mxfp8_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_idx = mt * 8 + g;
        const bool valid_m = (m_idx < M);
        const uint4 xv = valid_m
            ? x_base_u4[static_cast<size_t>(m_idx) * x_stride_u4 + x_off]
            : make_uint4(0u, 0u, 0u, 0u);
        ptx_mma_m16n8k16_bf16(
            total[mt][0], total[mt][1], total[mt][2], total[mt][3],
            a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            total[mt][0], total[mt][1], total[mt][2], total[mt][3],
            a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
      }
    } else {
      const float sc0 = mxfp8_decode_ue8m0(sb0);
      const float sc1 = mxfp8_decode_ue8m0(sb1);
#pragma unroll
      for (int mt = 0; mt < M_TILES; ++mt) {
        const int m_idx = mt * 8 + g;
        const bool valid_m = (m_idx < M);
        const uint4 xv = valid_m
            ? x_base_u4[static_cast<size_t>(m_idx) * x_stride_u4 + x_off]
            : make_uint4(0u, 0u, 0u, 0u);
        float d0, d1, d2, d3;
        ptx_mma_m16n8k16_bf16_z(
            d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
        total[mt][0] = fmaf(sc0, d0, total[mt][0]);
        total[mt][1] = fmaf(sc0, d1, total[mt][1]);
        total[mt][2] = fmaf(sc1, d2, total[mt][2]);
        total[mt][3] = fmaf(sc1, d3, total[mt][3]);
      }
    }
  }
  __syncthreads();

#pragma unroll
  for (int mt_base = 0; mt_base < M_TILES; mt_base += 2) {
    if (mt_base > 0) {
      __syncthreads();
    }
    sh.reduce[warp][2 * t][g] = total[mt_base][0];
    sh.reduce[warp][2 * t + 1][g] = total[mt_base][1];
    sh.reduce[warp][2 * t][g + 8] = total[mt_base][2];
    sh.reduce[warp][2 * t + 1][g + 8] = total[mt_base][3];
    if constexpr (M_TILES > 1) {
      if (mt_base + 1 < M_TILES) {
        sh.reduce[warp][8 + 2 * t][g] = total[mt_base + 1][0];
        sh.reduce[warp][8 + 2 * t + 1][g] = total[mt_base + 1][1];
        sh.reduce[warp][8 + 2 * t][g + 8] = total[mt_base + 1][2];
        sh.reduce[warp][8 + 2 * t + 1][g + 8] = total[mt_base + 1][3];
      }
    }
    __syncthreads();

    const int m_base = mt_base * 8;
    const int m_chunk = (M - m_base < 16) ? (M - m_base) : 16;
    for (int idx = tid; idx < m_chunk * 16; idx += 256) {
      const int ml = idx >> 4;
      const int m = m_base + ml;
      const int n_local = idx & 15;
      const int n_col = row0 + n_local;
      if (n_col < N) {
        float sum = 0.0f;
#pragma unroll
        for (int ww = 0; ww < 8; ++ww) {
          sum += sh.reduce[ww][ml][n_local];
        }
        if constexpr (SPLIT_K) {
          reinterpret_cast<float*>(out)[
              (static_cast<size_t>(split_idx) * M + m) * N + n_col] = sum;
        } else {
          reinterpret_cast<nv_bfloat16*>(out)[static_cast<size_t>(m) * N + n_col] =
              mxfp8_epilogue<HAS_CLAMP>(sum, clamp_scale);
        }
      }
    }
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(64, 4) void mxfp8_splitk_reduce_f32_to_bf16(
    const float* __restrict__ partials,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k) {
  const int total = M * N;
  const int tid = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if ((total & 3) == 0) {
    const int total4 = total >> 2;
    if (tid >= total4) {
      return;
    }
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
      const float4 v = p4[static_cast<size_t>(s) * total4 + tid];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(acc.x, acc.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(acc.z, acc.w);
    uint2 pk;
    pk.x = *reinterpret_cast<const unsigned int*>(&b0);
    pk.y = *reinterpret_cast<const unsigned int*>(&b1);
    reinterpret_cast<uint2*>(out)[tid] = pk;
    return;
  }
  if (tid >= total) {
    return;
  }
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    sum += partials[static_cast<size_t>(s) * total + tid];
  }
  out[tid] = __float2bfloat16_rn(sum);
}

extern "C" __global__ __launch_bounds__(64, 4) void mxfp8_splitk_reduce_f32_to_bf16_clamp(
    const float* __restrict__ partials,
    nv_bfloat16* __restrict__ out,
    int M, int N, int split_k, float clamp_scale) {
  const int total = M * N;
  const int tid = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if ((total & 3) == 0) {
    const int total4 = total >> 2;
    if (tid >= total4) {
      return;
    }
    const float4* p4 = reinterpret_cast<const float4*>(partials);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int s = 0; s < split_k; ++s) {
      const float4 v = p4[static_cast<size_t>(s) * total4 + tid];
      acc.x += v.x;
      acc.y += v.y;
      acc.z += v.z;
      acc.w += v.w;
    }
    uint2 pk;
    nv_bfloat16* p = reinterpret_cast<nv_bfloat16*>(&pk);
    p[0] = mxfp8_epilogue<true>(acc.x, clamp_scale);
    p[1] = mxfp8_epilogue<true>(acc.y, clamp_scale);
    p[2] = mxfp8_epilogue<true>(acc.z, clamp_scale);
    p[3] = mxfp8_epilogue<true>(acc.w, clamp_scale);
    reinterpret_cast<uint2*>(out)[tid] = pk;
    return;
  }
  if (tid >= total) {
    return;
  }
  float sum = 0.0f;
  for (int s = 0; s < split_k; ++s) {
    sum += partials[static_cast<size_t>(s) * total + tid];
  }
  out[tid] = mxfp8_epilogue<true>(sum, clamp_scale);
}
)cuda"
R"cuda(
// ============================================================================
// 2a. Fused BF16 -> MXFP8 Activation Quantizer + Direct 128x4 Scale Swizzle
//     Input:  x [M, K] BF16 (K >= 128, K % 128 == 0)
//     Output: x_q [M, K/4] uint32 (packed 4x E4M3 per u32)
//             x_s_swizzled [pad_128(M), K/32] uint8 (128x4 cuBLASLt tiled, 0-padded)
//     Layout matches mlx::core::swizzle_scales (qqmm_utils.cu) bit-for-bit.
//     32-row x 128-col CTAs (4x grid parallelism, 0 SMEM, 0 __syncthreads()).
//     Grid: dim3(K / 128, pad_128(M) / 32, 1), Block: dim3(128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128, 8) void mxfp8_quantize_x_swizzled(
    const nv_bfloat16* __restrict__ x,
    unsigned int* __restrict__ x_q,
    unsigned char* __restrict__ x_s_swizzled,
    int M, int K) {
  const int cb = static_cast<int>(blockIdx.x);
  const int rb32 = static_cast<int>(blockIdx.y);
  const int cbg_cnt = K >> 7;  // K / 128 (= (K / 32) / 4)
  if (cb >= cbg_cnt) {
    return;
  }

  const int rb = rb32 >> 2;    // 128-row macro-tile index
  const int quad = rb32 & 3;   // 32-row quadrant within 128-row tile (0..3)

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int c_in = tid & 3;    // 0..3 (4 consecutive 32-elem groups = 128 cols)
  const int row32 = tid >> 2;  // 0..31
  const int grp_base = lane & ~3;

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  uint4* xq_u4 = reinterpret_cast<uint4*>(x_q);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;   // K / 8
  const size_t xq_stride_u4 = static_cast<size_t>(K) >> 4;  // K / 16

  const int r = rb32 * 32 + row32;
  unsigned int q_s = 0u;

  if (r < M) {
    const uint4* xp = x_u4 + static_cast<size_t>(r) * x_stride_u4 +
        static_cast<size_t>(cb) * 16 + c_in * 4;
    const uint4 raw0 = xp[0];
    const uint4 raw1 = xp[1];
    const uint4 raw2 = xp[2];
    const uint4 raw3 = xp[3];

    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw2);
    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&raw3);

    const float2 f0  = __bfloat1622float2(p0[0]);
    const float2 f1  = __bfloat1622float2(p0[1]);
    const float2 f2  = __bfloat1622float2(p0[2]);
    const float2 f3  = __bfloat1622float2(p0[3]);
    const float2 f4  = __bfloat1622float2(p1[0]);
    const float2 f5  = __bfloat1622float2(p1[1]);
    const float2 f6  = __bfloat1622float2(p1[2]);
    const float2 f7  = __bfloat1622float2(p1[3]);
    const float2 f8  = __bfloat1622float2(p2[0]);
    const float2 f9  = __bfloat1622float2(p2[1]);
    const float2 f10 = __bfloat1622float2(p2[2]);
    const float2 f11 = __bfloat1622float2(p2[3]);
    const float2 f12 = __bfloat1622float2(p3[0]);
    const float2 f13 = __bfloat1622float2(p3[1]);
    const float2 f14 = __bfloat1622float2(p3[2]);
    const float2 f15 = __bfloat1622float2(p3[3]);

    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f8.x), fabsf(f8.y)), fmaxf(fabsf(f9.x), fabsf(f9.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f10.x), fabsf(f10.y)), fmaxf(fabsf(f11.x), fabsf(f11.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f12.x), fabsf(f12.y)), fmaxf(fabsf(f13.x), fabsf(f13.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f14.x), fabsf(f14.y)), fmaxf(fabsf(f15.x), fabsf(f15.y))));

    float inv = 0.0f;
    mxfp8_f32_to_ue8m0_ceil(amax, q_s, inv);

    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
    if (inv > 0.0f) {
      out0.x = mxfp8_pack_f32x4_to_e4m3x4(f0.x * inv, f0.y * inv, f1.x * inv, f1.y * inv);
      out0.y = mxfp8_pack_f32x4_to_e4m3x4(f2.x * inv, f2.y * inv, f3.x * inv, f3.y * inv);
      out0.z = mxfp8_pack_f32x4_to_e4m3x4(f4.x * inv, f4.y * inv, f5.x * inv, f5.y * inv);
      out0.w = mxfp8_pack_f32x4_to_e4m3x4(f6.x * inv, f6.y * inv, f7.x * inv, f7.y * inv);
      out1.x = mxfp8_pack_f32x4_to_e4m3x4(f8.x * inv, f8.y * inv, f9.x * inv, f9.y * inv);
      out1.y = mxfp8_pack_f32x4_to_e4m3x4(f10.x * inv, f10.y * inv, f11.x * inv, f11.y * inv);
      out1.z = mxfp8_pack_f32x4_to_e4m3x4(f12.x * inv, f12.y * inv, f13.x * inv, f13.y * inv);
      out1.w = mxfp8_pack_f32x4_to_e4m3x4(f14.x * inv, f14.y * inv, f15.x * inv, f15.y * inv);
    }
    uint4* xqp = xq_u4 + static_cast<size_t>(r) * xq_stride_u4 +
        static_cast<size_t>(cb) * 8 + c_in * 2;
    xqp[0] = out0;
    xqp[1] = out1;
  }

  const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, grp_base + 0);
  const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, grp_base + 1);
  const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, grp_base + 2);
  const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, grp_base + 3);
  if (c_in == 0) {
    reinterpret_cast<unsigned int*>(x_s_swizzled)[
        (static_cast<size_t>(rb) * cbg_cnt + cb) * 128 + row32 * 4 + quad] =
        s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2b. Exact BF16-Activation x MXFP8-Weight Prefill GEMM (BM=64, BN=128, BK=64)
//     8 warps (256 thr), 2-stage double-buffered cp.async.cg/ca, 0 bank conflicts,
//     arbitrary M >= 1, N >= 1, K >= 32 (K % 32 == 0).
//     SMEM: 33.28 KB (w: 16 KB + x: 16 KB + sc: 512 B).
//     Grid: dim3(ceil(M / 64) * ceil(N / 128), 1, 1), Block: dim3(32, 8, 1)
// ============================================================================
template <bool HAS_CLAMP>
__global__ __launch_bounds__(256, 2) void mxfp8_prefill_bf16_bm64(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K, float clamp_scale) {
  constexpr int BM = 64;
  constexpr int BN = 128;

  const int num_m_tiles = (M + BM - 1) / BM;
  const int num_n_tiles = (N + BN - 1) / BN;
  constexpr int BAND_M = 4;
  const int lin = static_cast<int>(blockIdx.x);
  const int tiles_per_band = BAND_M * num_n_tiles;
  const int band = lin / tiles_per_band;
  const int in_band = lin - band * tiles_per_band;
  const int band_m0 = band * BAND_M;
  const int band_rows = min(BAND_M, num_m_tiles - band_m0);
  const int n_tile = in_band / band_rows;
  const int m_tile = band_m0 + (in_band - n_tile * band_rows);
  if (n_tile >= num_n_tiles || m_tile >= num_m_tiles) {
    return;
  }

  const int m0 = m_tile * BM;
  const int n0 = n_tile * BN;
  const int cnt = min(BM, M - m0);
  if (cnt <= 0) {
    return;
  }

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][BN][4];           // 16,384 B (4 u4s = 64 E4M3 / row)
      alignas(16) uint4 x[2][BM][8];           // 16,384 B (8 u4s = 64 BF16 / row)
      alignas(16) unsigned char sc[2][BN][2];  // 512 B (2 UE8M0 / row)
    } pipe;
    alignas(16) nv_bfloat16 s_out[8][16][16];  // 4,096 B
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;  // full 64-elem steps
  const bool has_tail32 = ((K & 63) != 0);
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;  // K / 16
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;  // K / 8
  const size_t sc_stride = static_cast<size_t>(K) >> 5;    // K / 32

  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 256 + tid;
      const int r = idx >> 2;  // 0..127
      const int c = idx & 3;   // 0..3
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c ^ (r & 2)];
      if (gn < N) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 256) {
      const int r = idx >> 3;
      const int c = idx & 7;
      const int gm = m0 + r;
      uint4* dst = &sh.pipe.x[st][r][c ^ ((r & 1) << 2)];
      if (gm < M) {
        ptx_cp_async16_ca(
            dst, x_u4 + static_cast<size_t>(gm) * x_stride_u4 + static_cast<size_t>(step) * 8 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx_cp_commit();
    {
      const int sc_r = tid >> 1;  // 0..127
      const int sc_c = tid & 1;   // 0..1
      const int gn = n0 + sc_r;
      sh.pipe.sc[st][sc_r][sc_c] = (gn < N)
          ? scales[static_cast<size_t>(gn) * sc_stride + static_cast<size_t>(step) * 2 + sc_c]
          : 127u;
    }
  };

  float tot[8][4];
#pragma unroll
  for (int ms = 0; ms < 8; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

  if (k_steps > 0) {
    load_stage(0, 0);
  }

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = r0 & 2;
  const int sw1 = r1 & 2;
  const int half_u2 = t & 1;

#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int cur = step & 1;
    const int nxt = step + 1;
    ptx_cp_wait<0>();
    __syncthreads();
    if (nxt < k_steps) {
      load_stage(nxt & 1, nxt);
    }

#pragma unroll
    for (int grp = 0; grp < 2; ++grp) {
      const int wc = grp * 2 + (t >> 1);
      const uint2 w0 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][r0][wc ^ sw0])[half_u2];
      const uint2 w1 =
          reinterpret_cast<const uint2*>(&sh.pipe.w[cur][r1][wc ^ sw1])[half_u2];

      unsigned int a_lo[4], a_hi[4];
      mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

      const unsigned int sb0 = sh.pipe.sc[cur][r0][grp];
      const unsigned int sb1 = sh.pipe.sc[cur][r1][grp];
      const bool in_range = (sb0 >= 10u && sb0 <= 246u && sb1 >= 10u && sb1 <= 246u);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);

      if (__all_sync(0xFFFFFFFFu, in_range)) {
        mxfp8_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
          if (ms < n_slices) {
            const uint4 xv = sh.pipe.x[cur][ms * 8 + g][x_col];
            ptx_mma_m16n8k16_bf16(
                tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(
                tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
                a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
          }
        }
      } else {
        const float sc0 = mxfp8_decode_ue8m0(sb0);
        const float sc1 = mxfp8_decode_ue8m0(sb1);
#pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
          if (ms < n_slices) {
            const uint4 xv = sh.pipe.x[cur][ms * 8 + g][x_col];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(
                d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(
                d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
            tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
            tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
            tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
            tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
          }
        }
      }
    }
  }

  // Handle optional 32-element tail when K % 64 == 32.
  if (has_tail32) {
    const int grp_global = k_steps * 2;
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const size_t w_stride_u2 = static_cast<size_t>(K) >> 3;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(w);
    const uint2 w0 = (gn0 < N)
        ? w_u2[static_cast<size_t>(gn0) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);
    const uint2 w1 = (gn1 < N)
        ? w_u2[static_cast<size_t>(gn1) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);

    unsigned int a_lo[4], a_hi[4];
    mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);

    const unsigned int sb0 = (gn0 < N)
        ? scales[static_cast<size_t>(gn0) * sc_stride + grp_global]
        : 127u;
    const unsigned int sb1 = (gn1 < N)
        ? scales[static_cast<size_t>(gn1) * sc_stride + grp_global]
        : 127u;
    const bool in_range = (sb0 >= 10u && sb0 <= 246u && sb1 >= 10u && sb1 <= 246u);
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;

    if (__all_sync(0xFFFFFFFFu, in_range)) {
      mxfp8_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
      for (int ms = 0; ms < 8; ++ms) {
        if (ms < n_slices) {
          const int gm = m0 + ms * 8 + g;
          const uint4 xv = (gm < M)
              ? x_u4[static_cast<size_t>(gm) * x_stride_u4 + x_off]
              : make_uint4(0u, 0u, 0u, 0u);
          ptx_mma_m16n8k16_bf16(
              tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
              a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
              a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
        }
      }
    } else {
      const float sc0 = (gn0 < N) ? mxfp8_decode_ue8m0(sb0) : 0.0f;
      const float sc1 = (gn1 < N) ? mxfp8_decode_ue8m0(sb1) : 0.0f;
#pragma unroll
      for (int ms = 0; ms < 8; ++ms) {
        if (ms < n_slices) {
          const int gm = m0 + ms * 8 + g;
          const uint4 xv = (gm < M)
              ? x_u4[static_cast<size_t>(gm) * x_stride_u4 + x_off]
              : make_uint4(0u, 0u, 0u, 0u);
          float d0, d1, d2, d3;
          ptx_mma_m16n8k16_bf16_z(
              d0, d1, d2, d3, a_lo[0], a_lo[1], a_lo[2], a_lo[3], xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              d0, d1, d2, d3, a_hi[0], a_hi[1], a_hi[2], a_hi[3], xv.z, xv.w);
          tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
          tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
          tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
          tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
        }
      }
    }
  }
  __syncthreads();

  const int w_col0 = n0 + warp * 16;
  const bool full_n16 = (w_col0 + 16 <= N) && ((N & 7) == 0);
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = mxfp8_epilogue<HAS_CLAMP>(tot[s0][0], clamp_scale);
      sh.s_out[warp][2 * t + 1][g]     = mxfp8_epilogue<HAS_CLAMP>(tot[s0][1], clamp_scale);
      sh.s_out[warp][2 * t][g + 8]     = mxfp8_epilogue<HAS_CLAMP>(tot[s0][2], clamp_scale);
      sh.s_out[warp][2 * t + 1][g + 8] = mxfp8_epilogue<HAS_CLAMP>(tot[s0][3], clamp_scale);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = mxfp8_epilogue<HAS_CLAMP>(tot[s1][0], clamp_scale);
        sh.s_out[warp][8 + 2 * t + 1][g]     = mxfp8_epilogue<HAS_CLAMP>(tot[s1][1], clamp_scale);
        sh.s_out[warp][8 + 2 * t][g + 8]     = mxfp8_epilogue<HAS_CLAMP>(tot[s1][2], clamp_scale);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = mxfp8_epilogue<HAS_CLAMP>(tot[s1][3], clamp_scale);
      }
      __syncwarp();
      if (full_n16) {
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          *(reinterpret_cast<uint4*>(out + static_cast<size_t>(m0 + r_loc) * N + w_col0) + half) =
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half];
        }
      } else {
        for (int i = lane; i < 256; i += 32) {
          const int r_in = i >> 4;
          const int c_in = i & 15;
          const int r_loc = pass * 16 + r_in;
          const int gn = w_col0 + c_in;
          if (r_loc < cnt && gn < N) {
            out[static_cast<size_t>(m0 + r_loc) * N + gn] = sh.s_out[warp][r_in][c_in];
          }
        }
      }
      __syncwarp();
    }
  }
}
)cuda"
