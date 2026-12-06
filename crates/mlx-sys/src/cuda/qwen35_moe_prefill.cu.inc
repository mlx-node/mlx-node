R"cuda(
// ============================================================================
// Qwen3.5 MoE Grouped Tensor Core + Decode GEMV CUDA Kernels
// Target: NVIDIA RTX Spark N1X / DGX Spark GB10 (sm_121a, 48 SMs, 24 MB L2)
//         and sm_80+ GPUs (pure self-contained NVRTC CUDA, zero CuTe headers).
//
// Formats:
//   0  = Q4_K  RowMajor (4b/g32/sr8, u32 [E,N,K/8],  u8 [E,N,K/16], f16 [E,N,K/128])
//   1  = Q5_K  RowMajor (5b/g32/sr8, u32 [E,N,5K/32], u8 [E,N,K/16], f16 [E,N,K/128])
//   2  = Q6_K  RowMajor (6b/g16/sr16,u32 [E,N,6K/32], i8 [E,N,K/16], f16 [E,N,K/256])
//   32 = NVFP4 RowMajor (4b/g16,     u32 [E,N,K/8],  u8 [E,N,K/16], optional f32 outer)
//
// Requires ptx_helpers.cu.inc prepended.
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define Q35_HAS_HW_MMA_FP4 1
#else
#define Q35_HAS_HW_MMA_FP4 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define Q35_HAS_HW_FP4_CVT 1
#else
#define Q35_HAS_HW_FP4_CVT 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define Q35_HAS_HW_FP4_ENCODE 1
#else
#define Q35_HAS_HW_FP4_ENCODE 0
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define Q35_HAS_HW_FP8_F16_CVT 1
#else
#define Q35_HAS_HW_FP8_F16_CVT 0
#endif

__device__ __forceinline__ float q35_silu(float x) {
  return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35_sigmoid(float x) {
  return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float q35_warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float q35_warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ void q35_mma_m16n8k16_s8_z(
    unsigned int a0, unsigned int a1, unsigned int b,
    int& d0, int& d1, int& d2, int& d3) {
  int z = 0;
  asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %7, %7, %7};"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(b), "r"(z));
}

__device__ __forceinline__ void q35_mma_fp4(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
#if Q35_HAS_HW_MMA_FP4
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
      : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
        "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
#else
  (void)d0; (void)d1; (void)d2; (void)d3;
  (void)a0; (void)a1; (void)a2; (void)a3;
  (void)b0; (void)b1; (void)sa; (void)sb;
  __trap();
#endif
}

__device__ __forceinline__ int q35_min_dot8(const uint4& sc, const uint4& qsu4) {
  const short* q = reinterpret_cast<const short*>(&qsu4);
  int sum = static_cast<int>(q[0]) * static_cast<int>((sc.x >> 8) & 0xffu) +
      static_cast<int>(q[1]) * static_cast<int>(sc.x >> 24);
  sum += static_cast<int>(q[2]) * static_cast<int>((sc.y >> 8) & 0xffu) +
      static_cast<int>(q[3]) * static_cast<int>(sc.y >> 24);
  sum += static_cast<int>(q[4]) * static_cast<int>((sc.z >> 8) & 0xffu) +
      static_cast<int>(q[5]) * static_cast<int>(sc.z >> 24);
  sum += static_cast<int>(q[6]) * static_cast<int>((sc.w >> 8) & 0xffu) +
      static_cast<int>(q[7]) * static_cast<int>(sc.w >> 24);
  return sum;
}

template <int mode>
__device__ __forceinline__ unsigned int q35_unpack4_kq(unsigned int u) {
  if constexpr (mode == 0) {
    return (u & 0x0000000fu) | ((u & 0x000000f0u) << 4) |
        ((u & 0x00000f00u) << 8) | ((u & 0x0000f000u) << 12);
  } else if constexpr (mode == 1) {
    return (u & 0x0000001fu) | ((u & 0x000003e0u) << 3) |
        ((u & 0x00007c00u) << 6) | ((u & 0x000f8000u) << 9);
  } else {
    // Q6_K: 4 x 6-bit unsigned codes -> 4 signed int8s (code - 32).
    const unsigned int v = (u & 0x0000003fu) | ((u & 0x00000fc0u) << 2) |
        ((u & 0x0003f000u) << 4) | ((u & 0x00fc0000u) << 6);
    return ((v | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
  }
}

template <int mode>
__device__ __forceinline__ void q35_load_pair_kq(
    const unsigned int* seg, int t, unsigned int& out0, unsigned int& out1) {
  if constexpr (mode == 0) {
    const unsigned short* seg16 = reinterpret_cast<const unsigned short*>(seg);
    out0 = q35_unpack4_kq<0>(seg16[t]);
    out1 = q35_unpack4_kq<0>(seg16[4 + t]);
  } else {
    const int bit0 = t * 20;
    const int w0 = bit0 >> 5;
    const int sh0 = bit0 & 31;
    unsigned int u0 = seg[w0];
    if (sh0 > 12) u0 = __funnelshift_r(u0, seg[w0 + 1], sh0);
    else u0 >>= sh0;

    const int bit1 = 80 + t * 20;
    const int w1 = bit1 >> 5;
    const int sh1 = bit1 & 31;
    unsigned int u1 = seg[w1];
    if (sh1 > 12) u1 = __funnelshift_r(u1, seg[w1 + 1], sh1);
    else u1 >>= sh1;

    out0 = q35_unpack4_kq<1>(u0);
    out1 = q35_unpack4_kq<1>(u1);
  }
}

__device__ __forceinline__ unsigned int q35_load_k16_q6k(
    const unsigned int* seg, int kh, int t) {
  const int bit = kh * 96 + t * 24;
  const int wi = bit >> 5;
  const int sh = bit & 31;
  unsigned int u = seg[wi];
  if (sh > 8) u = __funnelshift_r(u, seg[wi + 1], sh);
  else u >>= sh;
  return q35_unpack4_kq<2>(u);
}

__device__ __forceinline__ float2 q35_decode_fp8_e4m3x2_unscaled(unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 = (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 = (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 q35_fast_e4m3x2_to_f2(unsigned short pair16) {
#if Q35_HAS_HW_FP4_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif Q35_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = q35_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ float q35_fast_e4m3_to_f(unsigned int byte8) {
  return q35_fast_e4m3x2_to_f2(static_cast<unsigned short>(byte8 & 0xFFu)).x;
}

__device__ __forceinline__ unsigned int q35_e2m1_to_bf16(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int q35_e2m1x2_to_bf16x2(unsigned int byte8) {
  return q35_e2m1_to_bf16(byte8 & 0xFu) | (q35_e2m1_to_bf16((byte8 >> 4) & 0xFu) << 16);
}

__device__ __forceinline__ unsigned int q35_fast_e2m1x2_to_bf16x2(unsigned int byte8) {
#if Q35_HAS_HW_FP4_CVT
  unsigned int out;
  unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#else
  return q35_e2m1x2_to_bf16x2(byte8);
#endif
}

__device__ __forceinline__ unsigned int q35_f32_to_ue4m3_rn(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
#if Q35_HAS_HW_FP8_F16_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(packed) : "f"(x));
  unsigned int b = static_cast<unsigned int>(packed & 0x7Fu);
  return (b > 0x7Eu) ? 0x7Eu : b;
#else
  const unsigned int u = __float_as_uint(x);
  const int exp32 = static_cast<int>((u >> 23) & 0xFFu);
  const unsigned int mant32 = u & 0x7FFFFFu;
  int e8 = exp32 - 120;
  if (e8 > 0) {
    unsigned int m3 = mant32 >> 20;
    const unsigned int rem = mant32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) {
      ++m3;
      if (m3 == 8u) { m3 = 0u; ++e8; }
    }
    const unsigned int res = (static_cast<unsigned int>(e8) << 3) | m3;
    return (res > 0x7Eu) ? 0x7Eu : res;
  }
  int k = __float2int_rn(x * 512.0f);
  if (k < 0) k = 0;
  if (k > 8) k = 8;
  return static_cast<unsigned int>(k);
#endif
}

__device__ __forceinline__ unsigned int q35_f32_to_e2m1_sw(float x) {
  const unsigned int sign = (__float_as_uint(x) >> 28) & 8u;
  const float a = fabsf(x);
  unsigned int code;
  if (a <= 0.25f) code = 0u;
  else if (a < 0.75f) code = 1u;
  else if (a <= 1.25f) code = 2u;
  else if (a < 1.75f) code = 3u;
  else if (a <= 2.5f) code = 4u;
  else if (a < 3.5f) code = 5u;
  else if (a <= 5.0f) code = 6u;
  else code = 7u;
  return sign | code;
}

__device__ __forceinline__ unsigned short q35_pack_f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3) {
#if Q35_HAS_HW_FP4_ENCODE
  unsigned short out;
  asm("{ .reg .b8 q0, q1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q0, %2, %1;\n"
      "  cvt.rn.satfinite.e2m1x2.f32 q1, %4, %3;\n"
      "  mov.b16 %0, {q0, q1}; }\n"
      : "=h"(out)
      : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
  return out;
#else
  return static_cast<unsigned short>(
      q35_f32_to_e2m1_sw(v0) | (q35_f32_to_e2m1_sw(v1) << 4) |
      (q35_f32_to_e2m1_sw(v2) << 8) | (q35_f32_to_e2m1_sw(v3) << 12));
#endif
}

__device__ __forceinline__ float q35_load_outer(
    const float* __restrict__ outer, int outer_len, int expert) {
  if (!outer || outer_len <= 0) return 1.0f;
  return outer[outer_len == 1 ? 0 : expert];
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 1. Qwen3.5 Router Top-K (RoutingMode::Qwen35: FP32 softmax -> opt BF16 round -> top-K -> opt renorm)
//    Tie-breaking: larger expert ID wins (matches MLX argpartition(-top_k)).
//    Supports 1 <= E <= 512, 1 <= top_k <= 16 (top_k <= E), BF16 or FP32 logits.
//    Grid: dim3(M, 1, 1), Block: dim3(512, 1, 1).
// ---------------------------------------------------------------------------
template <bool PREFER_LOWER_ID>
__device__ __forceinline__ unsigned long long q35r_pack_key(float val, unsigned int id) {
  if (val == 0.0f) val = 0.0f;
  const unsigned int u = __float_as_uint(val);
  const unsigned int ord = u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
  const unsigned long long id_bits = PREFER_LOWER_ID
      ? (0xFFFFFFFFULL - static_cast<unsigned long long>(id))
      : (static_cast<unsigned long long>(id) + 1ULL);
  return (static_cast<unsigned long long>(ord) << 32) | id_bits;
}

__device__ __forceinline__ unsigned long long q35r_min_u64(
    unsigned long long a, unsigned long long b) {
  return (a < b) ? a : b;
}

__device__ __forceinline__ unsigned long long q35r_max_u64(
    unsigned long long a, unsigned long long b) {
  return (a > b) ? a : b;
}

__device__ __forceinline__ void q35r_bitonic_sort32_u64(
    unsigned long long& key, unsigned int lane) {
#pragma unroll
  for (unsigned int size = 2u; size <= 32u; size <<= 1u) {
    const bool dir_asc = (size < 32u) && ((lane & size) != 0u);
#pragma unroll
    for (unsigned int stride = size >> 1u; stride >= 1u; stride >>= 1u) {
      const unsigned long long ok = __shfl_xor_sync(0xFFFFFFFFu, key, stride);
      const bool want_min = (((lane & stride) != 0u) != dir_asc);
      key = want_min ? q35r_min_u64(key, ok) : q35r_max_u64(key, ok);
    }
  }
}

__device__ __forceinline__ void q35r_bitonic_merge16_u64(
    unsigned long long& key, unsigned int h_lane) {
#pragma unroll
  for (unsigned int s = 8u; s >= 1u; s >>= 1u) {
    const unsigned long long ok = __shfl_xor_sync(0xFFFFFFFFu, key, s);
    key = ((h_lane & s) != 0u) ? q35r_min_u64(key, ok) : q35r_max_u64(key, ok);
  }
}

template <bool INPUT_BF16, bool ROUND_BF16, bool PREFER_LOWER_ID = false>
__global__ __launch_bounds__(512, 2) void q35_moe_router_topk_cuda(
    const void* __restrict__ router_logits,
    int* __restrict__ expert_ids,
    float* __restrict__ expert_weights,
    int M, int E, int top_k, int norm_topk) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const float neg_inf = -__int_as_float(0x7F800000);

  __shared__ float s_prob[512];
  __shared__ float s_wred[16];
  __shared__ float s_block_max;
  __shared__ float s_block_sum;
  __shared__ unsigned long long s_k[256];
  __shared__ unsigned long long s_k2[128];

  float v = neg_inf;
  if (tid < E) {
    const size_t idx = static_cast<size_t>(m) * E + tid;
    if constexpr (INPUT_BF16) {
      v = __bfloat162float(reinterpret_cast<const nv_bfloat16*>(router_logits)[idx]);
    } else {
      v = reinterpret_cast<const float*>(router_logits)[idx];
    }
  }

  float wm = q35_warp_max(v);
  if (lane == 0) s_wred[warp] = wm;
  __syncthreads();
  if (warp == 0) {
    float bm = (lane < 16) ? s_wred[lane] : neg_inf;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      bm = fmaxf(bm, __shfl_xor_sync(0xFFFFFFFFu, bm, off));
    }
    if (lane == 0) s_block_max = bm;
  }
  __syncthreads();
  const float max_v = s_block_max;

  const float ex = (tid < E) ? expf(v - max_v) : 0.0f;
  float ws = q35_warp_sum(ex);
  if (lane == 0) s_wred[warp] = ws;
  __syncthreads();
  if (warp == 0) {
    float bs = (lane < 16) ? s_wred[lane] : 0.0f;
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      bs += __shfl_xor_sync(0xFFFFFFFFu, bs, off);
    }
    if (lane == 0) s_block_sum = bs;
  }
  __syncthreads();
  const float sum_e = s_block_sum;

  float prob = 0.0f;
  unsigned long long key = 0ULL;
  if (tid < E) {
    prob = (sum_e > 0.0f) ? (ex / sum_e) : 0.0f;
    if constexpr (ROUND_BF16) {
      prob = __bfloat162float(__float2bfloat16_rn(prob));
    }
    s_prob[tid] = prob;
    const float sel = isnan(prob) ? neg_inf : prob;
    key = q35r_pack_key<PREFER_LOWER_ID>(sel, static_cast<unsigned int>(tid));
  }

  q35r_bitonic_sort32_u64(key, static_cast<unsigned int>(lane));
  if (lane < 16) s_k[warp * 16 + lane] = key;
  __syncthreads();

  if (tid < 128) {
    const int hw = tid >> 4;
    const unsigned int hl = static_cast<unsigned int>(tid & 15);
    unsigned long long mk = q35r_max_u64(
        s_k[(hw * 2) * 16 + hl], s_k[(hw * 2 + 1) * 16 + (15u - hl)]);
    q35r_bitonic_merge16_u64(mk, hl);
    s_k2[hw * 16 + hl] = mk;
  }
  __syncthreads();

  if (tid < 64) {
    const int hw = tid >> 4;
    const unsigned int hl = static_cast<unsigned int>(tid & 15);
    unsigned long long mk = q35r_max_u64(
        s_k2[(hw * 2) * 16 + hl], s_k2[(hw * 2 + 1) * 16 + (15u - hl)]);
    q35r_bitonic_merge16_u64(mk, hl);
    s_k[hw * 16 + hl] = mk;
  }
  __syncthreads();

  if (warp == 0) {
    const int hw = lane >> 4;
    const unsigned int hl = static_cast<unsigned int>(lane & 15);
    const unsigned int rev = 15u - hl;
    unsigned long long mk = q35r_max_u64(
        s_k[(hw * 2) * 16 + hl], s_k[(hw * 2 + 1) * 16 + rev]);
    q35r_bitonic_merge16_u64(mk, hl);

    const unsigned long long bk =
        __shfl_sync(0xFFFFFFFFu, mk, static_cast<int>(16u + rev));
    unsigned long long fk = q35r_max_u64(mk, bk);
    q35r_bitonic_merge16_u64(fk, hl);

    const unsigned long long lo = fk & 0xFFFFFFFFULL;
    const int eid = (lane < top_k && fk != 0ULL)
        ? static_cast<int>(PREFER_LOWER_ID ? (0xFFFFFFFFULL - lo) : (lo - 1ULL))
        : -1;
    float w = (eid >= 0 && eid < E) ? s_prob[eid] : 0.0f;

    if (norm_topk) {
      float sum_k = w;
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        sum_k += __shfl_xor_sync(0xFFFFFFFFu, sum_k, off);
      }
      if constexpr (ROUND_BF16) {
        sum_k = __bfloat162float(__float2bfloat16_rn(sum_k));
      }
      w = (sum_k > 0.0f) ? (w / sum_k) : 0.0f;
      if constexpr (ROUND_BF16) {
        w = __bfloat162float(__float2bfloat16_rn(w));
      }
    }

    if (lane < top_k) {
      const size_t out_off = static_cast<size_t>(m) * top_k + lane;
      expert_ids[out_off] = eid;
      expert_weights[out_off] = w;
    }
  }
}

// ---------------------------------------------------------------------------
// 2. 2-Bucket LPT Route Sort (Hot cnt > 32 @ BM=64 first, Cold cnt <= 32 @ BM=32)
//    Emits num_tiles[0] = total_tiles, num_tiles[1] = num_hot_tiles.
//    Grid: 1, Block: 512 (1 <= E <= 512).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512) void q35_moe_route_sort_v2(
    const int* __restrict__ expert_ids,
    int* __restrict__ sorted_pairs,
    int* __restrict__ inv_perm,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_begin,
    int* __restrict__ tile_end,
    int* __restrict__ num_tiles,
    int P, int E) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;

  __shared__ int s_cnt[512];
  __shared__ int s_cursor[512];
  __shared__ int s_warp_c[16];
  __shared__ int s_warp_th[16];
  __shared__ int s_warp_tc[16];
  __shared__ int s_tot_hot;

  s_cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += 512) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  const int c = (tid < E) ? s_cnt[tid] : 0;
  const bool is_hot = (c > 32);
  const int nt_h = (c > 0 && is_hot) ? ((c + 63) >> 6) : 0;
  const int nt_c = (c > 0 && !is_hot) ? 1 : 0;

  int scan_c = c, scan_th = nt_h, scan_tc = nt_c;
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) {
    const int nc = __shfl_up_sync(0xFFFFFFFFu, scan_c, off);
    const int nh = __shfl_up_sync(0xFFFFFFFFu, scan_th, off);
    const int n_c = __shfl_up_sync(0xFFFFFFFFu, scan_tc, off);
    if (lane >= off) { scan_c += nc; scan_th += nh; scan_tc += n_c; }
  }
  if (lane == 31) {
    s_warp_c[warp] = scan_c;
    s_warp_th[warp] = scan_th;
    s_warp_tc[warp] = scan_tc;
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 16) ? s_warp_c[lane] : 0;
    int wh = (lane < 16) ? s_warp_th[lane] : 0;
    int w_c = (lane < 16) ? s_warp_tc[lane] : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) {
      const int nc = __shfl_up_sync(0xFFFFFFFFu, wc, off);
      const int nh = __shfl_up_sync(0xFFFFFFFFu, wh, off);
      const int n_c = __shfl_up_sync(0xFFFFFFFFu, w_c, off);
      if (lane >= off) { wc += nc; wh += nh; w_c += n_c; }
    }
    if (lane == 15) {
      s_tot_hot = wh;
      num_tiles[0] = wh + w_c;
      num_tiles[1] = wh;
    }
    if (lane < 16) {
      s_warp_c[lane] = wc - s_warp_c[lane];
      s_warp_th[lane] = wh - s_warp_th[lane];
      s_warp_tc[lane] = w_c - s_warp_tc[lane];
    }
  }
  __syncthreads();

  const int row_start = s_warp_c[warp] + (scan_c - c);
  s_cursor[tid] = row_start;
  if (tid < E && c > 0) {
    if (is_hot) {
      const int ts = s_warp_th[warp] + (scan_th - nt_h);
      for (int k = 0; k < nt_h; ++k) {
        const int b = row_start + k * 64;
        const int en = (b + 64 < row_start + c) ? (b + 64) : (row_start + c);
        tile_expert[ts + k] = tid;
        tile_begin[ts + k] = b;
        tile_end[ts + k] = en;
      }
    } else {
      const int ts = s_tot_hot + s_warp_tc[warp] + (scan_tc - nt_c);
      tile_expert[ts] = tid;
      tile_begin[ts] = row_start;
      tile_end[ts] = row_start + c;
    }
  }
  __syncthreads();

  for (int i = tid; i < P; i += 512) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      const int dst = atomicAdd(&s_cursor[e], 1);
      sorted_pairs[dst] = i;
      if (inv_perm) inv_perm[i] = dst;
    } else if (inv_perm) {
      inv_perm[i] = 0;
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 1B. Fused Router GEMV (M <= 16) & Exact BF16-Hi+Lo TC GEMM (M >= 17)
//     Reads BF16 x[M, H] + F32/BF16 router_w[E, H] directly, eliminating the
//     [M, H] BF16->FP32 cast and cuBLAS SGEMM completely!
// ---------------------------------------------------------------------------
template <bool W_BF16, bool M_IS_ONE>
__global__ __launch_bounds__(128, M_IS_ONE ? 6 : 4) void q35_moe_router_gemv_few_cuda(
    const nv_bfloat16* __restrict__ x,
    const void* __restrict__ router_w,
    float* __restrict__ router_logits,
    int M, int E, int H) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int e = static_cast<int>(blockIdx.x) * 4 + warp;
  if (e >= E) return;

  const int h8 = H >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  if constexpr (M_IS_ONE) {
    float acc = 0.0f;
    if constexpr (W_BF16) {
      const uint4* w_row = reinterpret_cast<const uint4*>(router_w) + static_cast<size_t>(e) * h8;
      for (int c = lane; c < h8; c += 32) {
        const uint4 wv = ptx_ld_cs_u4(w_row + c);
        const uint4 xv = x_u4[c];
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const float2 wf = __bfloat1622float2(wp[k]);
          const float2 xf = __bfloat1622float2(xp[k]);
          acc = fmaf(xf.x, wf.x, fmaf(xf.y, wf.y, acc));
        }
      }
    } else {
      const float4* w_row = reinterpret_cast<const float4*>(router_w) + static_cast<size_t>(e) * (h8 * 2);
      for (int c = lane; c < h8; c += 32) {
        const float4 w0 = __ldcs(w_row + c * 2);
        const float4 w1 = __ldcs(w_row + c * 2 + 1);
        const uint4 xv = x_u4[c];
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 x0 = __bfloat1622float2(xp[0]);
        const float2 x1 = __bfloat1622float2(xp[1]);
        const float2 x2 = __bfloat1622float2(xp[2]);
        const float2 x3 = __bfloat1622float2(xp[3]);
        acc = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, acc));
        acc = fmaf(x1.x, w0.z, fmaf(x1.y, w0.w, acc));
        acc = fmaf(x2.x, w1.x, fmaf(x2.y, w1.y, acc));
        acc = fmaf(x3.x, w1.z, fmaf(x3.y, w1.w, acc));
      }
    }
    acc = q35_warp_sum(acc);
    if (lane == 0) {
      if constexpr (W_BF16) {
        acc = __bfloat162float(__float2bfloat16_rn(acc));
      }
      router_logits[e] = acc;
    }
  } else {
    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) acc[m] = 0.0f;

    if constexpr (W_BF16) {
      const uint4* w_row = reinterpret_cast<const uint4*>(router_w) + static_cast<size_t>(e) * h8;
      for (int c = lane; c < h8; c += 32) {
        const uint4 wv = ptx_ld_cs_u4(w_row + c);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        const float2 wf0 = __bfloat1622float2(wp[0]);
        const float2 wf1 = __bfloat1622float2(wp[1]);
        const float2 wf2 = __bfloat1622float2(wp[2]);
        const float2 wf3 = __bfloat1622float2(wp[3]);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m < M) {
            const uint4 xv = x_u4[static_cast<size_t>(m) * h8 + c];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 x0 = __bfloat1622float2(xp[0]);
            const float2 x1 = __bfloat1622float2(xp[1]);
            const float2 x2 = __bfloat1622float2(xp[2]);
            const float2 x3 = __bfloat1622float2(xp[3]);
            float a = acc[m];
            a = fmaf(x0.x, wf0.x, fmaf(x0.y, wf0.y, a));
            a = fmaf(x1.x, wf1.x, fmaf(x1.y, wf1.y, a));
            a = fmaf(x2.x, wf2.x, fmaf(x2.y, wf2.y, a));
            a = fmaf(x3.x, wf3.x, fmaf(x3.y, wf3.y, a));
            acc[m] = a;
          }
        }
      }
    } else {
      const float4* w_row = reinterpret_cast<const float4*>(router_w) + static_cast<size_t>(e) * (h8 * 2);
      for (int c = lane; c < h8; c += 32) {
        const float4 w0 = __ldcs(w_row + c * 2);
        const float4 w1 = __ldcs(w_row + c * 2 + 1);
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          if (m < M) {
            const uint4 xv = x_u4[static_cast<size_t>(m) * h8 + c];
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const float2 x0 = __bfloat1622float2(xp[0]);
            const float2 x1 = __bfloat1622float2(xp[1]);
            const float2 x2 = __bfloat1622float2(xp[2]);
            const float2 x3 = __bfloat1622float2(xp[3]);
            float a = acc[m];
            a = fmaf(x0.x, w0.x, fmaf(x0.y, w0.y, a));
            a = fmaf(x1.x, w0.z, fmaf(x1.y, w0.w, a));
            a = fmaf(x2.x, w1.x, fmaf(x2.y, w1.y, a));
            a = fmaf(x3.x, w1.z, fmaf(x3.y, w1.w, a));
            acc[m] = a;
          }
        }
      }
    }
#pragma unroll
    for (int m = 0; m < 16; ++m) {
      if (m < M) {
        float s = q35_warp_sum(acc[m]);
        if (lane == 0) {
          if constexpr (W_BF16) {
            s = __bfloat162float(__float2bfloat16_rn(s));
          }
          router_logits[static_cast<size_t>(m) * E + e] = s;
        }
      }
    }
  }
}

__device__ __forceinline__ void q35_split_f4_to_bf16_hilo(
    const float4& f, uint2& hi_out, uint2& lo_out) {
  const float a[4] = {f.x, f.y, f.z, f.w};
  nv_bfloat16 hi[4], lo[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    hi[i] = __float2bfloat16_rn(a[i]);
    lo[i] = isfinite(a[i]) ? __float2bfloat16_rn(a[i] - __bfloat162float(hi[i]))
                           : __float2bfloat16_rn(0.0f);
  }
  const __nv_bfloat162 h0 = __halves2bfloat162(hi[0], hi[1]);
  const __nv_bfloat162 h1 = __halves2bfloat162(hi[2], hi[3]);
  const __nv_bfloat162 l0 = __halves2bfloat162(lo[0], lo[1]);
  const __nv_bfloat162 l1 = __halves2bfloat162(lo[2], lo[3]);
  hi_out = make_uint2(*reinterpret_cast<const unsigned int*>(&h0),
                      *reinterpret_cast<const unsigned int*>(&h1));
  lo_out = make_uint2(*reinterpret_cast<const unsigned int*>(&l0),
                      *reinterpret_cast<const unsigned int*>(&l1));
}

template <bool W_BF16>
__global__ __launch_bounds__(128, W_BF16 ? 4 : 3) void q35_moe_router_gemm_prefill_cuda(
    const nv_bfloat16* __restrict__ x,
    const void* __restrict__ router_w,
    float* __restrict__ router_logits,
    int M, int E, int H) {
  const int base_e = static_cast<int>(blockIdx.x) * 64;
  const int base_m = static_cast<int>(blockIdx.y) * 64;
  if (base_e >= E || base_m >= M) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int m_cnt = (M - base_m < 64) ? (M - base_m) : 64;
  const int e_cnt = (E - base_e < 64) ? (E - base_e) : 64;
  const int n_slices = (m_cnt + 7) >> 3;

  union SharedRouterGemm {
    struct {
      alignas(16) uint4 x[2][64][4];
      alignas(16) uint4 w_hi[2][64][4];
      alignas(16) uint4 w_lo[W_BF16 ? 1 : 2][W_BF16 ? 1 : 64][4];
    } pipe;
    alignas(16) float s_out[4][8][16];
  };
  __shared__ SharedRouterGemm sh;

  const int h8 = H >> 3;
  const int n_steps = H >> 5;  // BK = 32
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 128;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int sw = c ^ (r & 3);
      if (r < m_cnt) {
        ptx_cp_async16_ca(
            &sh.pipe.x[st][r][sw],
            x_u4 + static_cast<size_t>(base_m + r) * h8 + step * 4 + c);
      } else {
        sh.pipe.x[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
      }
      if constexpr (W_BF16) {
        if (r < e_cnt) {
          ptx_cp_async16_cg(
              &sh.pipe.w_hi[st][r][sw],
              reinterpret_cast<const uint4*>(router_w) +
                  static_cast<size_t>(base_e + r) * h8 + step * 4 + c);
        } else {
          sh.pipe.w_hi[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
        if (r < e_cnt) {
          const float4* wp = reinterpret_cast<const float4*>(router_w) +
              static_cast<size_t>(base_e + r) * (h8 * 2) + (step * 4 + c) * 2;
          const float4 f0 = __ldcs(wp);
          const float4 f1 = __ldcs(wp + 1);
          uint2 h0, l0, h1, l1;
          q35_split_f4_to_bf16_hilo(f0, h0, l0);
          q35_split_f4_to_bf16_hilo(f1, h1, l1);
          sh.pipe.w_hi[st][r][sw] = make_uint4(h0.x, h0.y, h1.x, h1.y);
          sh.pipe.w_lo[st][r][sw] = make_uint4(l0.x, l0.y, l1.x, l1.y);
        } else {
          sh.pipe.w_hi[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
          sh.pipe.w_lo[st][r][sw] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    ptx_cp_commit();
  };

  load_stage(0, 0);

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  float acc_hi[8][4];
  float acc_lo[W_BF16 ? 1 : 8][4];
#pragma unroll
  for (int ms = 0; ms < 8; ++ms) {
    acc_hi[ms][0] = acc_hi[ms][1] = acc_hi[ms][2] = acc_hi[ms][3] = 0.0f;
    if constexpr (!W_BF16) {
      acc_lo[ms][0] = acc_lo[ms][1] = acc_lo[ms][2] = acc_lo[ms][3] = 0.0f;
    }
  }

#pragma unroll 1
  for (int step = 0; step < n_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_steps) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int c_u4 = ks * 2 + (t >> 1);
      const int hf = t & 1;
      const uint2 wh0 = reinterpret_cast<const uint2*>(&sh.pipe.w_hi[cur][r0][c_u4 ^ (r0 & 3)])[hf];
      const uint2 wh1 = reinterpret_cast<const uint2*>(&sh.pipe.w_hi[cur][r1][c_u4 ^ (r1 & 3)])[hf];
      uint2 wl0 = make_uint2(0u, 0u), wl1 = make_uint2(0u, 0u);
      if constexpr (!W_BF16) {
        wl0 = reinterpret_cast<const uint2*>(&sh.pipe.w_lo[cur][r0][c_u4 ^ (r0 & 3)])[hf];
        wl1 = reinterpret_cast<const uint2*>(&sh.pipe.w_lo[cur][r1][c_u4 ^ (r1 & 3)])[hf];
      }
      const int x_sw = c_u4 ^ (g & 3);
#pragma unroll
      for (int ms = 0; ms < 8; ++ms) {
        if (ms < n_slices) {
          const int rx = ms * 8 + g;
          const uint2 xv = reinterpret_cast<const uint2*>(&sh.pipe.x[cur][rx][x_sw])[hf];
          ptx_mma_m16n8k16_bf16(
              acc_hi[ms][0], acc_hi[ms][1], acc_hi[ms][2], acc_hi[ms][3],
              wh0.x, wh1.x, wh0.y, wh1.y, xv.x, xv.y);
          if constexpr (!W_BF16) {
            ptx_mma_m16n8k16_bf16(
                acc_lo[ms][0], acc_lo[ms][1], acc_lo[ms][2], acc_lo[ms][3],
                wl0.x, wl1.x, wl0.y, wl1.y, xv.x, xv.y);
          }
        }
      }
    }
    __syncthreads();
  }

  const int e_col0 = base_e + warp * 16;
  const int c_in = lane & 15;
  const int r_half = lane >> 4;
#pragma unroll
  for (int ms = 0; ms < 8; ++ms) {
    if (ms < n_slices) {
      float v0 = acc_hi[ms][0], v1 = acc_hi[ms][1], v2 = acc_hi[ms][2], v3 = acc_hi[ms][3];
      if constexpr (W_BF16) {
        v0 = __bfloat162float(__float2bfloat16_rn(v0));
        v1 = __bfloat162float(__float2bfloat16_rn(v1));
        v2 = __bfloat162float(__float2bfloat16_rn(v2));
        v3 = __bfloat162float(__float2bfloat16_rn(v3));
      } else {
        v0 += acc_lo[ms][0]; v1 += acc_lo[ms][1]; v2 += acc_lo[ms][2]; v3 += acc_lo[ms][3];
      }
      sh.s_out[warp][2 * t][g]         = v0;
      sh.s_out[warp][2 * t + 1][g]     = v1;
      sh.s_out[warp][2 * t][g + 8]     = v2;
      sh.s_out[warp][2 * t + 1][g + 8] = v3;
      __syncwarp();
#pragma unroll
      for (int rr = 0; rr < 4; ++rr) {
        const int r_in = rr * 2 + r_half;
        const int gm = base_m + ms * 8 + r_in;
        const int ge = e_col0 + c_in;
        if (gm < M && ge < E) {
          router_logits[static_cast<size_t>(gm) * E + ge] = sh.s_out[warp][r_in][c_in];
        }
      }
      __syncwarp();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 3A. Activation Quantizer: BF16 [rows, K] -> INT8 (GS=256 super-block + 8x i16 qsums)
//     Grid: ceil((rows * (K/256)) / 8), Block: 256 (1 warp = 256 elems).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void q35_moe_quantize_x_i8(
    const nv_bfloat16* __restrict__ x,
    signed char* __restrict__ xq,
    float* __restrict__ x_scales,
    short* __restrict__ x_qsums,
    int rows, int K) {
  const int units_per_row = K >> 8;
  const int total_units = rows * units_per_row;
  const int warp_id = static_cast<int>(
      (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (warp_id >= total_units) return;

  const uint4 raw = reinterpret_cast<const uint4*>(x)[static_cast<size_t>(warp_id) * 32 + lane];
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8], amax = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 f = __bfloat1622float2(p[k]);
    v[2 * k] = f.x;
    v[2 * k + 1] = f.y;
    amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  amax = q35_warp_max(amax);
  const bool valid = (amax > 0.0f) && isfinite(amax);
  const float inv = valid ? (127.0f / amax) : 0.0f;
  int q[8], lsum = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    q[k] = valid ? static_cast<int>(rintf(v[k] * inv)) : 0;
    lsum += q[k];
  }
  uint2 pk;
  pk.x = (static_cast<unsigned int>(q[0]) & 0xffu) | ((static_cast<unsigned int>(q[1]) & 0xffu) << 8) |
         ((static_cast<unsigned int>(q[2]) & 0xffu) << 16) | ((static_cast<unsigned int>(q[3]) & 0xffu) << 24);
  pk.y = (static_cast<unsigned int>(q[4]) & 0xffu) | ((static_cast<unsigned int>(q[5]) & 0xffu) << 8) |
         ((static_cast<unsigned int>(q[6]) & 0xffu) << 16) | ((static_cast<unsigned int>(q[7]) & 0xffu) << 24);
  reinterpret_cast<uint2*>(xq)[static_cast<size_t>(warp_id) * 32 + lane] = pk;
  if (lane == 0) x_scales[warp_id] = valid ? (amax * (1.0f / 127.0f)) : 0.0f;
  lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 1, 4);
  lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, 2, 4);
  if ((lane & 3) == 0) {
    x_qsums[static_cast<size_t>(warp_id) * 8 + (lane >> 2)] = static_cast<short>(lsum);
  }
}

// ---------------------------------------------------------------------------
// 3B. Activation Quantizer: BF16 [rows, K] -> Dynamic Per-Row Scaled NVFP4 (g16)
//     Computes per-row safe global scale row_g = 2688.0 / row_amax so E4M3FN
//     scales NEVER overflow/underflow even on SwiGLU outlier activations!
//     Outputs: codes[rows, K/2] u8, scales[rows, K/16] u8, inv_g[rows] f32.
//     Grid: ceil(rows / 8), Block: dim3(32, 8, 1) (1 warp per row).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void q35_moe_quantize_x_nvfp4(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ codes,
    unsigned char* __restrict__ scales,
    float* __restrict__ inv_g,
    int rows, int K) {
  const int row = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
  if (row >= rows) return;
  const int lane = static_cast<int>(threadIdx.x);

  const int k_u4 = K >> 3;
  const uint4* x_row = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(row) * k_u4;
  float row_amax = 0.0f;
  for (int c = lane; c < k_u4; c += 32) {
    const uint4 raw = x_row[c];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(p[k]);
      row_amax = fmaxf(row_amax, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
  }
  row_amax = q35_warp_max(row_amax);
  const bool valid = (row_amax > 0.0f) && isfinite(row_amax);
  const float row_g = valid ? (2688.0f / row_amax) : 0.0f;
  if (lane == 0) inv_g[row] = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;

  const int n_blk16 = K >> 4;
  uint2* c_row = reinterpret_cast<uint2*>(codes) + static_cast<size_t>(row) * n_blk16;
  unsigned char* s_row = scales + static_cast<size_t>(row) * n_blk16;

  for (int b = lane; b < n_blk16; b += 32) {
    if (!valid) {
      c_row[b] = make_uint2(0u, 0u);
      s_row[b] = 0u;
      continue;
    }
    const uint4 raw0 = x_row[b * 2];
    const uint4 raw1 = x_row[b * 2 + 1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&raw0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&raw1);
    const float2 f0 = __bfloat1622float2(p0[0]);
    const float2 f1 = __bfloat1622float2(p0[1]);
    const float2 f2 = __bfloat1622float2(p0[2]);
    const float2 f3 = __bfloat1622float2(p0[3]);
    const float2 f4 = __bfloat1622float2(p1[0]);
    const float2 f5 = __bfloat1622float2(p1[1]);
    const float2 f6 = __bfloat1622float2(p1[2]);
    const float2 f7 = __bfloat1622float2(p1[3]);
    float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y))));

    const unsigned int sf8 = q35_f32_to_ue4m3_rn(row_g * (amax * (1.0f / 6.0f)));
    const float sf = q35_fast_e4m3_to_f(sf8);
    uint2 out_q = make_uint2(0u, 0u);
    if (sf > 0.0f) {
      const float mul = row_g / sf;
      const unsigned short pk0 = q35_pack_f32x4_to_e2m1x4(f0.x * mul, f0.y * mul, f1.x * mul, f1.y * mul);
      const unsigned short pk1 = q35_pack_f32x4_to_e2m1x4(f2.x * mul, f2.y * mul, f3.x * mul, f3.y * mul);
      const unsigned short pk2 = q35_pack_f32x4_to_e2m1x4(f4.x * mul, f4.y * mul, f5.x * mul, f5.y * mul);
      const unsigned short pk3 = q35_pack_f32x4_to_e2m1x4(f6.x * mul, f6.y * mul, f7.x * mul, f7.y * mul);
      out_q.x = static_cast<unsigned int>(pk0) | (static_cast<unsigned int>(pk1) << 16);
      out_q.y = static_cast<unsigned int>(pk2) | (static_cast<unsigned int>(pk3) << 16);
    }
    c_row[b] = out_q;
    s_row[b] = static_cast<unsigned char>(sf8);
  }
}

// ---------------------------------------------------------------------------
// 4. Zero-Atomic Fused Weighted Combine + Shared Gate (Both Few & Prefill!)
//    DIRECT_IDX=true : few-row path (slot = tok * top_k + s, inv_perm ignored)
//    DIRECT_IDX=false: prefill path (slot = inv_perm[tok * top_k + s])
//    Grid: dim3((H/8 + blockDim.x - 1) / blockDim.x, M, 1), Block: dim3(bx, 1, 1).
// ---------------------------------------------------------------------------
template <bool SHARED_LOGITS_BF16, bool DIRECT_IDX>
__global__ __launch_bounds__(256, 4) void q35_moe_combine_shared_cuda(
    const nv_bfloat16* __restrict__ down_out,
    const float* __restrict__ expert_weights,
    const int* __restrict__ inv_perm,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int M, int H, int top_k) {
  const int tok = static_cast<int>(blockIdx.y);
  if (tok >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int h8 = H >> 3;
  const int col8 = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + tid;

  __shared__ int s_slot[16];
  __shared__ float s_w[16];
  __shared__ float s_sg;
  if (tid < top_k) {
    const int p = tok * top_k + tid;
    s_slot[tid] = DIRECT_IDX ? p : inv_perm[p];
    s_w[tid] = expert_weights[p];
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(reinterpret_cast<const nv_bfloat16*>(shared_logits)[tok]);
    } else {
      sl = reinterpret_cast<const float*>(shared_logits)[tok];
    }
    s_sg = q35_sigmoid(sl);
  }
  __syncthreads();
  if (col8 >= h8) return;

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint4* dn_u4 = reinterpret_cast<const uint4*>(down_out);
#pragma unroll 1
  for (int s = 0; s < top_k; ++s) {
    const float w = s_w[s];
    const uint4 raw = dn_u4[static_cast<size_t>(s_slot[s]) * h8 + col8];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(p[k]);
      acc[2 * k]     = fmaf(f.x, w, acc[2 * k]);
      acc[2 * k + 1] = fmaf(f.y, w, acc[2 * k + 1]);
    }
  }
  {
    const float sg = s_sg;
    const uint4 sraw = reinterpret_cast<const uint4*>(shared_out)[static_cast<size_t>(tok) * h8 + col8];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sraw);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sp[k]);
      acc[2 * k]     = fmaf(f.x, sg, acc[2 * k]);
      acc[2 * k + 1] = fmaf(f.y, sg, acc[2 * k + 1]);
    }
  }
  uint4 ov;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    op[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
  }
  reinterpret_cast<uint4*>(out)[static_cast<size_t>(tok) * h8 + col8] = ov;
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5A. Few-Row (M = 1..16) Zero-SMEM Warp-Cooperative __dp4a K-Quant Helpers
//     32 lanes/warp cooperate over 1 super-block (256 weights = 8 elems/lane).
//     100% coalesced weight & xq loads, zero SMEM, zero route sort!
// ---------------------------------------------------------------------------
template <int Mode>
__device__ __forceinline__ float q35_kq_unit_dot_lane(
    const unsigned int* __restrict__ w_row,
    const unsigned char* __restrict__ sc_row,
    const unsigned short* __restrict__ bi_row,
    const uint2& xq2,
    float ad,
    const short* __restrict__ xq_sums_unit,
    int unit, int lane) {
  if constexpr (Mode == 0) {
    // Q4_K: 32 u32s/super-block, 8 sub-blocks of 32 elems, 4 lanes/sub-block
    const int s = lane >> 2;
    const int t = lane & 3;
    const unsigned int w32 = w_row[static_cast<size_t>(unit) * 32 + lane];
    const unsigned int p0 = q35_unpack4_kq<0>(w32 & 0xFFFFu);
    const unsigned int p1 = q35_unpack4_kq<0>(w32 >> 16);
    const int dot8 = ptx_dp4a_s32(p0, xq2.x, ptx_dp4a_s32(p1, xq2.y, 0));
    const int sc_s = static_cast<int>(sc_row[unit * 16 + s * 2]);
    const int m_s = static_cast<int>(sc_row[unit * 16 + s * 2 + 1]);
    const unsigned int bp = reinterpret_cast<const unsigned int*>(bi_row)[unit];
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&bp));
    const int m_term = (t == 0) ? (m_s * static_cast<int>(xq_sums_unit[s])) : 0;
    return ad * fmaf(dm.x, static_cast<float>(sc_s * dot8), -dm.y * static_cast<float>(m_term));
  } else if constexpr (Mode == 1) {
    // Q5_K: 40 u32s/super-block = 8 sub-blocks x 5 u32s, 4 lanes/sub-block
    const int s = lane >> 2;
    const int t = lane & 3;
    const unsigned int* seg = w_row + static_cast<size_t>(unit) * 40 + s * 5;
    const int b0 = t * 40;
    const int w0 = b0 >> 5, sh0 = b0 & 31;
    unsigned int u0 = seg[w0];
    if (sh0 > 12) u0 = __funnelshift_r(u0, seg[w0 + 1], sh0);
    else u0 >>= sh0;

    const int b1 = b0 + 20;
    const int w1 = b1 >> 5, sh1 = b1 & 31;
    unsigned int u1 = seg[w1];
    if (sh1 > 12) u1 = __funnelshift_r(u1, seg[w1 + 1], sh1);
    else u1 >>= sh1;

    const unsigned int p0 = q35_unpack4_kq<1>(u0);
    const unsigned int p1 = q35_unpack4_kq<1>(u1);
    const int dot8 = ptx_dp4a_s32(p0, xq2.x, ptx_dp4a_s32(p1, xq2.y, 0));
    const int sc_s = static_cast<int>(sc_row[unit * 16 + s * 2]);
    const int m_s = static_cast<int>(sc_row[unit * 16 + s * 2 + 1]);
    const unsigned int bp = reinterpret_cast<const unsigned int*>(bi_row)[unit];
    const float2 dm = __half22float2(*reinterpret_cast<const __half2*>(&bp));
    const int m_term = (t == 0) ? (m_s * static_cast<int>(xq_sums_unit[s])) : 0;
    return ad * fmaf(dm.x, static_cast<float>(sc_s * dot8), -dm.y * static_cast<float>(m_term));
  } else {
    // Q6_K: 48 u32s/super-block = 16 groups of 16 elems (3 u32s/group), 2 lanes/group.
    // Zero-shuffle, zero-branch __ldg path so loads overlap across units/gate+up/experts.
    const int g16 = lane >> 1;
    const int hl = lane & 1;
    const unsigned int* p =
        w_row + static_cast<size_t>(unit) * 48 + g16 * 3 + hl;
    const unsigned int lo = __ldg(p);
    const unsigned int hi = __ldg(p + 1);
    const unsigned int u0 = __funnelshift_r(lo, hi, hl << 4);
    const unsigned int u1 =
        __funnelshift_r(hl ? hi : lo, hl ? 0u : hi, 24 - (hl << 4));
    const unsigned int p0 = q35_unpack4_kq<2>(u0);
    const unsigned int p1 = q35_unpack4_kq<2>(u1);
    const int dot8 = ptx_dp4a_s32(p0, xq2.x, ptx_dp4a_s32(p1, xq2.y, 0));
    const int ws = static_cast<int>(
        static_cast<signed char>(__ldg(sc_row + unit * 16 + g16)));
    const float d = __half2float(__ushort_as_half(__ldg(bi_row + unit)));
    return (ad * d) * static_cast<float>(ws * dot8);
  }
}

// ---------------------------------------------------------------------------
// 5B. Few-Row (M = 1..16) Fused Gate + Up + SwiGLU (K-Quant Q4_K/Q5_K/Q6_K)
//     Grid: dim3(I / 4, P, 1), Block: dim3(32, 4, 1) (4 warps = 4 rows/CTA).
// ---------------------------------------------------------------------------
template <int GMode, int UMode>
__global__ __launch_bounds__(128, 6) void q35_moe_few_gate_up_swiglu_kq(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned short* __restrict__ bg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned short* __restrict__ bu,
    const signed char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int top_k, int E) {
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= I) return;

  const int expert = expert_ids[p];
  if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) {
    if (lane == 0) mid[static_cast<size_t>(p) * I + col] = __float2bfloat16_rn(0.0f);
    return;
  }

  const int tok = p / top_k;
  const int units = H >> 8;
  constexpr int GW_PER_U = (GMode == 0) ? 32 : ((GMode == 1) ? 40 : 48);
  constexpr int UW_PER_U = (UMode == 0) ? 32 : ((UMode == 1) ? 40 : 48);
  constexpr int GB_PER_U = (GMode == 2) ? 1 : 2;
  constexpr int UB_PER_U = (UMode == 2) ? 1 : 2;

  const size_t r_idx = static_cast<size_t>(expert) * I + col;
  const unsigned int* wg_r = wg + r_idx * (static_cast<size_t>(units) * GW_PER_U);
  const unsigned char* sg_r = sg + r_idx * (static_cast<size_t>(units) * 16);
  const unsigned short* bg_r = bg + r_idx * (static_cast<size_t>(units) * GB_PER_U);

  const unsigned int* wu_r = wu + r_idx * (static_cast<size_t>(units) * UW_PER_U);
  const unsigned char* su_r = su + r_idx * (static_cast<size_t>(units) * 16);
  const unsigned short* bu_r = bu + r_idx * (static_cast<size_t>(units) * UB_PER_U);

  const uint2* xq_tok = reinterpret_cast<const uint2*>(xq) + static_cast<size_t>(tok) * units * 32;
  const float* xsc_tok = x_scales + static_cast<size_t>(tok) * units;
  const short* xqs_tok = x_qsums + static_cast<size_t>(tok) * units * 8;

  float g_acc = 0.0f;
  float u_acc = 0.0f;
#pragma unroll 1
  for (int unit = 0; unit < units; ++unit) {
    const uint2 xq2 = xq_tok[static_cast<size_t>(unit) * 32 + lane];
    const float ad = xsc_tok[unit];
    const short* xqs_u = xqs_tok + unit * 8;
    g_acc += q35_kq_unit_dot_lane<GMode>(wg_r, sg_r, bg_r, xq2, ad, xqs_u, unit, lane);
    u_acc += q35_kq_unit_dot_lane<UMode>(wu_r, su_r, bu_r, xq2, ad, xqs_u, unit, lane);
  }
  g_acc = q35_warp_sum(g_acc);
  u_acc = q35_warp_sum(u_acc);
  if (lane == 0) {
    mid[static_cast<size_t>(p) * I + col] = __float2bfloat16_rn(q35_silu(g_acc) * u_acc);
  }
}

)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5C. Few-Row (M = 1..16) Down Projection (K-Quant Q4_K/Q5_K/Q6_K)
//     Grid: dim3(H / 4, P, 1), Block: dim3(32, 4, 1) (4 warps = 4 rows/CTA).
// ---------------------------------------------------------------------------
template <int DMode>
__global__ __launch_bounds__(128, 6) void q35_moe_few_down_kq(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const signed char* __restrict__ mid_q,
    const float* __restrict__ mid_scales,
    const short* __restrict__ mid_qsums,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ down_out,
    int H, int I, int E) {
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= H) return;

  const int expert = expert_ids[p];
  if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) {
    if (lane == 0) down_out[static_cast<size_t>(p) * H + row] = __float2bfloat16_rn(0.0f);
    return;
  }

  const int units = I >> 8;
  constexpr int DW_PER_U = (DMode == 0) ? 32 : ((DMode == 1) ? 40 : 48);
  constexpr int DB_PER_U = (DMode == 2) ? 1 : 2;

  const size_t r_idx = static_cast<size_t>(expert) * H + row;
  const unsigned int* wd_r = wd + r_idx * (static_cast<size_t>(units) * DW_PER_U);
  const unsigned char* sd_r = sd + r_idx * (static_cast<size_t>(units) * 16);
  const unsigned short* bd_r = bd + r_idx * (static_cast<size_t>(units) * DB_PER_U);

  const uint2* mq_p = reinterpret_cast<const uint2*>(mid_q) + static_cast<size_t>(p) * units * 32;
  const float* msc_p = mid_scales + static_cast<size_t>(p) * units;
  const short* mqs_p = mid_qsums + static_cast<size_t>(p) * units * 8;

  float acc = 0.0f;
#pragma unroll 1
  for (int unit = 0; unit < units; ++unit) {
    const uint2 xq2 = mq_p[static_cast<size_t>(unit) * 32 + lane];
    const float ad = msc_p[unit];
    const short* xqs_u = mqs_p + unit * 8;
    acc += q35_kq_unit_dot_lane<DMode>(wd_r, sd_r, bd_r, xq2, ad, xqs_u, unit, lane);
  }
  acc = q35_warp_sum(acc);
  if (lane == 0) {
    down_out[static_cast<size_t>(p) * H + row] = __float2bfloat16_rn(acc);
  }
}

// ---------------------------------------------------------------------------
// 5D. Few-Row (M = 1..16) NVFP4 Gate+Up+SwiGLU and Down (Zero-SMEM Streaming)
//     Supports optional per-expert or scalar FP32 outer_scale.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float q35_dot_nvfp4_8(
    unsigned int w32, const uint4& xv) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  float d = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const unsigned int bf2 = q35_fast_e2m1x2_to_bf16x2(w32 >> (k * 8));
    const float2 w = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
    const float2 a = __bfloat1622float2(xp[k]);
    d = fmaf(w.x, a.x, fmaf(w.y, a.y, d));
  }
  return d;
}

extern "C" __global__ __launch_bounds__(128, 6) void q35_moe_few_gate_up_swiglu_nvfp4(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ mid,
    int I, int H, int top_k, int E, int g_outer_len, int u_outer_len) {
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int col = static_cast<int>(blockIdx.x) * 4 + warp;
  if (col >= I) return;

  const int expert = expert_ids[p];
  if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) {
    if (lane == 0) mid[static_cast<size_t>(p) * I + col] = __float2bfloat16_rn(0.0f);
    return;
  }

  const int tok = p / top_k;
  const int n_grp32 = H >> 5;
  const size_t r_idx = static_cast<size_t>(expert) * I + col;
  const uint4* gw = reinterpret_cast<const uint4*>(wg) + r_idx * n_grp32;
  const uint4* uw = reinterpret_cast<const uint4*>(wu) + r_idx * n_grp32;
  const unsigned short* gs = reinterpret_cast<const unsigned short*>(sg) + r_idx * n_grp32;
  const unsigned short* us = reinterpret_cast<const unsigned short*>(su) + r_idx * n_grp32;
  const uint4* x_tok = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(tok) * (H >> 3);

  float g_acc = 0.0f, u_acc = 0.0f;
  for (int u = lane; u < n_grp32; u += 32) {
    const uint4 gwc = ptx_ld_cs_u4(gw + u);
    const uint4 uwc = ptx_ld_cs_u4(uw + u);
    const float2 gsf = q35_fast_e4m3x2_to_f2(gs[u]);
    const float2 usf = q35_fast_e4m3x2_to_f2(us[u]);
    const uint4 xa = x_tok[u * 4 + 0];
    const uint4 xb = x_tok[u * 4 + 1];
    const uint4 xc = x_tok[u * 4 + 2];
    const uint4 xd = x_tok[u * 4 + 3];
    g_acc = fmaf(gsf.x, q35_dot_nvfp4_8(gwc.x, xa) + q35_dot_nvfp4_8(gwc.y, xb), g_acc);
    u_acc = fmaf(usf.x, q35_dot_nvfp4_8(uwc.x, xa) + q35_dot_nvfp4_8(uwc.y, xb), u_acc);
    g_acc = fmaf(gsf.y, q35_dot_nvfp4_8(gwc.z, xc) + q35_dot_nvfp4_8(gwc.w, xd), g_acc);
    u_acc = fmaf(usf.y, q35_dot_nvfp4_8(uwc.z, xc) + q35_dot_nvfp4_8(uwc.w, xd), u_acc);
  }
  g_acc = q35_warp_sum(g_acc) * q35_load_outer(g_outer, g_outer_len, expert);
  u_acc = q35_warp_sum(u_acc) * q35_load_outer(u_outer, u_outer_len, expert);
  if (lane == 0) {
    mid[static_cast<size_t>(p) * I + col] = __float2bfloat16_rn(q35_silu(g_acc) * u_acc);
  }
}

extern "C" __global__ __launch_bounds__(128, 6) void q35_moe_few_down_nvfp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ expert_ids,
    nv_bfloat16* __restrict__ down_out,
    int H, int I, int E, int d_outer_len) {
  const int p = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int row = static_cast<int>(blockIdx.x) * 4 + warp;
  if (row >= H) return;

  const int expert = expert_ids[p];
  if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) {
    if (lane == 0) down_out[static_cast<size_t>(p) * H + row] = __float2bfloat16_rn(0.0f);
    return;
  }

  const int n_grp32 = I >> 5;
  const size_t r_idx = static_cast<size_t>(expert) * H + row;
  const uint4* dw = reinterpret_cast<const uint4*>(wd) + r_idx * n_grp32;
  const unsigned short* ds = reinterpret_cast<const unsigned short*>(sd) + r_idx * n_grp32;
  const uint4* m_p = reinterpret_cast<const uint4*>(mid) + static_cast<size_t>(p) * (I >> 3);

  float acc = 0.0f;
  for (int u = lane; u < n_grp32; u += 32) {
    const uint4 wc = ptx_ld_cs_u4(dw + u);
    const float2 sf = q35_fast_e4m3x2_to_f2(ds[u]);
    const uint4 xa = m_p[u * 4 + 0];
    const uint4 xb = m_p[u * 4 + 1];
    const uint4 xc = m_p[u * 4 + 2];
    const uint4 xd = m_p[u * 4 + 3];
    acc = fmaf(sf.x, q35_dot_nvfp4_8(wc.x, xa) + q35_dot_nvfp4_8(wc.y, xb), acc);
    acc = fmaf(sf.y, q35_dot_nvfp4_8(wc.z, xc) + q35_dot_nvfp4_8(wc.w, xd), acc);
  }
  acc = q35_warp_sum(acc) * q35_load_outer(d_outer, d_outer_len, expert);
  if (lane == 0) {
    down_out[static_cast<size_t>(p) * H + row] = __float2bfloat16_rn(acc);
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5E. Decode M == 1 Fused Down + Weighted Combine + Shared Gate
//     8 warps/CTA = 8 consecutive output cols h, coalesced uint4 read/write!
//     Eliminates down_out[K, H], eliminates combine launch, eliminates 4096 2B stores!
//     Grid: dim3(H / 8, 1, 1), Block: dim3(32, 8, 1).
// ---------------------------------------------------------------------------
template <int DMode, bool SHARED_LOGITS_BF16>
__global__ __launch_bounds__(256, 4) void q35_moe_m1_down_combine_kq(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const signed char* __restrict__ mid_q,
    const float* __restrict__ mid_scales,
    const short* __restrict__ mid_qsums,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int H, int I, int top_k, int E) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int base_row = static_cast<int>(blockIdx.x) * 8;
  const int row = base_row + warp;
  if (base_row >= H) return;

  __shared__ int s_exp[16];
  __shared__ float s_w[16];
  __shared__ float s_sg;
  __shared__ float s_tot[8];
  if (tid < top_k) {
    s_exp[tid] = expert_ids[tid];
    s_w[tid] = expert_weights[tid];
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(reinterpret_cast<const nv_bfloat16*>(shared_logits)[0]);
    } else {
      sl = reinterpret_cast<const float*>(shared_logits)[0];
    }
    s_sg = q35_sigmoid(sl);
  }
  __syncthreads();

  const int units = I >> 8;
  constexpr int DW_PER_U = (DMode == 0) ? 32 : ((DMode == 1) ? 40 : 48);
  constexpr int DB_PER_U = (DMode == 2) ? 1 : 2;
  const size_t w_stride = static_cast<size_t>(units) * DW_PER_U;
  const size_t s_stride = static_cast<size_t>(units) * 16;
  const size_t b_stride = static_cast<size_t>(units) * DB_PER_U;

  float tot = 0.0f;
  if (row < H) {
#pragma unroll 1
    for (int s = 0; s < top_k; ++s) {
      const int expert = s_exp[s];
      if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) continue;
      const size_t r_idx = static_cast<size_t>(expert) * H + row;
      const unsigned int* wd_r = wd + r_idx * w_stride;
      const unsigned char* sd_r = sd + r_idx * s_stride;
      const unsigned short* bd_r = bd + r_idx * b_stride;
      const uint2* mq_p = reinterpret_cast<const uint2*>(mid_q) + static_cast<size_t>(s) * units * 32;
      const float* msc_p = mid_scales + static_cast<size_t>(s) * units;
      const short* mqs_p = mid_qsums + static_cast<size_t>(s) * units * 8;

      float e_acc = 0.0f;
#pragma unroll 1
      for (int unit = 0; unit < units; ++unit) {
        const uint2 xq2 = mq_p[static_cast<size_t>(unit) * 32 + lane];
        const float ad = msc_p[unit];
        const short* xqs_u = mqs_p + unit * 8;
        e_acc += q35_kq_unit_dot_lane<DMode>(wd_r, sd_r, bd_r, xq2, ad, xqs_u, unit, lane);
      }
      e_acc = q35_warp_sum(e_acc);
      if (lane == 0) tot = fmaf(s_w[s], e_acc, tot);
    }
  }
  if (lane == 0) s_tot[warp] = tot;
  __syncthreads();

  if (tid == 0) {
    const float sg = s_sg;
    const uint4 sraw = reinterpret_cast<const uint4*>(shared_out)[blockIdx.x];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sp[k]);
      op[k] = __floats2bfloat162_rn(
          fmaf(f.x, sg, s_tot[2 * k]),
          fmaf(f.y, sg, s_tot[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out)[blockIdx.x] = ov;
  }
}

template <bool SHARED_LOGITS_BF16>
__global__ __launch_bounds__(256, 4) void q35_moe_m1_down_combine_nvfp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    const nv_bfloat16* __restrict__ shared_out,
    const void* __restrict__ shared_logits,
    nv_bfloat16* __restrict__ out,
    int H, int I, int top_k, int E, int d_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int base_row = static_cast<int>(blockIdx.x) * 8;
  const int row = base_row + warp;
  if (base_row >= H) return;

  __shared__ int s_exp[16];
  __shared__ float s_w[16];
  __shared__ float s_sg;
  __shared__ float s_tot[8];
  if (tid < top_k) {
    s_exp[tid] = expert_ids[tid];
    s_w[tid] = expert_weights[tid];
  }
  if (tid == 0) {
    float sl;
    if constexpr (SHARED_LOGITS_BF16) {
      sl = __bfloat162float(reinterpret_cast<const nv_bfloat16*>(shared_logits)[0]);
    } else {
      sl = reinterpret_cast<const float*>(shared_logits)[0];
    }
    s_sg = q35_sigmoid(sl);
  }
  __syncthreads();

  const int n_grp32 = I >> 5;
  float tot = 0.0f;
  if (row < H) {
#pragma unroll 1
    for (int s = 0; s < top_k; ++s) {
      const int expert = s_exp[s];
      if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(E)) continue;
      const size_t r_idx = static_cast<size_t>(expert) * H + row;
      const uint4* dw = reinterpret_cast<const uint4*>(wd) + r_idx * n_grp32;
      const unsigned short* ds = reinterpret_cast<const unsigned short*>(sd) + r_idx * n_grp32;
      const uint4* m_p = reinterpret_cast<const uint4*>(mid) + static_cast<size_t>(s) * (I >> 3);

      float e_acc = 0.0f;
      for (int u = lane; u < n_grp32; u += 32) {
        const uint4 wc = ptx_ld_cs_u4(dw + u);
        const float2 sf = q35_fast_e4m3x2_to_f2(ds[u]);
        const uint4 xa = m_p[u * 4 + 0];
        const uint4 xb = m_p[u * 4 + 1];
        const uint4 xc = m_p[u * 4 + 2];
        const uint4 xd = m_p[u * 4 + 3];
        e_acc = fmaf(sf.x, q35_dot_nvfp4_8(wc.x, xa) + q35_dot_nvfp4_8(wc.y, xb), e_acc);
        e_acc = fmaf(sf.y, q35_dot_nvfp4_8(wc.z, xc) + q35_dot_nvfp4_8(wc.w, xd), e_acc);
      }
      e_acc = q35_warp_sum(e_acc) * q35_load_outer(d_outer, d_outer_len, expert);
      if (lane == 0) tot = fmaf(s_w[s], e_acc, tot);
    }
  }
  if (lane == 0) s_tot[warp] = tot;
  __syncthreads();

  if (tid == 0) {
    const float sg = s_sg;
    const uint4 sraw = reinterpret_cast<const uint4*>(shared_out)[blockIdx.x];
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&sraw);
    uint4 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 f = __bfloat1622float2(sp[k]);
      op[k] = __floats2bfloat162_rn(
          fmaf(f.x, sg, s_tot[2 * k]),
          fmaf(f.y, sg, s_tot[2 * k + 1]));
    }
    reinterpret_cast<uint4*>(out)[blockIdx.x] = ov;
  }
}
)cuda"
R"cuda(
template <int V>
struct q35_int_tag {
  static constexpr int value = V;
};

// ---------------------------------------------------------------------------
// 5F. Grouped Unique-Expert Few-Row (M = 2..16) K-Quant MoE (Q4_K/Q5_K/Q6_K)
//     1-CTA planner groups P = M * top_k pairs by expert_id so each unique
//     expert's weights stream from DRAM ONCE across all colliding tokens
//     (e.g. DFlash2 verify trees of M = 8..16!).
//     INT8 TC MMA (m16n8k32.s8 for Q4_K/Q5_K, m16n8k16.s8 for Q6_K),
//     N_TILE = 32 (2 warps x 16 rows/warp), 2-stage cp.async.cg/ca pipeline.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 1) void q35_moe_plan_few(
    const int* __restrict__ expert_ids,
    int* __restrict__ unique_experts,
    int* __restrict__ bucket_offsets,
    int* __restrict__ pair_indices,
    int* __restrict__ pair_tokens,
    int* __restrict__ num_unique,
    int M, int K, int E) {
  const int tid = static_cast<int>(threadIdx.x);
  const int P = M * K;

  __shared__ int s_cnt[512];
  __shared__ int s_cur[512];

  if (tid < E) s_cnt[tid] = 0;
  if (tid + 256 < E) s_cnt[tid + 256] = 0;
  __syncthreads();

  for (int p = tid; p < P; p += 256) {
    const int e = expert_ids[p];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      atomicAdd(&s_cnt[e], 1);
    }
  }
  __syncthreads();

  if (tid == 0) {
    int u = 0;
    int off = 0;
    for (int e = 0; e < E; ++e) {
      const int c = s_cnt[e];
      if (c > 0) {
        unique_experts[u] = e;
        bucket_offsets[u] = off;
        s_cur[e] = off;
        off += c;
        ++u;
      } else {
        s_cur[e] = -1;
      }
    }
    bucket_offsets[u] = off;
    num_unique[0] = u;
  }
  __syncthreads();

  for (int p = tid; p < P; p += 256) {
    const int e = expert_ids[p];
    if (static_cast<unsigned int>(e) < static_cast<unsigned int>(E)) {
      const int dst = atomicAdd(&s_cur[e], 1);
      pair_indices[dst] = p;
      pair_tokens[dst] = p / K;
    }
  }
}
)cuda"
R"cuda(
template <int GMode, int UMode>
__global__ __launch_bounds__(64, 4) void q35_moe_few_grouped_gate_up_swiglu_kq(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned short* __restrict__ bg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned short* __restrict__ bu,
    const signed char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ mid,
    int I, int H) {
  const int u_idx = static_cast<int>(blockIdx.y);
  if (u_idx >= __ldg(num_unique)) return;

  const int base_row = static_cast<int>(blockIdx.x) * 32;
  if (base_row >= I) return;

  const int expert = __ldg(unique_experts + u_idx);
  const int beg = __ldg(bucket_offsets + u_idx);
  const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
  if (cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0_warp = base_row + warp * 16;

  constexpr int V4_G = (GMode == 0) ? 8 : ((GMode == 1) ? 10 : 12);
  constexpr int V4_U = (UMode == 0) ? 8 : ((UMode == 1) ? 10 : 12);
  constexpr int V4_MAX = (V4_G > V4_U) ? V4_G : V4_U;

  const int units = H >> 8;
  const size_t row_v4_g = static_cast<size_t>(units) * V4_G;
  const size_t row_v4_u = static_cast<size_t>(units) * V4_U;
  const size_t exp_warp0 = static_cast<size_t>(expert) * I + row0_warp;

  const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_warp0 * row_v4_g;
  const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_warp0 * row_v4_u;
  const uint4* sg_u4 = reinterpret_cast<const uint4*>(sg) + exp_warp0 * units;
  const uint4* su_u4 = reinterpret_cast<const uint4*>(su) + exp_warp0 * units;
  const unsigned short* bg_base = bg + exp_warp0 * static_cast<size_t>(units) * ((GMode == 2) ? 1 : 2);
  const unsigned short* bu_base = bu + exp_warp0 * static_cast<size_t>(units) * ((UMode == 2) ? 1 : 2);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* xqs_u4 = reinterpret_cast<const uint4*>(x_qsums);

  __shared__ int s_tok[16];
  __shared__ int s_pair[16];
  union SharedFewGuKq {
    struct {
      alignas(16) uint4 w[2][2][16][V4_MAX + 1];
      alignas(16) uint4 xq[2][16][16];
      alignas(16) uint4 xqs[2][16];
      alignas(16) float xsc[2][16];
    } pipe;
    alignas(16) nv_bfloat16 s_out[2][16][16];
  };
  __shared__ SharedFewGuKq sh;

  auto load_w_warp = [&](int st, bool is_up, int unit) {
    auto do_load = [&](auto mode_tag, const uint4* w_base, size_t rv4) {
      constexpr int WM = decltype(mode_tag)::value;
      constexpr int VU = (WM == 0) ? 8 : ((WM == 1) ? 10 : 12);
      const size_t u_off = static_cast<size_t>(unit) * VU;
      if constexpr (WM == 0) {
        const int r_in = lane >> 3;
        const int c_in = lane & 7;
#pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
          const int r = rb + r_in;
          ptx_cp_async16_cg(
              &sh.pipe.w[st][warp][r][c_in],
              w_base + static_cast<size_t>(r) * rv4 + u_off + c_in);
        }
      } else if constexpr (WM == 1) {
#pragma unroll
        for (int iter = 0; iter < 5; ++iter) {
          const int idx = lane + iter * 32;
          const int r = (idx * 52429) >> 19;
          const int c = idx - r * 10;
          ptx_cp_async16_cg(
              &sh.pipe.w[st][warp][r][c],
              w_base + static_cast<size_t>(r) * rv4 + u_off + c);
        }
      } else {
#pragma unroll
        for (int iter = 0; iter < 6; ++iter) {
          const int idx = lane + iter * 32;
          const int r = (idx * 10923) >> 17;
          const int c = idx - r * 12;
          ptx_cp_async16_cg(
              &sh.pipe.w[st][warp][r][c],
              w_base + static_cast<size_t>(r) * rv4 + u_off + c);
        }
      }
    };
    if (!is_up) {
      do_load(q35_int_tag<GMode>{}, wg_u4, row_v4_g);
    } else {
      do_load(q35_int_tag<UMode>{}, wu_u4, row_v4_u);
    }
  };

  for (int c_off = 0; c_off < cnt; c_off += 16) {
    const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
    const bool has_hi = (cur_cnt > 8);
    const int load_rows = has_hi ? 16 : 8;

    if (tid < cur_cnt) {
      s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
      s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
    }
    __syncthreads();

    auto load_x_unit = [&](int xst, int unit) {
      const int total_x = load_rows * 16;
      for (int idx = tid; idx < total_x; idx += 64) {
        const int r = idx >> 4;
        const int c = idx & 15;
        uint4* dst = &sh.pipe.xq[xst][r][c ^ (r & 7)];
        if (r < cur_cnt) {
          ptx_cp_async16_ca(
              dst, xq_u4 + (static_cast<size_t>(s_tok[r]) * units + unit) * 16 + c);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < load_rows) {
        if (tid < cur_cnt) {
          const int tk = s_tok[tid];
          ptx_cp_async4_ca(&sh.pipe.xsc[xst][tid], x_scales + static_cast<size_t>(tk) * units + unit);
          ptx_cp_async16_ca(&sh.pipe.xqs[xst][tid], xqs_u4 + static_cast<size_t>(tk) * units + unit);
        } else {
          sh.pipe.xsc[xst][tid] = 0.0f;
          sh.pipe.xqs[xst][tid] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto compute_unit = [&](auto mode_tag, int wst, int xst, int unit,
                            const uint4* sc_u4, const unsigned short* bi_base,
                            float tot0[4], float tot1[4]) {
      constexpr int WM = decltype(mode_tag)::value;
      const uint4 sc0 = __ldg(sc_u4 + static_cast<size_t>(g) * units + unit);
      const uint4 sc1 = __ldg(sc_u4 + static_cast<size_t>(g + 8) * units + unit);
      int idot0[4] = {0, 0, 0, 0};
      int idot1[4] = {0, 0, 0, 0};
      const unsigned int* w_r0 = reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][warp][g]);
      const unsigned int* w_r1 = reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][warp][g + 8]);
)cuda"
R"cuda(
#pragma unroll 1
      for (int s = 0; s < 8; ++s) {
        const unsigned int sw0 = (s < 2) ? sc0.x : (s < 4 ? sc0.y : (s < 6 ? sc0.z : sc0.w));
        const unsigned int sw1 = (s < 2) ? sc1.x : (s < 4 ? sc1.y : (s < 6 ? sc1.z : sc1.w));
        const int shft = (s & 1) * 16;
        if constexpr (WM == 2) {
          const unsigned int* seg0 = w_r0 + s * 6;
          const unsigned int* seg1 = w_r1 + s * 6;
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const unsigned int a0 = q35_load_k16_q6k(seg0, kh, t);
            const unsigned int a1 = q35_load_k16_q6k(seg1, kh, t);
            const int ws0 = static_cast<int>(static_cast<signed char>((sw0 >> (shft + kh * 8)) & 0xffu));
            const int ws1 = static_cast<int>(static_cast<signed char>((sw1 >> (shft + kh * 8)) & 0xffu));
            const int xcol = (2 * s + kh) ^ g;
            {
              const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][g][xcol])[t];
              int c0, c1, c2, c3;
              q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
              idot0[0] += c0 * ws0; idot0[1] += c1 * ws0;
              idot0[2] += c2 * ws1; idot0[3] += c3 * ws1;
            }
            if (has_hi) {
              const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][8 + g][xcol])[t];
              int c0, c1, c2, c3;
              q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
              idot1[0] += c0 * ws0; idot1[1] += c1 * ws0;
              idot1[2] += c2 * ws1; idot1[3] += c3 * ws1;
            }
          }
        } else {
          constexpr int BITS = (WM == 0) ? 4 : 5;
          unsigned int a0, a1, a2, a3;
          q35_load_pair_kq<WM>(w_r0 + s * BITS, t, a0, a2);
          q35_load_pair_kq<WM>(w_r1 + s * BITS, t, a1, a3);
          const int ws0 = static_cast<int>((sw0 >> shft) & 0xffu);
          const int ws1 = static_cast<int>((sw1 >> shft) & 0xffu);
          const int col0 = (2 * s) ^ g;
          const int col1 = (2 * s + 1) ^ g;
          {
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][g][col0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][g][col1])[t];
            int c0, c1, c2, c3;
            ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            idot0[0] += c0 * ws0; idot0[1] += c1 * ws0;
            idot0[2] += c2 * ws1; idot0[3] += c3 * ws1;
          }
          if (has_hi) {
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][8 + g][col0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][8 + g][col1])[t];
            int c0, c1, c2, c3;
            ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            idot1[0] += c0 * ws0; idot1[1] += c1 * ws0;
            idot1[2] += c2 * ws1; idot1[3] += c3 * ws1;
          }
        }
      }

      if constexpr (WM == 2) {
        const float d0 = __half2float(__ushort_as_half(bi_base[static_cast<size_t>(g) * units + unit]));
        const float d1 = __half2float(__ushort_as_half(bi_base[static_cast<size_t>(g + 8) * units + unit]));
        {
          const float ad0 = sh.pipe.xsc[xst][2 * t];
          const float ad1 = sh.pipe.xsc[xst][2 * t + 1];
          tot0[0] = fmaf(ad0 * d0, static_cast<float>(idot0[0]), tot0[0]);
          tot0[1] = fmaf(ad1 * d0, static_cast<float>(idot0[1]), tot0[1]);
          tot0[2] = fmaf(ad0 * d1, static_cast<float>(idot0[2]), tot0[2]);
          tot0[3] = fmaf(ad1 * d1, static_cast<float>(idot0[3]), tot0[3]);
        }
        if (has_hi) {
          const float ad0 = sh.pipe.xsc[xst][8 + 2 * t];
          const float ad1 = sh.pipe.xsc[xst][8 + 2 * t + 1];
          tot1[0] = fmaf(ad0 * d0, static_cast<float>(idot1[0]), tot1[0]);
          tot1[1] = fmaf(ad1 * d0, static_cast<float>(idot1[1]), tot1[1]);
          tot1[2] = fmaf(ad0 * d1, static_cast<float>(idot1[2]), tot1[2]);
          tot1[3] = fmaf(ad1 * d1, static_cast<float>(idot1[3]), tot1[3]);
        }
      } else {
        const unsigned int b0p = reinterpret_cast<const unsigned int*>(bi_base)[static_cast<size_t>(g) * units + unit];
        const unsigned int b1p = reinterpret_cast<const unsigned int*>(bi_base)[static_cast<size_t>(g + 8) * units + unit];
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&b0p));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&b1p));
        {
          const float ad0 = sh.pipe.xsc[xst][2 * t];
          const float ad1 = sh.pipe.xsc[xst][2 * t + 1];
          const uint4 qs0 = sh.pipe.xqs[xst][2 * t];
          const uint4 qs1 = sh.pipe.xqs[xst][2 * t + 1];
          tot0[0] = fmaf(ad0, fmaf(dm0.x, float(idot0[0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot0[0]);
          tot0[1] = fmaf(ad1, fmaf(dm0.x, float(idot0[1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot0[1]);
          tot0[2] = fmaf(ad0, fmaf(dm1.x, float(idot0[2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot0[2]);
          tot0[3] = fmaf(ad1, fmaf(dm1.x, float(idot0[3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot0[3]);
        }
        if (has_hi) {
          const float ad0 = sh.pipe.xsc[xst][8 + 2 * t];
          const float ad1 = sh.pipe.xsc[xst][8 + 2 * t + 1];
          const uint4 qs0 = sh.pipe.xqs[xst][8 + 2 * t];
          const uint4 qs1 = sh.pipe.xqs[xst][8 + 2 * t + 1];
          tot1[0] = fmaf(ad0, fmaf(dm0.x, float(idot1[0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot1[0]);
          tot1[1] = fmaf(ad1, fmaf(dm0.x, float(idot1[1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot1[1]);
          tot1[2] = fmaf(ad0, fmaf(dm1.x, float(idot1[2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot1[2]);
          tot1[3] = fmaf(ad1, fmaf(dm1.x, float(idot1[3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot1[3]);
        }
      }
    };

    float g_tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float g_tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    load_x_unit(0, 0);
    load_w_warp(0, false, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int unit = 0; unit < units; ++unit) {
      const int cur_x = unit & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (unit + 1 < units);

      load_w_warp(1, true, unit);
      ptx_cp_commit();
      if (has_nxt) {
        load_x_unit(nxt_x, unit + 1);
        ptx_cp_commit();
      }

      compute_unit(q35_int_tag<GMode>{}, 0, cur_x, unit, sg_u4, bg_base, g_tot0, g_tot1);

      if (has_nxt) ptx_cp_wait<1>();
      else ptx_cp_wait<0>();
      __syncwarp();

      if (has_nxt) {
        load_w_warp(0, false, unit + 1);
        ptx_cp_commit();
      }

      compute_unit(q35_int_tag<UMode>{}, 1, cur_x, unit, su_u4, bu_base, u_tot0, u_tot1);

      if (has_nxt) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }
    __syncthreads();

    sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot0[0]) * u_tot0[0]);
    sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot0[1]) * u_tot0[1]);
    sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot0[2]) * u_tot0[2]);
    sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot0[3]) * u_tot0[3]);
    if (has_hi) {
      sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot1[0]) * u_tot1[0]);
      sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot1[1]) * u_tot1[1]);
      sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot1[2]) * u_tot1[2]);
      sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot1[3]) * u_tot1[3]);
    }
    __syncwarp();

    const int r_in = lane >> 1;
    const int half = lane & 1;
    if (r_in < cur_cnt) {
      const int p_idx = s_pair[r_in];
      ptx_st_cs_u4(
          reinterpret_cast<uint4*>(mid + static_cast<size_t>(p_idx) * I + row0_warp) + half,
          reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
    }
    if (c_off + 16 < cnt) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
template <int DMode>
__global__ __launch_bounds__(64, 4) void q35_moe_few_grouped_down_kq(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const signed char* __restrict__ mid_q,
    const float* __restrict__ mid_scales,
    const short* __restrict__ mid_qsums,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ down_out,
    int H, int I) {
  const int u_idx = static_cast<int>(blockIdx.y);
  if (u_idx >= __ldg(num_unique)) return;

  const int base_row = static_cast<int>(blockIdx.x) * 32;
  if (base_row >= H) return;

  const int expert = __ldg(unique_experts + u_idx);
  const int beg = __ldg(bucket_offsets + u_idx);
  const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
  if (cnt <= 0) return;

  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int row0_warp = base_row + warp * 16;

  constexpr int V4_U = (DMode == 0) ? 8 : ((DMode == 1) ? 10 : 12);
  const int units = I >> 8;
  const size_t row_v4 = static_cast<size_t>(units) * V4_U;
  const size_t exp_warp0 = static_cast<size_t>(expert) * H + row0_warp;

  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_warp0 * row_v4;
  const uint4* sd_u4 = reinterpret_cast<const uint4*>(sd) + exp_warp0 * units;
  const unsigned short* bd_base = bd + exp_warp0 * static_cast<size_t>(units) * ((DMode == 2) ? 1 : 2);
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const uint4* mqs_u4 = reinterpret_cast<const uint4*>(mid_qsums);

  __shared__ int s_pair[16];
  union SharedFewDnKq {
    struct {
      alignas(16) uint4 w[2][2][16][V4_U + 1];
      alignas(16) uint4 xq[2][16][16];
      alignas(16) uint4 xqs[2][16];
      alignas(16) float xsc[2][16];
    } pipe;
    alignas(16) nv_bfloat16 s_out[2][16][16];
  };
  __shared__ SharedFewDnKq sh;

  auto load_w_warp = [&](int st, int unit) {
    const size_t u_off = static_cast<size_t>(unit) * V4_U;
    if constexpr (DMode == 0) {
      const int r_in = lane >> 3;
      const int c_in = lane & 7;
#pragma unroll
      for (int rb = 0; rb < 16; rb += 4) {
        const int r = rb + r_in;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][warp][r][c_in],
            wd_u4 + static_cast<size_t>(r) * row_v4 + u_off + c_in);
      }
    } else if constexpr (DMode == 1) {
#pragma unroll
      for (int iter = 0; iter < 5; ++iter) {
        const int idx = lane + iter * 32;
        const int r = (idx * 52429) >> 19;
        const int c = idx - r * 10;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][warp][r][c],
            wd_u4 + static_cast<size_t>(r) * row_v4 + u_off + c);
      }
    } else {
#pragma unroll
      for (int iter = 0; iter < 6; ++iter) {
        const int idx = lane + iter * 32;
        const int r = (idx * 10923) >> 17;
        const int c = idx - r * 12;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][warp][r][c],
            wd_u4 + static_cast<size_t>(r) * row_v4 + u_off + c);
      }
    }
  };

  for (int c_off = 0; c_off < cnt; c_off += 16) {
    const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
    const bool has_hi = (cur_cnt > 8);
    const int load_rows = has_hi ? 16 : 8;

    if (tid < cur_cnt) {
      s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
    }
    __syncthreads();

    auto load_stage = [&](int st, int unit) {
      load_w_warp(st, unit);
      const int total_x = load_rows * 16;
      for (int idx = tid; idx < total_x; idx += 64) {
        const int r = idx >> 4;
        const int c = idx & 15;
        uint4* dst = &sh.pipe.xq[st][r][c ^ (r & 7)];
        if (r < cur_cnt) {
          ptx_cp_async16_ca(
              dst, mq_u4 + (static_cast<size_t>(s_pair[r]) * units + unit) * 16 + c);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      if (tid < load_rows) {
        if (tid < cur_cnt) {
          const int p_idx = s_pair[tid];
          ptx_cp_async4_ca(&sh.pipe.xsc[st][tid], mid_scales + static_cast<size_t>(p_idx) * units + unit);
          ptx_cp_async16_ca(&sh.pipe.xqs[st][tid], mqs_u4 + static_cast<size_t>(p_idx) * units + unit);
        } else {
          sh.pipe.xsc[st][tid] = 0.0f;
          sh.pipe.xqs[st][tid] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
      ptx_cp_commit();
    };

    float tot0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tot1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    load_stage(0, 0);
)cuda"
R"cuda(
#pragma unroll 1
    for (int unit = 0; unit < units; ++unit) {
      const int cur = unit & 1;
      const int nxt = cur ^ 1;
      if (unit + 1 < units) {
        load_stage(nxt, unit + 1);
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();

      const uint4 sc0 = __ldg(sd_u4 + static_cast<size_t>(g) * units + unit);
      const uint4 sc1 = __ldg(sd_u4 + static_cast<size_t>(g + 8) * units + unit);
      int idot0[4] = {0, 0, 0, 0};
      int idot1[4] = {0, 0, 0, 0};
      const unsigned int* w_r0 = reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][warp][g]);
      const unsigned int* w_r1 = reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][warp][g + 8]);

#pragma unroll 1
      for (int s = 0; s < 8; ++s) {
        const unsigned int sw0 = (s < 2) ? sc0.x : (s < 4 ? sc0.y : (s < 6 ? sc0.z : sc0.w));
        const unsigned int sw1 = (s < 2) ? sc1.x : (s < 4 ? sc1.y : (s < 6 ? sc1.z : sc1.w));
        const int shft = (s & 1) * 16;
        if constexpr (DMode == 2) {
          const unsigned int* seg0 = w_r0 + s * 6;
          const unsigned int* seg1 = w_r1 + s * 6;
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const unsigned int a0 = q35_load_k16_q6k(seg0, kh, t);
            const unsigned int a1 = q35_load_k16_q6k(seg1, kh, t);
            const int ws0 = static_cast<int>(static_cast<signed char>((sw0 >> (shft + kh * 8)) & 0xffu));
            const int ws1 = static_cast<int>(static_cast<signed char>((sw1 >> (shft + kh * 8)) & 0xffu));
            const int xcol = (2 * s + kh) ^ g;
            {
              const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][g][xcol])[t];
              int c0, c1, c2, c3;
              q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
              idot0[0] += c0 * ws0; idot0[1] += c1 * ws0;
              idot0[2] += c2 * ws1; idot0[3] += c3 * ws1;
            }
            if (has_hi) {
              const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][8 + g][xcol])[t];
              int c0, c1, c2, c3;
              q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
              idot1[0] += c0 * ws0; idot1[1] += c1 * ws0;
              idot1[2] += c2 * ws1; idot1[3] += c3 * ws1;
            }
          }
        } else {
          constexpr int BITS = (DMode == 0) ? 4 : 5;
          unsigned int a0, a1, a2, a3;
          q35_load_pair_kq<DMode>(w_r0 + s * BITS, t, a0, a2);
          q35_load_pair_kq<DMode>(w_r1 + s * BITS, t, a1, a3);
          const int ws0 = static_cast<int>((sw0 >> shft) & 0xffu);
          const int ws1 = static_cast<int>((sw1 >> shft) & 0xffu);
          const int col0 = (2 * s) ^ g;
          const int col1 = (2 * s + 1) ^ g;
          {
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][g][col0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][g][col1])[t];
            int c0, c1, c2, c3;
            ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            idot0[0] += c0 * ws0; idot0[1] += c1 * ws0;
            idot0[2] += c2 * ws1; idot0[3] += c3 * ws1;
          }
          if (has_hi) {
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][8 + g][col0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][8 + g][col1])[t];
            int c0, c1, c2, c3;
            ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            idot1[0] += c0 * ws0; idot1[1] += c1 * ws0;
            idot1[2] += c2 * ws1; idot1[3] += c3 * ws1;
          }
        }
      }

      if constexpr (DMode == 2) {
        const float d0 = __half2float(__ushort_as_half(bd_base[static_cast<size_t>(g) * units + unit]));
        const float d1 = __half2float(__ushort_as_half(bd_base[static_cast<size_t>(g + 8) * units + unit]));
        {
          const float ad0 = sh.pipe.xsc[cur][2 * t];
          const float ad1 = sh.pipe.xsc[cur][2 * t + 1];
          tot0[0] = fmaf(ad0 * d0, static_cast<float>(idot0[0]), tot0[0]);
          tot0[1] = fmaf(ad1 * d0, static_cast<float>(idot0[1]), tot0[1]);
          tot0[2] = fmaf(ad0 * d1, static_cast<float>(idot0[2]), tot0[2]);
          tot0[3] = fmaf(ad1 * d1, static_cast<float>(idot0[3]), tot0[3]);
        }
        if (has_hi) {
          const float ad0 = sh.pipe.xsc[cur][8 + 2 * t];
          const float ad1 = sh.pipe.xsc[cur][8 + 2 * t + 1];
          tot1[0] = fmaf(ad0 * d0, static_cast<float>(idot1[0]), tot1[0]);
          tot1[1] = fmaf(ad1 * d0, static_cast<float>(idot1[1]), tot1[1]);
          tot1[2] = fmaf(ad0 * d1, static_cast<float>(idot1[2]), tot1[2]);
          tot1[3] = fmaf(ad1 * d1, static_cast<float>(idot1[3]), tot1[3]);
        }
      } else {
        const unsigned int b0p = reinterpret_cast<const unsigned int*>(bd_base)[static_cast<size_t>(g) * units + unit];
        const unsigned int b1p = reinterpret_cast<const unsigned int*>(bd_base)[static_cast<size_t>(g + 8) * units + unit];
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&b0p));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&b1p));
        {
          const float ad0 = sh.pipe.xsc[cur][2 * t];
          const float ad1 = sh.pipe.xsc[cur][2 * t + 1];
          const uint4 qs0 = sh.pipe.xqs[cur][2 * t];
          const uint4 qs1 = sh.pipe.xqs[cur][2 * t + 1];
          tot0[0] = fmaf(ad0, fmaf(dm0.x, float(idot0[0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot0[0]);
          tot0[1] = fmaf(ad1, fmaf(dm0.x, float(idot0[1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot0[1]);
          tot0[2] = fmaf(ad0, fmaf(dm1.x, float(idot0[2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot0[2]);
          tot0[3] = fmaf(ad1, fmaf(dm1.x, float(idot0[3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot0[3]);
        }
        if (has_hi) {
          const float ad0 = sh.pipe.xsc[cur][8 + 2 * t];
          const float ad1 = sh.pipe.xsc[cur][8 + 2 * t + 1];
          const uint4 qs0 = sh.pipe.xqs[cur][8 + 2 * t];
          const uint4 qs1 = sh.pipe.xqs[cur][8 + 2 * t + 1];
          tot1[0] = fmaf(ad0, fmaf(dm0.x, float(idot1[0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot1[0]);
          tot1[1] = fmaf(ad1, fmaf(dm0.x, float(idot1[1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot1[1]);
          tot1[2] = fmaf(ad0, fmaf(dm1.x, float(idot1[2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot1[2]);
          tot1[3] = fmaf(ad1, fmaf(dm1.x, float(idot1[3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot1[3]);
        }
      }
      __syncthreads();
    }

    sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot0[0]);
    sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot0[1]);
    sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot0[2]);
    sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot0[3]);
    if (has_hi) {
      sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot1[0]);
      sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot1[1]);
      sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot1[2]);
      sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot1[3]);
    }
    __syncwarp();

    const int r_in = lane >> 1;
    const int half = lane & 1;
    if (r_in < cur_cnt) {
      const int p_idx = s_pair[r_in];
      ptx_st_cs_u4(
          reinterpret_cast<uint4*>(down_out + static_cast<size_t>(p_idx) * H + row0_warp) + half,
          reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
    }
    if (c_off + 16 < cnt) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(

// ---------------------------------------------------------------------------
// 6A. Prefill Grouped K-Quant Gate + Up + SwiGLU (Q4_K / Q5_K / Q6_K)
//     BM=64 (hot, IS_COLD=false) or BM=32 (cold, IS_COLD=true), BN=64, 4 warps.
//     Persistent 1D CTA work loop (tile/expert-major for L2 reuse, 0 empty CTAs!).
//     100%-overlapped double-buffered K_half=128 pipeline via cp.async.cg/ca!
//     INT8 TC MMA: m16n8k32.s8 (Q4_K/Q5_K) and m16n8k16.s8 (Q6_K).
//     SMEM (BM=64): 30.0 KB (Q4_K) / 32.0 KB (Q5_K) / 34.0 KB (Q6_K) => 2-3 CTAs/SM!
//     Writes coalesced uint4 BF16 mid[begin + r_loc, base_row..base_row+63].
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int GMode, int UMode, int BM, bool IS_COLD>
__global__ __launch_bounds__(128, (BM == 64) ? 2 : 3)
void q35_moe_prefill_gate_up_swiglu_kq(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned short* __restrict__ bg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned short* __restrict__ bu,
    const signed char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int N, int K, int top_k) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;
  constexpr int V4_G = (GMode == 0) ? 8 : ((GMode == 1) ? 10 : 12);
  constexpr int V4_U = (UMode == 0) ? 8 : ((UMode == 1) ? 10 : 12);
  constexpr int V4_GH = V4_G / 2;
  constexpr int V4_UH = V4_U / 2;
  constexpr int V4_MAX_H = (V4_GH > V4_UH) ? V4_GH : V4_UH;

  const int units = K >> 8;
  const size_t row_v4_g = static_cast<size_t>(units) * V4_G;
  const size_t row_v4_u = static_cast<size_t>(units) * V4_U;
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* xqs_u4 = reinterpret_cast<const uint4*>(x_qsums);

  union SharedGuKq {
    struct {
      alignas(16) uint4 w[2][64][V4_MAX_H];
      alignas(16) uint4 xq[2][BM][8];
      alignas(16) uint4 scg[2][64];
      alignas(16) uint4 scu[2][64];
      alignas(16) unsigned int big[64];
      alignas(16) unsigned int biu[64];
      alignas(16) uint4 xqs[BM];
      alignas(16) float xsc[BM];
      alignas(16) int tok[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedGuKq sh;

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) {
      sh.pipe.tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;
    }
    __syncthreads();

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_v4_g;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_v4_u;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_w_half = [&](int wst, bool is_up, int hstep) {
      const int unit = hstep >> 1;
      const int hf = hstep & 1;
      auto do_load = [&](auto mode_tag, const uint4* w_base, size_t rv4) {
        constexpr int WM = decltype(mode_tag)::value;
        constexpr int VU = (WM == 0) ? 8 : ((WM == 1) ? 10 : 12);
        constexpr int VH = VU / 2;
        const int col_off = unit * VU + hf * VH;
        if constexpr (WM == 0) {
#pragma unroll
          for (int iter = 0; iter < 2; ++iter) {
            const int idx = tid + iter * 128;
            const int r = idx >> 2;
            const int c = idx & 3;
            ptx_cp_async16_cg(
                &sh.pipe.w[wst][r][c ^ (r & 3)],
                w_base + static_cast<size_t>(r) * rv4 + col_off + c);
          }
        } else if constexpr (WM == 1) {
          for (int idx = tid; idx < 320; idx += 128) {
            const int r = (idx * 52429) >> 18;
            const int c = idx - r * 5;
            ptx_cp_async16_cg(
                &sh.pipe.w[wst][r][c],
                w_base + static_cast<size_t>(r) * rv4 + col_off + c);
          }
        } else {
#pragma unroll
          for (int iter = 0; iter < 3; ++iter) {
            const int idx = tid + iter * 128;
            const int r = (idx * 10923) >> 16;
            const int c = idx - r * 6;
            ptx_cp_async16_cg(
                &sh.pipe.w[wst][r][c],
                w_base + static_cast<size_t>(r) * rv4 + col_off + c);
          }
        }
      };
      if (!is_up) {
        do_load(q35_int_tag<GMode>{}, wg_u4, row_v4_g);
      } else {
        do_load(q35_int_tag<UMode>{}, wu_u4, row_v4_u);
      }
    };

    auto load_x_half = [&](int xst, int hstep) {
      const int unit = hstep >> 1;
      const int hf = hstep & 1;
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int tok = sh.pipe.tok[r];
        uint4* dst = &sh.pipe.xq[xst][r][c ^ (r & 7)];
        if (tok >= 0) {
          ptx_cp_async16_ca(
              dst, xq_u4 + (static_cast<size_t>(tok) * units + unit) * 16 + hf * 8 + c);
        } else {
          *dst = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    };

    auto load_sc_unit = [&](int ub, int unit) {
      if (tid < 64) {
        ptx_cp_async16_cg(
            &sh.pipe.scg[ub][tid],
            reinterpret_cast<const uint4*>(sg) + (exp_row0 + tid) * units + unit);
      } else {
        ptx_cp_async16_cg(
            &sh.pipe.scu[ub][tid - 64],
            reinterpret_cast<const uint4*>(su) + (exp_row0 + (tid - 64)) * units + unit);
      }
    };

    auto load_xmeta_bi = [&](int unit) {
      if (tid < 64) {
        if constexpr (GMode == 2) {
          sh.pipe.big[tid] = static_cast<unsigned int>(bg[(exp_row0 + tid) * units + unit]);
        } else {
          ptx_cp_async4_ca(
              &sh.pipe.big[tid],
              reinterpret_cast<const unsigned int*>(bg) + (exp_row0 + tid) * units + unit);
        }
        if constexpr (UMode == 2) {
          sh.pipe.biu[tid] = static_cast<unsigned int>(bu[(exp_row0 + tid) * units + unit]);
        } else {
          ptx_cp_async4_ca(
              &sh.pipe.biu[tid],
              reinterpret_cast<const unsigned int*>(bu) + (exp_row0 + tid) * units + unit);
        }
      } else {
        const int r = tid - 64;
        if (r < load_x_rows) {
          const int tok = sh.pipe.tok[r];
          if (tok >= 0) {
            ptx_cp_async4_ca(&sh.pipe.xsc[r], x_scales + static_cast<size_t>(tok) * units + unit);
            ptx_cp_async16_ca(&sh.pipe.xqs[r], xqs_u4 + static_cast<size_t>(tok) * units + unit);
          } else {
            sh.pipe.xsc[r] = 0.0f;
            sh.pipe.xqs[r] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    load_w_half(0, false, 0);
    load_x_half(0, 0);
    load_sc_unit(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_SLICES_MAX][4];
    float u_tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
      u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
    }

)cuda"
R"cuda(
    auto accum_half = [&](auto mode_tag, int wst, int xst, int ub, int hf, bool is_up,
                          int idot[N_SLICES_MAX][4]) {
      constexpr int WM = decltype(mode_tag)::value;
      const uint4 sc0 = is_up ? sh.pipe.scu[ub][r0] : sh.pipe.scg[ub][r0];
      const uint4 sc1 = is_up ? sh.pipe.scu[ub][r1] : sh.pipe.scg[ub][r1];
#pragma unroll 1
      for (int ls = 0; ls < 4; ++ls) {
        const int s = hf * 4 + ls;
        const unsigned int sw0 = (s < 2) ? sc0.x : (s < 4 ? sc0.y : (s < 6 ? sc0.z : sc0.w));
        const unsigned int sw1 = (s < 2) ? sc1.x : (s < 4 ? sc1.y : (s < 6 ? sc1.z : sc1.w));
        const int shft = (s & 1) * 16;
        if constexpr (WM == 2) {
          const unsigned int* seg0 = reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][r0]) + ls * 6;
          const unsigned int* seg1 = reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][r1]) + ls * 6;
#pragma unroll
          for (int kh = 0; kh < 2; ++kh) {
            const unsigned int a0 = q35_load_k16_q6k(seg0, kh, t);
            const unsigned int a1 = q35_load_k16_q6k(seg1, kh, t);
            const int ws0 = static_cast<int>(static_cast<signed char>((sw0 >> (shft + kh * 8)) & 0xffu));
            const int ws1 = static_cast<int>(static_cast<signed char>((sw1 >> (shft + kh * 8)) & 0xffu));
            const int xcol = (2 * ls + kh) ^ g;
#pragma unroll
            for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
              if (ms < n_slices) {
                const int row_x = ms * 8 + g;
                const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][row_x][xcol])[t];
                int c0, c1, c2, c3;
                q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
                idot[ms][0] += c0 * ws0; idot[ms][1] += c1 * ws0;
                idot[ms][2] += c2 * ws1; idot[ms][3] += c3 * ws1;
              }
            }
          }
        } else {
          unsigned int a0, a1, a2, a3;
          if constexpr (WM == 0) {
            q35_load_pair_kq<0>(reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r0][ls ^ (r0 & 3)]), t, a0, a2);
            q35_load_pair_kq<0>(reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r1][ls ^ (r1 & 3)]), t, a1, a3);
          } else {
            q35_load_pair_kq<1>(reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][r0]) + ls * 5, t, a0, a2);
            q35_load_pair_kq<1>(reinterpret_cast<const unsigned int*>(sh.pipe.w[wst][r1]) + ls * 5, t, a1, a3);
          }
          const int ws0 = static_cast<int>((sw0 >> shft) & 0xffu);
          const int ws1 = static_cast<int>((sw1 >> shft) & 0xffu);
          const int col0 = (2 * ls) ^ g;
          const int col1 = (2 * ls + 1) ^ g;
#pragma unroll
          for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
            if (ms < n_slices) {
              const int row_x = ms * 8 + g;
              const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][row_x][col0])[t];
              const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][row_x][col1])[t];
              int c0, c1, c2, c3;
              ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
              idot[ms][0] += c0 * ws0; idot[ms][1] += c1 * ws0;
              idot[ms][2] += c2 * ws1; idot[ms][3] += c3 * ws1;
            }
          }
        }
      }
    };

    auto fold_unit = [&](auto mode_tag, int ub, bool is_up,
                         const int idot[N_SLICES_MAX][4], float tot[N_SLICES_MAX][4]) {
      constexpr int WM = decltype(mode_tag)::value;
      const unsigned int b0p = is_up ? sh.pipe.biu[r0] : sh.pipe.big[r0];
      const unsigned int b1p = is_up ? sh.pipe.biu[r1] : sh.pipe.big[r1];
      if constexpr (WM == 2) {
        const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(b0p)));
        const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(b1p)));
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int c0_loc = ms * 8 + 2 * t;
            const float ad0 = sh.pipe.xsc[c0_loc];
            const float ad1 = sh.pipe.xsc[c0_loc + 1];
            tot[ms][0] = fmaf(ad0 * d0, static_cast<float>(idot[ms][0]), tot[ms][0]);
            tot[ms][1] = fmaf(ad1 * d0, static_cast<float>(idot[ms][1]), tot[ms][1]);
            tot[ms][2] = fmaf(ad0 * d1, static_cast<float>(idot[ms][2]), tot[ms][2]);
            tot[ms][3] = fmaf(ad1 * d1, static_cast<float>(idot[ms][3]), tot[ms][3]);
          }
        }
      } else {
        const uint4 sc0 = is_up ? sh.pipe.scu[ub][r0] : sh.pipe.scg[ub][r0];
        const uint4 sc1 = is_up ? sh.pipe.scu[ub][r1] : sh.pipe.scg[ub][r1];
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&b0p));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&b1p));
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int c0_loc = ms * 8 + 2 * t;
            const float ad0 = sh.pipe.xsc[c0_loc];
            const float ad1 = sh.pipe.xsc[c0_loc + 1];
            const uint4 qs0 = sh.pipe.xqs[c0_loc];
            const uint4 qs1 = sh.pipe.xqs[c0_loc + 1];
            tot[ms][0] = fmaf(ad0, fmaf(dm0.x, float(idot[ms][0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot[ms][0]);
            tot[ms][1] = fmaf(ad1, fmaf(dm0.x, float(idot[ms][1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot[ms][1]);
            tot[ms][2] = fmaf(ad0, fmaf(dm1.x, float(idot[ms][2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot[ms][2]);
            tot[ms][3] = fmaf(ad1, fmaf(dm1.x, float(idot[ms][3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot[ms][3]);
          }
        }
      }
    };

    using GTag = q35_int_tag<GMode>;
    using UTag = q35_int_tag<UMode>;

#pragma unroll 1
    for (int unit = 0; unit < units; ++unit) {
      const int ub = unit & 1;
      int ig[N_SLICES_MAX][4], iu[N_SLICES_MAX][4];
#pragma unroll
      for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
        ig[ms][0] = ig[ms][1] = ig[ms][2] = ig[ms][3] = 0;
        iu[ms][0] = iu[ms][1] = iu[ms][2] = iu[ms][3] = 0;
      }

      // Half 0 (K=0..127)
      {
        const int hstep = unit * 2;
        load_w_half(1, true, hstep);
        ptx_cp_commit();
        load_x_half(1, hstep + 1);
        load_xmeta_bi(unit);
        ptx_cp_commit();

        accum_half(GTag{}, 0, 0, ub, 0, false, ig);
        ptx_cp_wait<1>();
        __syncthreads();

        load_w_half(0, false, hstep + 1);
        ptx_cp_commit();

        accum_half(UTag{}, 1, 0, ub, 0, true, iu);
        ptx_cp_wait<0>();
        __syncthreads();
      }
      // Half 1 (K=128..255)
      {
        const int hstep = unit * 2 + 1;
        const bool has_nxt = (unit + 1 < units);
        load_w_half(1, true, hstep);
        ptx_cp_commit();
        if (has_nxt) {
          load_x_half(0, hstep + 1);
          load_sc_unit(ub ^ 1, unit + 1);
          ptx_cp_commit();
        }

        accum_half(GTag{}, 0, 1, ub, 1, false, ig);
        fold_unit(GTag{}, ub, false, ig, g_tot);

        if (has_nxt) ptx_cp_wait<1>();
        else ptx_cp_wait<0>();
        __syncthreads();

        if (has_nxt) {
          load_w_half(0, false, hstep + 1);
          ptx_cp_commit();
        }

        accum_half(UTag{}, 1, 1, ub, 1, true, iu);
        fold_unit(UTag{}, ub, true, iu, u_tot);

        if (has_nxt) ptx_cp_wait<0>();
        __syncthreads();
      }
    }

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s0][0]) * u_tot[s0][0]);
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s0][1]) * u_tot[s0][1]);
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s0][2]) * u_tot[s0][2]);
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s0][3]) * u_tot[s0][3]);
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s1][0]) * u_tot[s1][0]);
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s1][1]) * u_tot[s1][1]);
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s1][2]) * u_tot[s1][2]);
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s1][3]) * u_tot[s1][3]);
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 6B. Prefill Grouped K-Quant Down Projection (Q4_K / Q5_K / Q6_K)
//     BM=64 (hot, IS_COLD=false) or BM=32 (cold, IS_COLD=true), BN=64, 4 warps.
//     Persistent 1D CTA work loop (tile-major: tile = work / nb_total,
//     nb = work % nb_total -> keeps mid_q hot in L2, 0 empty CTAs!).
//     Coalesced streaming ptx_st_cs_u4 BF16 writes to down_out[begin + r, N].
//     SMEM (BM=64): 29.0 KB (Q4_K) / 31.0 KB (Q5_K) / 33.0 KB (Q6_K) => 2-3 CTAs/SM!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int DMode, int BM, bool IS_COLD>
__global__ __launch_bounds__(
    128,
    (BM == 64) ? ((DMode == 2) ? 2 : 3) : ((DMode == 2) ? 3 : 4))
void q35_moe_prefill_down_kq(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const signed char* __restrict__ mid_q,
    const float* __restrict__ mid_scales,
    const short* __restrict__ mid_qsums,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;
  constexpr int V4_U = (DMode == 0) ? 8 : ((DMode == 1) ? 10 : 12);
  constexpr int V4_H = V4_U / 2;

  const int units = K >> 8;
  const int total_hsteps = units * 2;
  const size_t row_v4 = static_cast<size_t>(units) * V4_U;
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const uint4* mqs_u4 = reinterpret_cast<const uint4*>(mid_qsums);

  union SharedDnKq {
    struct {
      alignas(16) uint4 w[2][64][V4_H];
      alignas(16) uint4 xq[2][BM][8];
      alignas(16) uint4 sc[2][64];
      alignas(16) unsigned int bi[2][64];
      alignas(16) uint4 xqs[2][BM];
      alignas(16) float xsc[2][BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnKq sh;

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_v4;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

  auto load_half = [&](int st, int hstep) {
    const int unit = hstep >> 1;
    const int hf = hstep & 1;
    const int col_off = unit * V4_U + hf * V4_H;
    if constexpr (DMode == 0) {
#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 128;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c ^ (r & 3)],
            wd_u4 + static_cast<size_t>(r) * row_v4 + col_off + c);
      }
    } else if constexpr (DMode == 1) {
      for (int idx = tid; idx < 320; idx += 128) {
        const int r = (idx * 52429) >> 18;
        const int c = idx - r * 5;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c],
            wd_u4 + static_cast<size_t>(r) * row_v4 + col_off + c);
      }
    } else {
#pragma unroll
      for (int iter = 0; iter < 3; ++iter) {
        const int idx = tid + iter * 128;
        const int r = (idx * 10923) >> 16;
        const int c = idx - r * 6;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][r][c],
            wd_u4 + static_cast<size_t>(r) * row_v4 + col_off + c);
      }
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
      const int r = idx >> 3;
      const int c = idx & 7;
      uint4* dst = &sh.pipe.xq[st][r][c ^ (r & 7)];
      if (r < cnt) {
        ptx_cp_async16_ca(
            dst, mq_u4 + (static_cast<size_t>(begin + r) * units + unit) * 16 + hf * 8 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    if (hf == 0) {
      const int ub = unit & 1;
      if (tid < 64) {
        ptx_cp_async16_cg(
            &sh.pipe.sc[ub][tid],
            reinterpret_cast<const uint4*>(sd) + (exp_row0 + tid) * units + unit);
        if constexpr (DMode == 2) {
          sh.pipe.bi[ub][tid] = static_cast<unsigned int>(bd[(exp_row0 + tid) * units + unit]);
        } else {
          ptx_cp_async4_ca(
              &sh.pipe.bi[ub][tid],
              reinterpret_cast<const unsigned int*>(bd) + (exp_row0 + tid) * units + unit);
        }
      } else {
        const int r = tid - 64;
        if (r < load_x_rows) {
          if (r < cnt) {
            ptx_cp_async4_ca(
                &sh.pipe.xsc[ub][r],
                mid_scales + static_cast<size_t>(begin + r) * units + unit);
            ptx_cp_async16_ca(
                &sh.pipe.xqs[ub][r],
                mqs_u4 + static_cast<size_t>(begin + r) * units + unit);
          } else {
            sh.pipe.xsc[ub][r] = 0.0f;
            sh.pipe.xqs[ub][r] = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    }
    ptx_cp_commit();
  };

  load_half(0, 0);

  float tot[N_SLICES_MAX][4];
#pragma unroll
  for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

)cuda"
R"cuda(
  int idot[N_SLICES_MAX][4];
#pragma unroll 1
  for (int hstep = 0; hstep < total_hsteps; ++hstep) {
    const int cur = hstep & 1;
    const int nxt = cur ^ 1;
    const int unit = hstep >> 1;
    const int hf = hstep & 1;
    const int ub = unit & 1;

    if (hstep + 1 < total_hsteps) {
      load_half(nxt, hstep + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

    if (hf == 0) {
#pragma unroll
      for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
        idot[ms][0] = idot[ms][1] = idot[ms][2] = idot[ms][3] = 0;
      }
    }

    const uint4 sc0 = sh.pipe.sc[ub][r0];
    const uint4 sc1 = sh.pipe.sc[ub][r1];
#pragma unroll 1
    for (int ls = 0; ls < 4; ++ls) {
      const int s = hf * 4 + ls;
      const unsigned int sw0 = (s < 2) ? sc0.x : (s < 4 ? sc0.y : (s < 6 ? sc0.z : sc0.w));
      const unsigned int sw1 = (s < 2) ? sc1.x : (s < 4 ? sc1.y : (s < 6 ? sc1.z : sc1.w));
      const int shft = (s & 1) * 16;
      if constexpr (DMode == 2) {
        const unsigned int* seg0 = reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][r0]) + ls * 6;
        const unsigned int* seg1 = reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][r1]) + ls * 6;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
          const unsigned int a0 = q35_load_k16_q6k(seg0, kh, t);
          const unsigned int a1 = q35_load_k16_q6k(seg1, kh, t);
          const int ws0 = static_cast<int>(static_cast<signed char>((sw0 >> (shft + kh * 8)) & 0xffu));
          const int ws1 = static_cast<int>(static_cast<signed char>((sw1 >> (shft + kh * 8)) & 0xffu));
          const int xcol = (2 * ls + kh) ^ g;
#pragma unroll
          for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
            if (ms < n_slices) {
              const int row_x = ms * 8 + g;
              const unsigned int b = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][row_x][xcol])[t];
              int c0, c1, c2, c3;
              q35_mma_m16n8k16_s8_z(a0, a1, b, c0, c1, c2, c3);
              idot[ms][0] += c0 * ws0; idot[ms][1] += c1 * ws0;
              idot[ms][2] += c2 * ws1; idot[ms][3] += c3 * ws1;
            }
          }
        }
      } else {
        unsigned int a0, a1, a2, a3;
        if constexpr (DMode == 0) {
          q35_load_pair_kq<0>(reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][ls ^ (r0 & 3)]), t, a0, a2);
          q35_load_pair_kq<0>(reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][ls ^ (r1 & 3)]), t, a1, a3);
        } else {
          q35_load_pair_kq<1>(reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][r0]) + ls * 5, t, a0, a2);
          q35_load_pair_kq<1>(reinterpret_cast<const unsigned int*>(sh.pipe.w[cur][r1]) + ls * 5, t, a1, a3);
        }
        const int ws0 = static_cast<int>((sw0 >> shft) & 0xffu);
        const int ws1 = static_cast<int>((sw1 >> shft) & 0xffu);
        const int col0 = (2 * ls) ^ g;
        const int col1 = (2 * ls + 1) ^ g;
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int row_x = ms * 8 + g;
            const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][row_x][col0])[t];
            const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][row_x][col1])[t];
            int c0, c1, c2, c3;
            ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            idot[ms][0] += c0 * ws0; idot[ms][1] += c1 * ws0;
            idot[ms][2] += c2 * ws1; idot[ms][3] += c3 * ws1;
          }
        }
      }
    }

    if (hf == 1) {
      const unsigned int b0p = sh.pipe.bi[ub][r0];
      const unsigned int b1p = sh.pipe.bi[ub][r1];
      if constexpr (DMode == 2) {
        const float d0 = __half2float(__ushort_as_half(static_cast<unsigned short>(b0p)));
        const float d1 = __half2float(__ushort_as_half(static_cast<unsigned short>(b1p)));
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int c0_loc = ms * 8 + 2 * t;
            const float ad0 = sh.pipe.xsc[ub][c0_loc];
            const float ad1 = sh.pipe.xsc[ub][c0_loc + 1];
            tot[ms][0] = fmaf(ad0 * d0, static_cast<float>(idot[ms][0]), tot[ms][0]);
            tot[ms][1] = fmaf(ad1 * d0, static_cast<float>(idot[ms][1]), tot[ms][1]);
            tot[ms][2] = fmaf(ad0 * d1, static_cast<float>(idot[ms][2]), tot[ms][2]);
            tot[ms][3] = fmaf(ad1 * d1, static_cast<float>(idot[ms][3]), tot[ms][3]);
          }
        }
      } else {
        const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&b0p));
        const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&b1p));
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int c0_loc = ms * 8 + 2 * t;
            const float ad0 = sh.pipe.xsc[ub][c0_loc];
            const float ad1 = sh.pipe.xsc[ub][c0_loc + 1];
            const uint4 qs0 = sh.pipe.xqs[ub][c0_loc];
            const uint4 qs1 = sh.pipe.xqs[ub][c0_loc + 1];
            tot[ms][0] = fmaf(ad0, fmaf(dm0.x, float(idot[ms][0]), -dm0.y * float(q35_min_dot8(sc0, qs0))), tot[ms][0]);
            tot[ms][1] = fmaf(ad1, fmaf(dm0.x, float(idot[ms][1]), -dm0.y * float(q35_min_dot8(sc0, qs1))), tot[ms][1]);
            tot[ms][2] = fmaf(ad0, fmaf(dm1.x, float(idot[ms][2]), -dm1.y * float(q35_min_dot8(sc1, qs0))), tot[ms][2]);
            tot[ms][3] = fmaf(ad1, fmaf(dm1.x, float(idot[ms][3]), -dm1.y * float(q35_min_dot8(sc1, qs1))), tot[ms][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0]);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1]);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2]);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3]);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0]);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1]);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2]);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3]);
      }
      __syncwarp();
      const int r_in = lane >> 1;
      const int half = lane & 1;
      const int r_loc = pass * 16 + r_in;
      if (r_loc < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncwarp();
    }
  }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 7A. Prefill Grouped NVFP4 Gate + Up + SwiGLU — Blackwell Native FP4 MMA (m16n8k64)
//     BM=64 (hot) or BM=32 (cold), BN=64, BK=64, 4 warps (128 thr).
//     Persistent 1D CTA work loop (0 empty CTAs!).
//     SMEM = 9.5 KB (BM=64) / 7.1 KB (BM=32) => 4-6 CTAs/SM!
//     Applies per-row dynamic inv_g[tok] * outer_scale[expert] in FP32!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, 4) void q35_moe_prefill_gate_up_swiglu_fp4(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    const unsigned char* __restrict__ x_fp4,
    const unsigned char* __restrict__ x_fp4_sc,
    const float* __restrict__ x_inv_g,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int N, int K, int top_k, int g_outer_len, int u_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;
  const int xsw = (g >> 2) & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedGuFp4 {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 xq[2][BM][2];
      alignas(16) unsigned int wsc[2][64];
      alignas(16) unsigned int xsc[2][BM];
      alignas(16) int tok[BM];
      alignas(16) float xinv[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedGuFp4 sh;

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 5;
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(x_fp4);
  const unsigned int* xsc_u32 = reinterpret_cast<const unsigned int*>(x_fp4_sc);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) {
      const int tk = (tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;
      sh.pipe.tok[tid] = tk;
      sh.pipe.xinv[tid] = (tk >= 0) ? x_inv_g[tk] : 0.0f;
    }
    __syncthreads();

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg) + exp_row0 * n_steps;
    const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_w = [&](int wst, const uint4* wb, const unsigned int* sb, int step) {
      const int r = tid >> 1;
      const int c = tid & 1;
      ptx_cp_async16_cg(&sh.pipe.w[wst][r][c ^ ((r >> 2) & 1)], wb + static_cast<size_t>(r) * row_w_u4 + step * 2 + c);
      if (tid < 64) {
        ptx_cp_async4_ca(&sh.pipe.wsc[wst][tid], sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    auto load_x = [&](int xst, int step) {
      const int total_x = load_x_rows * 2;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 1;
        const int c = idx & 1;
        const int tk = sh.pipe.tok[r];
        uint4* dst = &sh.pipe.xq[xst][r][c ^ ((r >> 2) & 1)];
        if (tk >= 0) ptx_cp_async16_ca(dst, xq_u4 + static_cast<size_t>(tk) * row_w_u4 + step * 2 + c);
        else *dst = make_uint4(0u, 0u, 0u, 0u);
      }
      if (tid < load_x_rows) {
        const int tk = sh.pipe.tok[tid];
        if (tk >= 0) ptx_cp_async4_ca(&sh.pipe.xsc[xst][tid], xsc_u32 + static_cast<size_t>(tk) * n_steps + step);
        else sh.pipe.xsc[xst][tid] = 0u;
      }
    };

    load_w(0, wg_u4, sg_u32, 0);
    load_x(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_SLICES_MAX][4];
    float u_tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
      u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
    }

    auto compute_fp4 = [&](int wst, int xst, float tot[N_SLICES_MAX][4]) {
      const unsigned int a0 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r0][0 ^ sw0])[t];
      const unsigned int a1 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r1][0 ^ sw1])[t];
      const unsigned int a2 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r0][1 ^ sw0])[t];
      const unsigned int a3 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[wst][r1][1 ^ sw1])[t];
      const unsigned int sa = sh.pipe.wsc[wst][r0 + (t & 1) * 8];
#pragma unroll
      for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
        if (ms < n_slices) {
          const int rx = ms * 8 + g;
          const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][rx][0 ^ xsw])[t];
          const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[xst][rx][1 ^ xsw])[t];
          const unsigned int sb = sh.pipe.xsc[xst][rx];
          q35_mma_fp4(tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3], a0, a1, a2, a3, b0, b1, sa, sb);
        }
      }
    };

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur_x = step & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (step + 1 < n_steps);

      load_w(1, wu_u4, su_u32, step);
      ptx_cp_commit();
      if (has_nxt) {
        load_x(nxt_x, step + 1);
        ptx_cp_commit();
      }

      compute_fp4(0, cur_x, g_tot);

      if (has_nxt) ptx_cp_wait<1>();
      else ptx_cp_wait<0>();
      __syncthreads();

      if (has_nxt) {
        load_w(0, wg_u4, sg_u32, step + 1);
        ptx_cp_commit();
      }

      compute_fp4(1, cur_x, u_tot);

      if (has_nxt) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }

    const float go = q35_load_outer(g_outer, g_outer_len, expert);
    const float uo = q35_load_outer(u_outer, u_outer_len, expert);
    float ig0[N_SLICES_MAX], ig1[N_SLICES_MAX];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      if (ms < n_slices) {
        ig0[ms] = sh.pipe.xinv[ms * 8 + 2 * t];
        ig1[ms] = sh.pipe.xinv[ms * 8 + 2 * t + 1];
      }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        const float sg0 = ig0[s0] * go, su0 = ig0[s0] * uo;
        const float sg1 = ig1[s0] * go, su1 = ig1[s0] * uo;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s0][0] * sg0) * (u_tot[s0][0] * su0));
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s0][1] * sg1) * (u_tot[s0][1] * su1));
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s0][2] * sg0) * (u_tot[s0][2] * su0));
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s0][3] * sg1) * (u_tot[s0][3] * su1));
        if (s1 < n_slices) {
          const float hsg0 = ig0[s1] * go, hsu0 = ig0[s1] * uo;
          const float hsg1 = ig1[s1] * go, hsu1 = ig1[s1] * uo;
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s1][0] * hsg0) * (u_tot[s1][0] * hsu0));
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s1][1] * hsg1) * (u_tot[s1][1] * hsu1));
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s1][2] * hsg0) * (u_tot[s1][2] * hsu0));
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s1][3] * hsg1) * (u_tot[s1][3] * hsu1));
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 7B. Prefill Grouped NVFP4 Down Projection — Blackwell Native FP4 MMA (m16n8k64)
//     Non-persistent 2D grid dim3(N / 64, max_bucket) + coalesced streaming
//     ptx_st_cs_u4 BF16 writes to down_out[begin + r, N].
//     Grid: dim3(N / 64, max_bucket, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, 4) void q35_moe_prefill_down_fp4(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const unsigned char* __restrict__ mid_fp4,
    const unsigned char* __restrict__ mid_fp4_sc,
    const float* __restrict__ mid_inv_g,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K, int d_outer_len) {
  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int tile_local = static_cast<int>(blockIdx.y);
  if (tile_local >= bucket_count) return;
  const int tile_idx = bucket_start + tile_local;
  const int expert = tile_expert[tile_idx];
  const int begin = tile_begin[tile_idx];
  const int end = tile_end[tile_idx];
  const int cnt = end - begin;
  if (cnt <= 0) return;

  const int base_row = static_cast<int>(blockIdx.x) * 64;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;
  const int xsw = (g >> 2) & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedDnFp4 {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 xq[2][BM][2];
      alignas(16) unsigned int wsc[2][64];
      alignas(16) unsigned int xsc[2][BM];
      alignas(16) float xinv[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnFp4 sh;

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 5;
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_fp4);
  const unsigned int* msc_u32 = reinterpret_cast<const unsigned int*>(mid_fp4_sc);

  if (tid < BM) {
    sh.pipe.xinv[tid] = (tid < cnt) ? mid_inv_g[begin + tid] : 0.0f;
  }

  const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
  const unsigned int* sd_u32 = reinterpret_cast<const unsigned int*>(sd) + exp_row0 * n_steps;
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
    const int r = tid >> 1;
    const int c = tid & 1;
    ptx_cp_async16_cg(&sh.pipe.w[st][r][c ^ ((r >> 2) & 1)], wd_u4 + static_cast<size_t>(r) * row_w_u4 + step * 2 + c);
    if (tid < 64) {
      ptx_cp_async4_ca(&sh.pipe.wsc[st][tid], sd_u32 + static_cast<size_t>(tid) * n_steps + step);
    }
    const int total_x = load_x_rows * 2;
    for (int idx = tid; idx < total_x; idx += 128) {
      const int rx = idx >> 1;
      const int cx = idx & 1;
      uint4* dst = &sh.pipe.xq[st][rx][cx ^ ((rx >> 2) & 1)];
      if (rx < cnt) ptx_cp_async16_ca(dst, mq_u4 + static_cast<size_t>(begin + rx) * row_w_u4 + step * 2 + cx);
      else *dst = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < load_x_rows) {
      if (tid < cnt) ptx_cp_async4_ca(&sh.pipe.xsc[st][tid], msc_u32 + static_cast<size_t>(begin + tid) * n_steps + step);
      else sh.pipe.xsc[st][tid] = 0u;
    }
    ptx_cp_commit();
  };

  load_stage(0, 0);

  float tot[N_SLICES_MAX][4];
#pragma unroll
  for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < n_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_steps) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

    const unsigned int a0 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][0 ^ sw0])[t];
    const unsigned int a1 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][0 ^ sw1])[t];
    const unsigned int a2 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][1 ^ sw0])[t];
    const unsigned int a3 = reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][1 ^ sw1])[t];
    const unsigned int sa = sh.pipe.wsc[cur][r0 + (t & 1) * 8];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      if (ms < n_slices) {
        const int rx = ms * 8 + g;
        const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][0 ^ xsw])[t];
        const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.xq[cur][rx][1 ^ xsw])[t];
        const unsigned int sb = sh.pipe.xsc[cur][rx];
        q35_mma_fp4(tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3], a0, a1, a2, a3, b0, b1, sa, sb);
      }
    }
    __syncthreads();
  }

  const float dout = q35_load_outer(d_outer, d_outer_len, expert);
  float ig0[N_SLICES_MAX], ig1[N_SLICES_MAX];
#pragma unroll
  for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
    if (ms < n_slices) {
      ig0[ms] = sh.pipe.xinv[ms * 8 + 2 * t] * dout;
      ig1[ms] = sh.pipe.xinv[ms * 8 + 2 * t + 1] * dout;
    }
  }
  __syncthreads();

  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0] * ig0[s0]);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1] * ig1[s0]);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2] * ig0[s0]);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3] * ig1[s0]);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0] * ig0[s1]);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1] * ig1[s1]);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2] * ig0[s1]);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3] * ig1[s1]);
      }
      __syncwarp();
      const int r_in = lane >> 1;
      const int half = lane & 1;
      const int r_loc = pass * 16 + r_in;
      if (r_loc < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncwarp();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 8A. Prefill Grouped NVFP4 Gate + Up + SwiGLU — BF16 TC Fallback (cc < 12)
//     BM=64 (hot) or BM=32 (cold), BN=64, BK=64, 4 warps (128 thr).
//     Persistent 1D CTA work loop (0 empty CTAs!).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4) void q35_moe_prefill_gate_up_swiglu_nvfp4_bf16(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const float* __restrict__ g_outer,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const float* __restrict__ u_outer,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int N, int K, int top_k, int g_outer_len, int u_outer_len) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  union SharedGuNv {
    struct {
      alignas(16) uint4 w[2][64][2];
      alignas(16) uint4 x[2][BM][8];
      alignas(16) unsigned int sc[2][64];
      alignas(16) int tok[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedGuNv sh;
#if !Q35_HAS_HW_FP4_CVT
  __shared__ unsigned int s_lut[256];
  s_lut[tid] = q35_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  s_lut[tid + 128] = q35_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid + 128));
  __syncthreads();
#endif

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 5;
  const size_t row_x_u4 = static_cast<size_t>(K) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) sh.pipe.tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;
    __syncthreads();

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg) + exp_row0 * n_steps;
    const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su) + exp_row0 * n_steps;
    const int n_slices = (cnt + 7) >> 3;
    const int load_x_rows = n_slices * 8;

    auto load_w = [&](int wst, const uint4* wb, const unsigned int* sb, int step) {
      const int r = tid >> 1;
      const int c = tid & 1;
      ptx_cp_async16_cg(&sh.pipe.w[wst][r][c ^ ((r >> 2) & 1)], wb + static_cast<size_t>(r) * row_w_u4 + step * 2 + c);
      if (tid < 64) ptx_cp_async4_ca(&sh.pipe.sc[wst][tid], sb + static_cast<size_t>(tid) * n_steps + step);
    };

    auto load_x = [&](int xst, int step) {
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int tk = sh.pipe.tok[r];
        uint4* dst = &sh.pipe.x[xst][r][c ^ ((r & 3) << 1)];
        if (tk >= 0) ptx_cp_async16_ca(dst, x_u4 + static_cast<size_t>(tk) * row_x_u4 + step * 8 + c);
        else *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    };

    load_w(0, wg_u4, sg_u32, 0);
    load_x(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_SLICES_MAX][4], u_tot[N_SLICES_MAX][4];
#pragma unroll
    for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
      g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
      u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
    }

    auto compute_mat = [&](int wst, int xst, float tot[N_SLICES_MAX][4]) {
      const unsigned int sc_w0 = sh.pipe.sc[wst][r0];
      const unsigned int sc_w1 = sh.pipe.sc[wst][r1];
#pragma unroll 1
      for (int lg2 = 0; lg2 < 2; ++lg2) {
        const float2 sf0 = q35_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
        const float2 sf1 = q35_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
        const unsigned short* wp0 = reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r0][lg2 ^ sw0]);
        const unsigned short* wp1 = reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r1][lg2 ^ sw1]);
#pragma unroll 1
        for (int sub = 0; sub < 2; ++sub) {
          const int lg = lg2 * 2 + sub;
          const unsigned short w0 = wp0[sub * 4 + t];
          const unsigned short w1 = wp1[sub * 4 + t];
#if Q35_HAS_HW_FP4_CVT
          const unsigned int a0 = q35_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
          const unsigned int a2 = q35_fast_e2m1x2_to_bf16x2(w0 >> 8);
          const unsigned int a1 = q35_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
          const unsigned int a3 = q35_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
          const unsigned int a0 = s_lut[w0 & 0xFFu];
          const unsigned int a2 = s_lut[w0 >> 8];
          const unsigned int a1 = s_lut[w1 & 0xFFu];
          const unsigned int a3 = s_lut[w1 >> 8];
#endif
          const float sc0 = (sub == 0) ? sf0.x : sf0.y;
          const float sc1 = (sub == 0) ? sf1.x : sf1.y;
          const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
          const int x_hf = t & 1;
#pragma unroll
          for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
            if (ms < n_slices) {
              const int rx = ms * 8 + g;
              const uint2 xv = reinterpret_cast<const uint2*>(&sh.pipe.x[xst][rx][x_col])[x_hf];
              float d0, d1, d2, d3;
              ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
              tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
              tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
              tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
              tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
            }
          }
        }
      }
    };

#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur_x = step & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (step + 1 < n_steps);
      load_w(1, wu_u4, su_u32, step);
      ptx_cp_commit();
      if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }
      compute_mat(0, cur_x, g_tot);
      if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
      __syncthreads();
      if (has_nxt) { load_w(0, wg_u4, sg_u32, step + 1); ptx_cp_commit(); }
      compute_mat(1, cur_x, u_tot);
      if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();

    const float go = q35_load_outer(g_outer, g_outer_len, expert);
    const float uo = q35_load_outer(u_outer, u_outer_len, expert);
    const int w_col0 = base_row + warp * 16;
    const int n_passes = (cnt + 15) >> 4;
#pragma unroll
    for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s0][0] * go) * (u_tot[s0][0] * uo));
        sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s0][1] * go) * (u_tot[s0][1] * uo));
        sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s0][2] * go) * (u_tot[s0][2] * uo));
        sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s0][3] * go) * (u_tot[s0][3] * uo));
        if (s1 < n_slices) {
          sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(q35_silu(g_tot[s1][0] * go) * (u_tot[s1][0] * uo));
          sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(q35_silu(g_tot[s1][1] * go) * (u_tot[s1][1] * uo));
          sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(q35_silu(g_tot[s1][2] * go) * (u_tot[s1][2] * uo));
          sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(q35_silu(g_tot[s1][3] * go) * (u_tot[s1][3] * uo));
        }
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = pass * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}

)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 8B. Prefill Grouped NVFP4 Down Projection — BF16 TC Fallback (cc < 12)
//     Non-persistent 2D grid dim3(N / 64, max_bucket) + coalesced streaming
//     ptx_st_cs_u4 BF16 writes to down_out[begin + r, N].
//     Grid: dim3(N / 64, max_bucket, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, BM == 64 ? 3 : 4) void q35_moe_prefill_down_nvfp4_bf16(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const float* __restrict__ d_outer,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K, int d_outer_len) {
  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int tile_local = static_cast<int>(blockIdx.y);
  if (tile_local >= bucket_count) return;
  const int tile_idx = bucket_start + tile_local;
  const int expert = tile_expert[tile_idx];
  const int begin = tile_begin[tile_idx];
  const int end = tile_end[tile_idx];
  const int cnt = end - begin;
  if (cnt <= 0) return;

  const int base_row = static_cast<int>(blockIdx.x) * 64;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  const int sw0 = (r0 >> 2) & 1;
  const int sw1 = (r1 >> 2) & 1;

  constexpr int N_SLICES_MAX = BM / 8;
  constexpr int N_PASSES_MAX = BM / 16;

  struct StageDnNv {
    alignas(16) uint4 x[BM][8];
    alignas(16) uint4 w[64][2];
    alignas(16) unsigned int sc[64];
  };
  union SharedDnNv {
    StageDnNv st[2];
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnNv sh;
#if !Q35_HAS_HW_FP4_CVT
  __shared__ unsigned int s_lut[256];
  s_lut[tid] = q35_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  s_lut[tid + 128] = q35_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid + 128));
  __syncthreads();
#endif

  const int n_steps = K >> 6;
  const size_t row_w_u4 = static_cast<size_t>(K) >> 5;
  const size_t row_m_u4 = static_cast<size_t>(K) >> 3;
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
  const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
  const unsigned int* sd_u32 = reinterpret_cast<const unsigned int*>(sd) + exp_row0 * n_steps;
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int s_idx, int step) {
    const int r = tid >> 1;
    const int c = tid & 1;
    ptx_cp_async16_cg(&sh.st[s_idx].w[r][c ^ ((r >> 2) & 1)], wd_u4 + static_cast<size_t>(r) * row_w_u4 + step * 2 + c);
    if (tid < 64) ptx_cp_async4_ca(&sh.st[s_idx].sc[tid], sd_u32 + static_cast<size_t>(tid) * n_steps + step);
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
      const int rx = idx >> 3;
      const int cx = idx & 7;
      uint4* dst = &sh.st[s_idx].x[rx][cx ^ ((rx & 3) << 1)];
      if (rx < cnt) ptx_cp_async16_ca(dst, m_u4 + static_cast<size_t>(begin + rx) * row_m_u4 + step * 8 + cx);
      else *dst = make_uint4(0u, 0u, 0u, 0u);
    }
    ptx_cp_commit();
  };

  load_stage(0, 0);

  float tot[N_SLICES_MAX][4];
#pragma unroll
  for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < n_steps; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < n_steps) { load_stage(nxt, step + 1); ptx_cp_wait<1>(); }
    else { ptx_cp_wait<0>(); }
    __syncthreads();

    const unsigned int sc_w0 = sh.st[cur].sc[r0];
    const unsigned int sc_w1 = sh.st[cur].sc[r1];
#pragma unroll 1
    for (int lg2 = 0; lg2 < 2; ++lg2) {
      const float2 sf0 = q35_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
      const float2 sf1 = q35_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
      const unsigned short* wp0 = reinterpret_cast<const unsigned short*>(&sh.st[cur].w[r0][lg2 ^ sw0]);
      const unsigned short* wp1 = reinterpret_cast<const unsigned short*>(&sh.st[cur].w[r1][lg2 ^ sw1]);
#pragma unroll
      for (int sub = 0; sub < 2; ++sub) {
        const int lg = lg2 * 2 + sub;
        const unsigned short w0 = wp0[sub * 4 + t];
        const unsigned short w1 = wp1[sub * 4 + t];
#if Q35_HAS_HW_FP4_CVT
        const unsigned int a0 = q35_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
        const unsigned int a2 = q35_fast_e2m1x2_to_bf16x2(w0 >> 8);
        const unsigned int a1 = q35_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
        const unsigned int a3 = q35_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
        const unsigned int a0 = s_lut[w0 & 0xFFu];
        const unsigned int a2 = s_lut[w0 >> 8];
        const unsigned int a1 = s_lut[w1 & 0xFFu];
        const unsigned int a3 = s_lut[w1 >> 8];
#endif
        const float sc0 = (sub == 0) ? sf0.x : sf0.y;
        const float sc1 = (sub == 0) ? sf1.x : sf1.y;
        const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
        const int x_hf = t & 1;
#pragma unroll
        for (int ms = 0; ms < N_SLICES_MAX; ++ms) {
          if (ms < n_slices) {
            const int rx = ms * 8 + g;
            const uint2 xv = reinterpret_cast<const uint2*>(&sh.st[cur].x[rx][x_col])[x_hf];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
            tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
            tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
            tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
            tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
          }
        }
      }
    }
    __syncthreads();
  }

  const float dout = q35_load_outer(d_outer, d_outer_len, expert);
  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < N_PASSES_MAX; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = __float2bfloat16_rn(tot[s0][0] * dout);
      sh.s_out[warp][2 * t + 1][g]     = __float2bfloat16_rn(tot[s0][1] * dout);
      sh.s_out[warp][2 * t][g + 8]     = __float2bfloat16_rn(tot[s0][2] * dout);
      sh.s_out[warp][2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s0][3] * dout);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = __float2bfloat16_rn(tot[s1][0] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g]     = __float2bfloat16_rn(tot[s1][1] * dout);
        sh.s_out[warp][8 + 2 * t][g + 8]     = __float2bfloat16_rn(tot[s1][2] * dout);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = __float2bfloat16_rn(tot[s1][3] * dout);
      }
      __syncwarp();
      const int r_in = lane >> 1;
      const int half = lane & 1;
      const int r_loc = pass * 16 + r_in;
      if (r_loc < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncwarp();
    }
  }
}
)cuda"

R"cuda(
// ---------------------------------------------------------------------------
// 9. Pure BF16 Tensor Core MMA (m16n8k16.bf16, BK=64) Kernels for Q6_K (FMT=2)
//    Zero activation quantization, zero post-MMA IMADs, zero idot registers,
//    branchless 1-LDS.128 + SHFL + __funnelshift_r Q6_K -> BF16x2 dequant.
// ---------------------------------------------------------------------------
template <int KG>
__device__ __forceinline__ void q35_q6k_shfl_group(
    const uint4& wv, int base_lane,
    unsigned int& p0, unsigned int& p1, unsigned int& p2) {
  if constexpr (KG == 0) {
    p0 = __shfl_sync(0xffffffffu, wv.x, base_lane + 0);
    p1 = __shfl_sync(0xffffffffu, wv.y, base_lane + 0);
    p2 = __shfl_sync(0xffffffffu, wv.z, base_lane + 0);
  } else if constexpr (KG == 1) {
    p0 = __shfl_sync(0xffffffffu, wv.w, base_lane + 0);
    p1 = __shfl_sync(0xffffffffu, wv.x, base_lane + 1);
    p2 = __shfl_sync(0xffffffffu, wv.y, base_lane + 1);
  } else if constexpr (KG == 2) {
    p0 = __shfl_sync(0xffffffffu, wv.z, base_lane + 1);
    p1 = __shfl_sync(0xffffffffu, wv.w, base_lane + 1);
    p2 = __shfl_sync(0xffffffffu, wv.x, base_lane + 2);
  } else {
    p0 = __shfl_sync(0xffffffffu, wv.y, base_lane + 2);
    p1 = __shfl_sync(0xffffffffu, wv.z, base_lane + 2);
    p2 = __shfl_sync(0xffffffffu, wv.w, base_lane + 2);
  }
}

__device__ __forceinline__ void q35_q6k_unpack_bf16x4(
    unsigned int p0, unsigned int p1, unsigned int p2,
    int t, float scale,
    unsigned int& b0, unsigned int& b1) {
  const unsigned int lo_a = (t == 3) ? p1 : p0;
  const unsigned int lo_b = (t == 3) ? p2 : p1;
  const unsigned int hi_a = (t >= 2) ? p2 : p1;
  const unsigned int hi_b = (t >= 2) ? 0u : p2;
  const unsigned int u_lo = __funnelshift_r(lo_a, lo_b, (t * 12) & 31);
  const unsigned int u_hi = __funnelshift_r(hi_a, hi_b, (16 + t * 12) & 31);

  const float f0 = (__uint_as_float((u_lo & 0x3Fu) | 0x4B000000u) - 8388640.0f) * scale;
  const float f1 = (__uint_as_float(((u_lo >> 6) & 0x3Fu) | 0x4B000000u) - 8388640.0f) * scale;
  const float f2 = (__uint_as_float((u_hi & 0x3Fu) | 0x4B000000u) - 8388640.0f) * scale;
  const float f3 = (__uint_as_float(((u_hi >> 6) & 0x3Fu) | 0x4B000000u) - 8388640.0f) * scale;

  const __nv_bfloat162 bf0 = __floats2bfloat162_rn(f0, f1);
  const __nv_bfloat162 bf1 = __floats2bfloat162_rn(f2, f3);
  b0 = *reinterpret_cast<const unsigned int*>(&bf0);
  b1 = *reinterpret_cast<const unsigned int*>(&bf1);
}

// ---------------------------------------------------------------------------
// 9A. Few-Row (M = 2..16) Grouped Q6_K Gate + Up + SwiGLU — Pure BF16 TC MMA
//     BM=16, BN=64, BK=128, 4 warps (128 thr), persistent 1D grid (0 empty CTAs!).
//     96B contiguous DRAM bursts per row (384 uint4 = 3 x 128 thr, 0 idle thr),
//     half the barriers/cp.async waits vs BK=64.
//     SMEM: 21.63 KB => 4 CTAs/SM (16 warps/SM, 2x occupancy vs INT8 few_grouped!).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void q35_moe_few_grouped_gate_up_swiglu_q6k_bf16(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned short* __restrict__ bg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned short* __restrict__ bu,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ pair_tokens,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ mid,
    int I, int H) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int base_lane = lane & ~3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  // 64 rows x 6 uint4 = 384 uint4 = 3 full iterations of 128 threads (0 idle).
  const int rw0 = (tid * 10923) >> 16;
  const int cw0 = tid - rw0 * 6;
  const int hf0 = (cw0 >= 3) ? 1 : 0;
  const int ci0 = cw0 - hf0 * 3;
  const int rw1 = ((tid + 128) * 10923) >> 16;
  const int cw1 = (tid + 128) - rw1 * 6;
  const int hf1 = (cw1 >= 3) ? 1 : 0;
  const int ci1 = cw1 - hf1 * 3;
  const int rw2 = ((tid + 256) * 10923) >> 16;
  const int cw2 = (tid + 256) - rw2 * 6;
  const int hf2 = (cw2 >= 3) ? 1 : 0;
  const int ci2 = cw2 - hf2 * 3;

  const int rx_ld = tid >> 3;
  const int cx_ld = tid & 7;
  const int cx_sw = cx_ld ^ (rx_ld & 7);

  const int n_steps = H >> 7;
  const int units = H >> 8;
  const size_t row_w_u4 = static_cast<size_t>(n_steps) * 6;
  const size_t row_x_u4 = static_cast<size_t>(H) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  __shared__ int s_tok[16];
  __shared__ int s_pair[16];
  union SharedFewGuQ6k {
    struct {
      alignas(16) uint4 x[2][16][2][8];
      alignas(16) uint4 w[2][2][64][3];
      alignas(16) uint2 sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewGuQ6k sh;

  const int n_unique = __ldg(num_unique);
  const int n_blocks = I >> 6;
  const int total_work = n_unique * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * I + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const uint2* sg_u2 = reinterpret_cast<const uint2*>(sg) + exp_row0 * n_steps;
    const uint2* su_u2 = reinterpret_cast<const uint2*>(su) + exp_row0 * n_steps;
    const unsigned short* bg_r0 = bg + (exp_row0 + r0) * units;
    const unsigned short* bg_r1 = bg + (exp_row0 + r1) * units;
    const unsigned short* bu_r0 = bu + (exp_row0 + r0) * units;
    const unsigned short* bu_r1 = bu + (exp_row0 + r1) * units;

    auto load_w = [&](int wst, const uint4* wb, const uint2* sb, int step) {
      const int col_off = step * 6;
      ptx_cp_async16_cg(
          &sh.pipe.w[wst][hf0][rw0][ci0],
          wb + static_cast<size_t>(rw0) * row_w_u4 + col_off + cw0);
      ptx_cp_async16_cg(
          &sh.pipe.w[wst][hf1][rw1][ci1],
          wb + static_cast<size_t>(rw1) * row_w_u4 + col_off + cw1);
      ptx_cp_async16_cg(
          &sh.pipe.w[wst][hf2][rw2][ci2],
          wb + static_cast<size_t>(rw2) * row_w_u4 + col_off + cw2);
      if (tid < 64) {
        ptx_cp_async8_ca(
            &sh.pipe.sc[wst][tid],
            sb + static_cast<size_t>(tid) * n_steps + step);
      }
    };

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      if (tid < cur_cnt) {
        s_tok[tid] = __ldg(pair_tokens + beg + c_off + tid);
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_x = [&](int xst, int step) {
        uint4* dst0 = &sh.pipe.x[xst][rx_ld][0][cx_sw];
        uint4* dst1 = &sh.pipe.x[xst][rx_ld][1][cx_sw];
        if (rx_ld < cur_cnt) {
          const uint4* src =
              x_u4 + static_cast<size_t>(s_tok[rx_ld]) * row_x_u4 + step * 16 + cx_ld;
          ptx_cp_async16_ca(dst0, src);
          ptx_cp_async16_ca(dst1, src + 8);
        } else {
          *dst0 = make_uint4(0u, 0u, 0u, 0u);
          *dst1 = make_uint4(0u, 0u, 0u, 0u);
        }
      };

      load_w(0, wg_u4, sg_u2, 0);
      load_x(0, 0);
      ptx_cp_commit();
      ptx_cp_wait<0>();
      __syncthreads();

      float g_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float u_tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

      auto compute_mat = [&](int wst, int xst, float d0, float d1, float tot[2][4]) {
        const uint2 sc_w0 = sh.pipe.sc[wst][r0];
        const uint2 sc_w1 = sh.pipe.sc[wst][r1];

        auto do_half = [&](auto hf_tag) {
          constexpr int HF = decltype(hf_tag)::value;
          const uint4 wv0 = (t < 3) ? sh.pipe.w[wst][HF][r0][t] : make_uint4(0u, 0u, 0u, 0u);
          const uint4 wv1 = (t < 3) ? sh.pipe.w[wst][HF][r1][t] : make_uint4(0u, 0u, 0u, 0u);
          const unsigned int sc0_h = (HF == 0) ? sc_w0.x : sc_w0.y;
          const unsigned int sc1_h = (HF == 0) ? sc_w1.x : sc_w1.y;

          auto do_kg = [&](auto kg_tag) {
            constexpr int KG = decltype(kg_tag)::value;
            unsigned int a0, a1, a2, a3;
            const int ld_c = (KG * 2 + (lane >> 4)) ^ (lane & 7);
            ptx_ldmatrix_x4(a0, a1, a2, a3, &sh.pipe.x[xst][lane & 15][HF][ld_c]);

            unsigned int p0_0, p1_0, p2_0, p0_1, p1_1, p2_1;
            q35_q6k_shfl_group<KG>(wv0, base_lane, p0_0, p1_0, p2_0);
            q35_q6k_shfl_group<KG>(wv1, base_lane, p0_1, p1_1, p2_1);

            const float s0 = d0 * static_cast<float>(static_cast<signed char>((sc0_h >> (KG * 8)) & 0xFFu));
            const float s1 = d1 * static_cast<float>(static_cast<signed char>((sc1_h >> (KG * 8)) & 0xFFu));
            unsigned int b0_0, b1_0, b0_1, b1_1;
            q35_q6k_unpack_bf16x4(p0_0, p1_0, p2_0, t, s0, b0_0, b1_0);
            q35_q6k_unpack_bf16x4(p0_1, p1_1, p2_1, t, s1, b0_1, b1_1);

            ptx_mma_m16n8k16_bf16(tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b0_0, b1_0);
            ptx_mma_m16n8k16_bf16(tot[1][0], tot[1][1], tot[1][2], tot[1][3], a0, a1, a2, a3, b0_1, b1_1);
          };
          do_kg(q35_int_tag<0>{});
          do_kg(q35_int_tag<1>{});
          do_kg(q35_int_tag<2>{});
          do_kg(q35_int_tag<3>{});
        };
        do_half(q35_int_tag<0>{});
        do_half(q35_int_tag<1>{});
      };

      float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur_x = step & 1;
        const int nxt_x = cur_x ^ 1;
        const bool has_nxt = (step + 1 < n_steps);
        if ((step & 1) == 0) {
          const int unit = step >> 1;
          dg0 = __half2float(__ushort_as_half(__ldg(bg_r0 + unit)));
          dg1 = __half2float(__ushort_as_half(__ldg(bg_r1 + unit)));
          du0 = __half2float(__ushort_as_half(__ldg(bu_r0 + unit)));
          du1 = __half2float(__ushort_as_half(__ldg(bu_r1 + unit)));
        }

        load_w(1, wu_u4, su_u2, step);
        ptx_cp_commit();
        if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }

        compute_mat(0, cur_x, dg0, dg1, g_tot);

        if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
        __syncthreads();

        if (has_nxt) { load_w(0, wg_u4, sg_u2, step + 1); ptx_cp_commit(); }

        compute_mat(1, cur_x, du0, du1, u_tot);

        if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
      }
      __syncthreads();

      __nv_bfloat162* s_out2 = reinterpret_cast<__nv_bfloat162*>(sh.s_out[warp]);
      s_out2[g * 8 + t]           = __floats2bfloat162_rn(q35_silu(g_tot[0][0]) * u_tot[0][0], q35_silu(g_tot[0][1]) * u_tot[0][1]);
      s_out2[g * 8 + 4 + t]       = __floats2bfloat162_rn(q35_silu(g_tot[1][0]) * u_tot[1][0], q35_silu(g_tot[1][1]) * u_tot[1][1]);
      s_out2[(g + 8) * 8 + t]     = __floats2bfloat162_rn(q35_silu(g_tot[0][2]) * u_tot[0][2], q35_silu(g_tot[0][3]) * u_tot[0][3]);
      s_out2[(g + 8) * 8 + 4 + t] = __floats2bfloat162_rn(q35_silu(g_tot[1][2]) * u_tot[1][2], q35_silu(g_tot[1][3]) * u_tot[1][3]);
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(p_idx) * I + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 9B. Few-Row (M = 2..16) Grouped Q6_K Down Projection — Pure BF16 TC MMA
//     BM=16, BN=64, BK=128, 4 warps (128 thr), persistent 1D grid (0 empty CTAs!).
//     96B contiguous DRAM bursts per row (384 uint4 = 3 x 128 thr, 0 idle thr),
//     half the barriers/cp.async waits vs BK=64.
//     SMEM: 21.57 KB => 4 CTAs/SM (16 warps/SM, 2x occupancy vs INT8 few_grouped!).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(128, 4)
void q35_moe_few_grouped_down_q6k_bf16(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ unique_experts,
    const int* __restrict__ bucket_offsets,
    const int* __restrict__ pair_indices,
    const int* __restrict__ num_unique,
    nv_bfloat16* __restrict__ down_out,
    int H, int I) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int base_lane = lane & ~3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  const int rw0 = (tid * 10923) >> 16;
  const int cw0 = tid - rw0 * 6;
  const int hf0 = (cw0 >= 3) ? 1 : 0;
  const int ci0 = cw0 - hf0 * 3;
  const int rw1 = ((tid + 128) * 10923) >> 16;
  const int cw1 = (tid + 128) - rw1 * 6;
  const int hf1 = (cw1 >= 3) ? 1 : 0;
  const int ci1 = cw1 - hf1 * 3;
  const int rw2 = ((tid + 256) * 10923) >> 16;
  const int cw2 = (tid + 256) - rw2 * 6;
  const int hf2 = (cw2 >= 3) ? 1 : 0;
  const int ci2 = cw2 - hf2 * 3;

  const int rx_ld = tid >> 3;
  const int cx_ld = tid & 7;
  const int cx_sw = cx_ld ^ (rx_ld & 7);

  const int n_steps = I >> 7;
  const int units = I >> 8;
  const size_t row_w_u4 = static_cast<size_t>(n_steps) * 6;
  const size_t row_m_u4 = static_cast<size_t>(I) >> 3;
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  __shared__ int s_pair[16];
  union SharedFewDnQ6k {
    struct {
      alignas(16) uint4 x[2][16][2][8];
      alignas(16) uint4 w[2][2][64][3];
      alignas(16) uint2 sc[2][64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedFewDnQ6k sh;

  const int n_unique = __ldg(num_unique);
  const int n_blocks = H >> 6;
  const int total_work = n_unique * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int u_idx = work / n_blocks;
    const int nb = work - u_idx * n_blocks;
    const int expert = __ldg(unique_experts + u_idx);
    const int beg = __ldg(bucket_offsets + u_idx);
    const int cnt = __ldg(bucket_offsets + u_idx + 1) - beg;
    if (cnt <= 0) continue;

    const int base_row = nb * 64;
    const size_t exp_row0 = static_cast<size_t>(expert) * H + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
    const uint2* sd_u2 = reinterpret_cast<const uint2*>(sd) + exp_row0 * n_steps;
    const unsigned short* bd_r0 = bd + (exp_row0 + r0) * units;
    const unsigned short* bd_r1 = bd + (exp_row0 + r1) * units;

    for (int c_off = 0; c_off < cnt; c_off += 16) {
      const int cur_cnt = (cnt - c_off < 16) ? (cnt - c_off) : 16;
      if (tid < cur_cnt) {
        s_pair[tid] = __ldg(pair_indices + beg + c_off + tid);
      }
      __syncthreads();

      auto load_stage = [&](int st, int step) {
        const int col_off = step * 6;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf0][rw0][ci0],
            wd_u4 + static_cast<size_t>(rw0) * row_w_u4 + col_off + cw0);
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf1][rw1][ci1],
            wd_u4 + static_cast<size_t>(rw1) * row_w_u4 + col_off + cw1);
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf2][rw2][ci2],
            wd_u4 + static_cast<size_t>(rw2) * row_w_u4 + col_off + cw2);
        if (tid < 64) {
          ptx_cp_async8_ca(
              &sh.pipe.sc[st][tid],
              sd_u2 + static_cast<size_t>(tid) * n_steps + step);
        }
        uint4* dst0 = &sh.pipe.x[st][rx_ld][0][cx_sw];
        uint4* dst1 = &sh.pipe.x[st][rx_ld][1][cx_sw];
        if (rx_ld < cur_cnt) {
          const uint4* src =
              m_u4 + static_cast<size_t>(s_pair[rx_ld]) * row_m_u4 + step * 16 + cx_ld;
          ptx_cp_async16_ca(dst0, src);
          ptx_cp_async16_ca(dst1, src + 8);
        } else {
          *dst0 = make_uint4(0u, 0u, 0u, 0u);
          *dst1 = make_uint4(0u, 0u, 0u, 0u);
        }
        ptx_cp_commit();
      };

      load_stage(0, 0);

      float tot[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
      float d0 = 0.0f, d1 = 0.0f;

#pragma unroll 1
      for (int step = 0; step < n_steps; ++step) {
        const int cur = step & 1;
        const int nxt = cur ^ 1;
        if (step + 1 < n_steps) {
          load_stage(nxt, step + 1);
          ptx_cp_wait<1>();
        } else {
          ptx_cp_wait<0>();
        }
        __syncthreads();

        if ((step & 1) == 0) {
          const int unit = step >> 1;
          d0 = __half2float(__ushort_as_half(__ldg(bd_r0 + unit)));
          d1 = __half2float(__ushort_as_half(__ldg(bd_r1 + unit)));
        }

        const uint2 sc_w0 = sh.pipe.sc[cur][r0];
        const uint2 sc_w1 = sh.pipe.sc[cur][r1];

        auto do_half = [&](auto hf_tag) {
          constexpr int HF = decltype(hf_tag)::value;
          const uint4 wv0 = (t < 3) ? sh.pipe.w[cur][HF][r0][t] : make_uint4(0u, 0u, 0u, 0u);
          const uint4 wv1 = (t < 3) ? sh.pipe.w[cur][HF][r1][t] : make_uint4(0u, 0u, 0u, 0u);
          const unsigned int sc0_h = (HF == 0) ? sc_w0.x : sc_w0.y;
          const unsigned int sc1_h = (HF == 0) ? sc_w1.x : sc_w1.y;

          auto do_kg = [&](auto kg_tag) {
            constexpr int KG = decltype(kg_tag)::value;
            unsigned int a0, a1, a2, a3;
            const int ld_c = (KG * 2 + (lane >> 4)) ^ (lane & 7);
            ptx_ldmatrix_x4(a0, a1, a2, a3, &sh.pipe.x[cur][lane & 15][HF][ld_c]);

            unsigned int p0_0, p1_0, p2_0, p0_1, p1_1, p2_1;
            q35_q6k_shfl_group<KG>(wv0, base_lane, p0_0, p1_0, p2_0);
            q35_q6k_shfl_group<KG>(wv1, base_lane, p0_1, p1_1, p2_1);

            const float s0 = d0 * static_cast<float>(static_cast<signed char>((sc0_h >> (KG * 8)) & 0xFFu));
            const float s1 = d1 * static_cast<float>(static_cast<signed char>((sc1_h >> (KG * 8)) & 0xFFu));
            unsigned int b0_0, b1_0, b0_1, b1_1;
            q35_q6k_unpack_bf16x4(p0_0, p1_0, p2_0, t, s0, b0_0, b1_0);
            q35_q6k_unpack_bf16x4(p0_1, p1_1, p2_1, t, s1, b0_1, b1_1);

            ptx_mma_m16n8k16_bf16(tot[0][0], tot[0][1], tot[0][2], tot[0][3], a0, a1, a2, a3, b0_0, b1_0);
            ptx_mma_m16n8k16_bf16(tot[1][0], tot[1][1], tot[1][2], tot[1][3], a0, a1, a2, a3, b0_1, b1_1);
          };
          do_kg(q35_int_tag<0>{});
          do_kg(q35_int_tag<1>{});
          do_kg(q35_int_tag<2>{});
          do_kg(q35_int_tag<3>{});
        };
        do_half(q35_int_tag<0>{});
        do_half(q35_int_tag<1>{});
        __syncthreads();
      }

      __nv_bfloat162* s_out2 = reinterpret_cast<__nv_bfloat162*>(sh.s_out[warp]);
      s_out2[g * 8 + t]           = __floats2bfloat162_rn(tot[0][0], tot[0][1]);
      s_out2[g * 8 + 4 + t]       = __floats2bfloat162_rn(tot[1][0], tot[1][1]);
      s_out2[(g + 8) * 8 + t]     = __floats2bfloat162_rn(tot[0][2], tot[0][3]);
      s_out2[(g + 8) * 8 + 4 + t] = __floats2bfloat162_rn(tot[1][2], tot[1][3]);
      __syncwarp();

      const int r_in = lane >> 1;
      const int half = lane & 1;
      if (r_in < cur_cnt) {
        const int p_idx = s_pair[r_in];
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(down_out + static_cast<size_t>(p_idx) * H + base_row + warp * 16) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 9C. Prefill Grouped Q6_K Gate + Up + SwiGLU — Pure BF16 TC MMA (BK=64)
//     BM=64 (hot, IS_COLD=false) or BM=32 (cold, IS_COLD=true), BN=64, 4 warps.
//     Persistent 1D tile-major grid (0 empty CTAs!). Zero x_q quantization,
//     zero idot registers (-64 regs/thr), zero post-MMA IMADs.
//     SMEM: 23.3 KB (BM=64, 3 CTAs/SM) | 15.0 KB (BM=32, 4 CTAs/SM)!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, (BM == 64) ? 3 : 4)
void q35_moe_prefill_gate_up_swiglu_q6k_bf16(
    const unsigned int* __restrict__ wg,
    const unsigned char* __restrict__ sg,
    const unsigned short* __restrict__ bg,
    const unsigned int* __restrict__ wu,
    const unsigned char* __restrict__ su,
    const unsigned short* __restrict__ bu,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int N, int K, int top_k) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int base_lane = lane & ~3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_MTILES = BM / 16;
  constexpr int N_HF = 1;
  constexpr int STEPS_PER_U_MASK = 3;
  constexpr int STEPS_PER_U_SHIFT = 2;

  // BK=64 load indices (192 uint4) and BK=128 load indices (384 uint4 = 3x128).
  const int r0_ld = (tid * 21846) >> 16;
  const int c0_ld = tid - r0_ld * 3;
  const int r1_ld = ((tid + 128) * 21846) >> 16;
  const int c1_ld = (tid + 128) - r1_ld * 3;

  const int rw0 = (tid * 10923) >> 16;
  const int cw0 = tid - rw0 * 6;
  const int hf0 = (cw0 >= 3) ? 1 : 0;
  const int ci0 = cw0 - hf0 * 3;
  const int rw1 = ((tid + 128) * 10923) >> 16;
  const int cw1 = (tid + 128) - rw1 * 6;
  const int hf1 = (cw1 >= 3) ? 1 : 0;
  const int ci1 = cw1 - hf1 * 3;
  const int rw2 = ((tid + 256) * 10923) >> 16;
  const int cw2 = (tid + 256) - rw2 * 6;
  const int hf2 = (cw2 >= 3) ? 1 : 0;
  const int ci2 = cw2 - hf2 * 3;

  union SharedGuQ6kBf16 {
    struct {
      alignas(16) uint4 x[2][BM][N_HF][8];
      alignas(16) uint4 w[2][N_HF][64][3];
      alignas(16) unsigned int sc[2][64][N_HF];
      alignas(16) int tok[BM];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedGuQ6kBf16 sh;

  const int n_steps = (N_HF == 2) ? (K >> 7) : (K >> 6);
  const int units = K >> 8;
  const size_t row_w_u4 = static_cast<size_t>(n_steps) * (3 * N_HF);
  const size_t row_x_u4 = static_cast<size_t>(K) >> 3;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    if (tid < BM) {
      sh.pipe.tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] / top_k) : -1;
    }
    __syncthreads();

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wg_u4 = reinterpret_cast<const uint4*>(wg) + exp_row0 * row_w_u4;
    const uint4* wu_u4 = reinterpret_cast<const uint4*>(wu) + exp_row0 * row_w_u4;
    const unsigned int* sg_u32 = reinterpret_cast<const unsigned int*>(sg) + exp_row0 * (static_cast<size_t>(n_steps) * N_HF);
    const unsigned int* su_u32 = reinterpret_cast<const unsigned int*>(su) + exp_row0 * (static_cast<size_t>(n_steps) * N_HF);
    const unsigned short* bg_r0 = bg + (exp_row0 + r0) * units;
    const unsigned short* bg_r1 = bg + (exp_row0 + r1) * units;
    const unsigned short* bu_r0 = bu + (exp_row0 + r0) * units;
    const unsigned short* bu_r1 = bu + (exp_row0 + r1) * units;

    const int n_mtiles = (cnt + 15) >> 4;
    const int load_x_rows = n_mtiles * 16;

    auto load_w = [&](int wst, const uint4* wb, const unsigned int* sb, int step) {
      if constexpr (N_HF == 2) {
        const int col_off = step * 6;
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][hf0][rw0][ci0],
            wb + static_cast<size_t>(rw0) * row_w_u4 + col_off + cw0);
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][hf1][rw1][ci1],
            wb + static_cast<size_t>(rw1) * row_w_u4 + col_off + cw1);
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][hf2][rw2][ci2],
            wb + static_cast<size_t>(rw2) * row_w_u4 + col_off + cw2);
        if (tid < 64) {
          ptx_cp_async8_ca(
              &sh.pipe.sc[wst][tid][0],
              reinterpret_cast<const uint2*>(sb) + static_cast<size_t>(tid) * n_steps + step);
        }
      } else {
        ptx_cp_async16_cg(
            &sh.pipe.w[wst][0][r0_ld][c0_ld],
            wb + static_cast<size_t>(r0_ld) * row_w_u4 + step * 3 + c0_ld);
        if (tid < 64) {
          ptx_cp_async16_cg(
              &sh.pipe.w[wst][0][r1_ld][c1_ld],
              wb + static_cast<size_t>(r1_ld) * row_w_u4 + step * 3 + c1_ld);
          ptx_cp_async4_ca(
              &sh.pipe.sc[wst][tid][0],
              sb + static_cast<size_t>(tid) * n_steps + step);
        }
      }
    };

    auto load_x = [&](int xst, int step) {
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int c_sw = c ^ (r & 7);
        const int tk = sh.pipe.tok[r];
        if constexpr (N_HF == 2) {
          uint4* dst0 = &sh.pipe.x[xst][r][0][c_sw];
          uint4* dst1 = &sh.pipe.x[xst][r][1][c_sw];
          if (tk >= 0) {
            const uint4* src = x_u4 + static_cast<size_t>(tk) * row_x_u4 + step * 16 + c;
            ptx_cp_async16_ca(dst0, src);
            ptx_cp_async16_ca(dst1, src + 8);
          } else {
            *dst0 = make_uint4(0u, 0u, 0u, 0u);
            *dst1 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          uint4* dst = &sh.pipe.x[xst][r][0][c_sw];
          if (tk >= 0) {
            ptx_cp_async16_ca(dst, x_u4 + static_cast<size_t>(tk) * row_x_u4 + step * 8 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
    };

    load_w(0, wg_u4, sg_u32, 0);
    load_x(0, 0);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();

    float g_tot[N_MTILES][2][4];
    float u_tot[N_MTILES][2][4];
#pragma unroll
    for (int mt = 0; mt < N_MTILES; ++mt) {
      g_tot[mt][0][0] = g_tot[mt][0][1] = g_tot[mt][0][2] = g_tot[mt][0][3] = 0.0f;
      g_tot[mt][1][0] = g_tot[mt][1][1] = g_tot[mt][1][2] = g_tot[mt][1][3] = 0.0f;
      u_tot[mt][0][0] = u_tot[mt][0][1] = u_tot[mt][0][2] = u_tot[mt][0][3] = 0.0f;
      u_tot[mt][1][0] = u_tot[mt][1][1] = u_tot[mt][1][2] = u_tot[mt][1][3] = 0.0f;
    }

    auto compute_mat = [&](int wst, int xst, float d0, float d1, float tot[N_MTILES][2][4]) {
      auto do_half = [&](auto hf_tag) {
        constexpr int HF = decltype(hf_tag)::value;
        const uint4 wv0 = (t < 3) ? sh.pipe.w[wst][HF][r0][t] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wv1 = (t < 3) ? sh.pipe.w[wst][HF][r1][t] : make_uint4(0u, 0u, 0u, 0u);
        const unsigned int sc_w0 = sh.pipe.sc[wst][r0][HF];
        const unsigned int sc_w1 = sh.pipe.sc[wst][r1][HF];

        auto do_kg = [&](auto kg_tag) {
          constexpr int KG = decltype(kg_tag)::value;
          unsigned int p0_0, p1_0, p2_0, p0_1, p1_1, p2_1;
          q35_q6k_shfl_group<KG>(wv0, base_lane, p0_0, p1_0, p2_0);
          q35_q6k_shfl_group<KG>(wv1, base_lane, p0_1, p1_1, p2_1);

          const float s0 = d0 * static_cast<float>(static_cast<signed char>((sc_w0 >> (KG * 8)) & 0xFFu));
          const float s1 = d1 * static_cast<float>(static_cast<signed char>((sc_w1 >> (KG * 8)) & 0xFFu));
          unsigned int b0_0, b1_0, b0_1, b1_1;
          q35_q6k_unpack_bf16x4(p0_0, p1_0, p2_0, t, s0, b0_0, b1_0);
          q35_q6k_unpack_bf16x4(p0_1, p1_1, p2_1, t, s1, b0_1, b1_1);

          const int ld_c = (KG * 2 + (lane >> 4)) ^ (lane & 7);
#pragma unroll
          for (int mt = 0; mt < N_MTILES; ++mt) {
            if (mt < n_mtiles) {
              unsigned int a0, a1, a2, a3;
              ptx_ldmatrix_x4(a0, a1, a2, a3, &sh.pipe.x[xst][mt * 16 + (lane & 15)][HF][ld_c]);
              ptx_mma_m16n8k16_bf16(tot[mt][0][0], tot[mt][0][1], tot[mt][0][2], tot[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
              ptx_mma_m16n8k16_bf16(tot[mt][1][0], tot[mt][1][1], tot[mt][1][2], tot[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        };
        do_kg(q35_int_tag<0>{});
        do_kg(q35_int_tag<1>{});
        do_kg(q35_int_tag<2>{});
        do_kg(q35_int_tag<3>{});
      };
      do_half(q35_int_tag<0>{});
      if constexpr (N_HF == 2) {
        do_half(q35_int_tag<1>{});
      }
    };

    float dg0 = 0.0f, dg1 = 0.0f, du0 = 0.0f, du1 = 0.0f;
#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur_x = step & 1;
      const int nxt_x = cur_x ^ 1;
      const bool has_nxt = (step + 1 < n_steps);
      if ((step & STEPS_PER_U_MASK) == 0) {
        const int unit = step >> STEPS_PER_U_SHIFT;
        dg0 = __half2float(__ushort_as_half(__ldg(bg_r0 + unit)));
        dg1 = __half2float(__ushort_as_half(__ldg(bg_r1 + unit)));
        du0 = __half2float(__ushort_as_half(__ldg(bu_r0 + unit)));
        du1 = __half2float(__ushort_as_half(__ldg(bu_r1 + unit)));
      }

      load_w(1, wu_u4, su_u32, step);
      ptx_cp_commit();
      if (has_nxt) { load_x(nxt_x, step + 1); ptx_cp_commit(); }

      compute_mat(0, cur_x, dg0, dg1, g_tot);

      if (has_nxt) ptx_cp_wait<1>(); else ptx_cp_wait<0>();
      __syncthreads();

      if (has_nxt) { load_w(0, wg_u4, sg_u32, step + 1); ptx_cp_commit(); }

      compute_mat(1, cur_x, du0, du1, u_tot);

      if (has_nxt) { ptx_cp_wait<0>(); __syncthreads(); }
    }
    __syncthreads();

    const int w_col0 = base_row + warp * 16;
    __nv_bfloat162* s_out2 = reinterpret_cast<__nv_bfloat162*>(sh.s_out[warp]);
#pragma unroll
    for (int mt = 0; mt < N_MTILES; ++mt) {
      if (mt < n_mtiles) {
        s_out2[g * 8 + t]           = __floats2bfloat162_rn(q35_silu(g_tot[mt][0][0]) * u_tot[mt][0][0], q35_silu(g_tot[mt][0][1]) * u_tot[mt][0][1]);
        s_out2[g * 8 + 4 + t]       = __floats2bfloat162_rn(q35_silu(g_tot[mt][1][0]) * u_tot[mt][1][0], q35_silu(g_tot[mt][1][1]) * u_tot[mt][1][1]);
        s_out2[(g + 8) * 8 + t]     = __floats2bfloat162_rn(q35_silu(g_tot[mt][0][2]) * u_tot[mt][0][2], q35_silu(g_tot[mt][0][3]) * u_tot[mt][0][3]);
        s_out2[(g + 8) * 8 + 4 + t] = __floats2bfloat162_rn(q35_silu(g_tot[mt][1][2]) * u_tot[mt][1][2], q35_silu(g_tot[mt][1][3]) * u_tot[mt][1][3]);
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = mt * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 9D. Prefill Grouped Q6_K Down Projection — Pure BF16 TC MMA (BK=64)
//     BM=64 (hot, IS_COLD=false) or BM=32 (cold, IS_COLD=true), BN=64, 4 warps.
//     Persistent 1D tile-major grid (0 empty CTAs!). Zero mid_q quantization,
//     zero idot registers, zero post-MMA IMADs.
//     SMEM: 23.0 KB (BM=64, 4 CTAs/SM) | 14.8 KB (BM=32, 5 CTAs/SM)!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(128, (BM == 64) ? 4 : 5)
void q35_moe_prefill_down_q6k_bf16(
    const unsigned int* __restrict__ wd,
    const unsigned char* __restrict__ sd,
    const unsigned short* __restrict__ bd,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int N, int K) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int base_lane = lane & ~3;
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

  constexpr int N_MTILES = BM / 16;
  constexpr int N_HF = 1;
  constexpr int STEPS_PER_U_MASK = 3;
  constexpr int STEPS_PER_U_SHIFT = 2;

  const int r0_ld = (tid * 21846) >> 16;
  const int c0_ld = tid - r0_ld * 3;
  const int r1_ld = ((tid + 128) * 21846) >> 16;
  const int c1_ld = (tid + 128) - r1_ld * 3;

  const int rw0 = (tid * 10923) >> 16;
  const int cw0 = tid - rw0 * 6;
  const int hf0 = (cw0 >= 3) ? 1 : 0;
  const int ci0 = cw0 - hf0 * 3;
  const int rw1 = ((tid + 128) * 10923) >> 16;
  const int cw1 = (tid + 128) - rw1 * 6;
  const int hf1 = (cw1 >= 3) ? 1 : 0;
  const int ci1 = cw1 - hf1 * 3;
  const int rw2 = ((tid + 256) * 10923) >> 16;
  const int cw2 = (tid + 256) - rw2 * 6;
  const int hf2 = (cw2 >= 3) ? 1 : 0;
  const int ci2 = cw2 - hf2 * 3;

  union SharedDnQ6kBf16 {
    struct {
      alignas(16) uint4 x[2][BM][N_HF][8];
      alignas(16) uint4 w[2][N_HF][64][3];
      alignas(16) unsigned int sc[2][64][N_HF];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedDnQ6kBf16 sh;

  const int n_steps = (N_HF == 2) ? (K >> 7) : (K >> 6);
  const int units = K >> 8;
  const size_t row_w_u4 = static_cast<size_t>(n_steps) * (3 * N_HF);
  const size_t row_m_u4 = static_cast<size_t>(K) >> 3;
  const uint4* m_u4 = reinterpret_cast<const uint4*>(mid);

  const int bucket_start = IS_COLD ? num_tiles[1] : 0;
  const int bucket_count = IS_COLD ? (num_tiles[0] - num_tiles[1]) : num_tiles[1];
  const int n_blocks = N >> 6;
  const int total_work = bucket_count * n_blocks;

  for (int work = static_cast<int>(blockIdx.x); work < total_work;
       work += static_cast<int>(gridDim.x)) {
    const int tile_local = work / n_blocks;
    const int nb = work - tile_local * n_blocks;
    const int tile_idx = bucket_start + tile_local;
    const int expert = tile_expert[tile_idx];
    const int begin = tile_begin[tile_idx];
    const int end = tile_end[tile_idx];
    const int cnt = end - begin;
    if (cnt <= 0) continue;
    const int base_row = nb * 64;

    const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(wd) + exp_row0 * row_w_u4;
    const unsigned int* sd_u32 = reinterpret_cast<const unsigned int*>(sd) + exp_row0 * (static_cast<size_t>(n_steps) * N_HF);
    const unsigned short* bd_r0 = bd + (exp_row0 + r0) * units;
    const unsigned short* bd_r1 = bd + (exp_row0 + r1) * units;

    const int n_mtiles = (cnt + 15) >> 4;
    const int load_x_rows = n_mtiles * 16;

    auto load_stage = [&](int st, int step) {
      if constexpr (N_HF == 2) {
        const int col_off = step * 6;
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf0][rw0][ci0],
            wd_u4 + static_cast<size_t>(rw0) * row_w_u4 + col_off + cw0);
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf1][rw1][ci1],
            wd_u4 + static_cast<size_t>(rw1) * row_w_u4 + col_off + cw1);
        ptx_cp_async16_cg(
            &sh.pipe.w[st][hf2][rw2][ci2],
            wd_u4 + static_cast<size_t>(rw2) * row_w_u4 + col_off + cw2);
        if (tid < 64) {
          ptx_cp_async8_ca(
              &sh.pipe.sc[st][tid][0],
              reinterpret_cast<const uint2*>(sd_u32) + static_cast<size_t>(tid) * n_steps + step);
        }
      } else {
        ptx_cp_async16_cg(
            &sh.pipe.w[st][0][r0_ld][c0_ld],
            wd_u4 + static_cast<size_t>(r0_ld) * row_w_u4 + step * 3 + c0_ld);
        if (tid < 64) {
          ptx_cp_async16_cg(
              &sh.pipe.w[st][0][r1_ld][c1_ld],
              wd_u4 + static_cast<size_t>(r1_ld) * row_w_u4 + step * 3 + c1_ld);
          ptx_cp_async4_ca(
              &sh.pipe.sc[st][tid][0],
              sd_u32 + static_cast<size_t>(tid) * n_steps + step);
        }
      }
      const int total_x = load_x_rows * 8;
      for (int idx = tid; idx < total_x; idx += 128) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int c_sw = c ^ (r & 7);
        if constexpr (N_HF == 2) {
          uint4* dst0 = &sh.pipe.x[st][r][0][c_sw];
          uint4* dst1 = &sh.pipe.x[st][r][1][c_sw];
          if (r < cnt) {
            const uint4* src = m_u4 + static_cast<size_t>(begin + r) * row_m_u4 + step * 16 + c;
            ptx_cp_async16_ca(dst0, src);
            ptx_cp_async16_ca(dst1, src + 8);
          } else {
            *dst0 = make_uint4(0u, 0u, 0u, 0u);
            *dst1 = make_uint4(0u, 0u, 0u, 0u);
          }
        } else {
          uint4* dst = &sh.pipe.x[st][r][0][c_sw];
          if (r < cnt) {
            ptx_cp_async16_ca(dst, m_u4 + static_cast<size_t>(begin + r) * row_m_u4 + step * 8 + c);
          } else {
            *dst = make_uint4(0u, 0u, 0u, 0u);
          }
        }
      }
      ptx_cp_commit();
    };

    load_stage(0, 0);

    float tot[N_MTILES][2][4];
#pragma unroll
    for (int mt = 0; mt < N_MTILES; ++mt) {
      tot[mt][0][0] = tot[mt][0][1] = tot[mt][0][2] = tot[mt][0][3] = 0.0f;
      tot[mt][1][0] = tot[mt][1][1] = tot[mt][1][2] = tot[mt][1][3] = 0.0f;
    }

    float d0 = 0.0f, d1 = 0.0f;
#pragma unroll 1
    for (int step = 0; step < n_steps; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < n_steps) {
        load_stage(nxt, step + 1);
        ptx_cp_wait<1>();
      } else {
        ptx_cp_wait<0>();
      }
      __syncthreads();

      if ((step & STEPS_PER_U_MASK) == 0) {
        const int unit = step >> STEPS_PER_U_SHIFT;
        d0 = __half2float(__ushort_as_half(__ldg(bd_r0 + unit)));
        d1 = __half2float(__ushort_as_half(__ldg(bd_r1 + unit)));
      }

      auto do_half = [&](auto hf_tag) {
        constexpr int HF = decltype(hf_tag)::value;
        const uint4 wv0 = (t < 3) ? sh.pipe.w[cur][HF][r0][t] : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wv1 = (t < 3) ? sh.pipe.w[cur][HF][r1][t] : make_uint4(0u, 0u, 0u, 0u);
        const unsigned int sc_w0 = sh.pipe.sc[cur][r0][HF];
        const unsigned int sc_w1 = sh.pipe.sc[cur][r1][HF];

        auto do_kg = [&](auto kg_tag) {
          constexpr int KG = decltype(kg_tag)::value;
          unsigned int p0_0, p1_0, p2_0, p0_1, p1_1, p2_1;
          q35_q6k_shfl_group<KG>(wv0, base_lane, p0_0, p1_0, p2_0);
          q35_q6k_shfl_group<KG>(wv1, base_lane, p0_1, p1_1, p2_1);

          const float s0 = d0 * static_cast<float>(static_cast<signed char>((sc_w0 >> (KG * 8)) & 0xFFu));
          const float s1 = d1 * static_cast<float>(static_cast<signed char>((sc_w1 >> (KG * 8)) & 0xFFu));
          unsigned int b0_0, b1_0, b0_1, b1_1;
          q35_q6k_unpack_bf16x4(p0_0, p1_0, p2_0, t, s0, b0_0, b1_0);
          q35_q6k_unpack_bf16x4(p0_1, p1_1, p2_1, t, s1, b0_1, b1_1);

          const int ld_c = (KG * 2 + (lane >> 4)) ^ (lane & 7);
#pragma unroll
          for (int mt = 0; mt < N_MTILES; ++mt) {
            if (mt < n_mtiles) {
              unsigned int a0, a1, a2, a3;
              ptx_ldmatrix_x4(a0, a1, a2, a3, &sh.pipe.x[cur][mt * 16 + (lane & 15)][HF][ld_c]);
              ptx_mma_m16n8k16_bf16(tot[mt][0][0], tot[mt][0][1], tot[mt][0][2], tot[mt][0][3], a0, a1, a2, a3, b0_0, b1_0);
              ptx_mma_m16n8k16_bf16(tot[mt][1][0], tot[mt][1][1], tot[mt][1][2], tot[mt][1][3], a0, a1, a2, a3, b0_1, b1_1);
            }
          }
        };
        do_kg(q35_int_tag<0>{});
        do_kg(q35_int_tag<1>{});
        do_kg(q35_int_tag<2>{});
        do_kg(q35_int_tag<3>{});
      };
      do_half(q35_int_tag<0>{});
      if constexpr (N_HF == 2) {
        do_half(q35_int_tag<1>{});
      }
      __syncthreads();
    }

    const int w_col0 = base_row + warp * 16;
    __nv_bfloat162* s_out2 = reinterpret_cast<__nv_bfloat162*>(sh.s_out[warp]);
#pragma unroll
    for (int mt = 0; mt < N_MTILES; ++mt) {
      if (mt < n_mtiles) {
        s_out2[g * 8 + t]           = __floats2bfloat162_rn(tot[mt][0][0], tot[mt][0][1]);
        s_out2[g * 8 + 4 + t]       = __floats2bfloat162_rn(tot[mt][1][0], tot[mt][1][1]);
        s_out2[(g + 8) * 8 + t]     = __floats2bfloat162_rn(tot[mt][0][2], tot[mt][0][3]);
        s_out2[(g + 8) * 8 + 4 + t] = __floats2bfloat162_rn(tot[mt][1][2], tot[mt][1][3]);
        __syncwarp();
        const int r_in = lane >> 1;
        const int half = lane & 1;
        const int r_loc = mt * 16 + r_in;
        if (r_loc < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(down_out + static_cast<size_t>(begin + r_loc) * N + w_col0) + half,
              reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
        }
        __syncwarp();
      }
    }
    __syncthreads();
  }
}
)cuda"
