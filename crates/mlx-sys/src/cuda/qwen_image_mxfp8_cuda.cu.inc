R"cuda(
// ============================================================================
// Qwen-Image-2.1 Blackwell MXFP8 (E4M3 + UE8M0 group_size=32, F8_128x4 scales)
// Self-contained NVRTC-compilable CUDA kernels for cuBLASLt VEC32_UE8M0 GEMM.
//
// Scale layout (F8_128x4, matching mlx::core::swizzle_scales & mxfp8_dense):
//   Padded dims: pad_r = ceil_128(R), pad_c = ceil_4(K / 32), cbg_cnt = pad_c / 4
//   Byte offset(r, g) = ((r/128)*cbg_cnt + (g/4))*512 + (r%32)*16 + ((r%128)/32)*4 + (g%4)
//   u32  offset(r, cb)= ((r/128)*cbg_cnt + cb)*128 + (r%32)*4 + ((r%128)/32)
//
// Kernels:
//   1. qi21_q8_to_mxfp8_repack
//   2. qi21_ln_mod_4096_mxfp8<HAS_PREFIX, PRECOMPUTED, EMIT_M>
//   3. qi21_tanh_gated_add_ln_mod_4096_mxfp8<HAS_PREFIX, PRECOMPUTED, EMIT_H, EMIT_M>
//   4. qi21_bhsd_to_mxfp8<PAIR_MODE>
//   5. qi21_swiglu_to_mxfp8
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define QI21_MX_HAS_HW_E4M3_CVT 1
#else
#define QI21_MX_HAS_HW_E4M3_CVT 0
#endif

// Exact software round-to-nearest-even non-negative FP32 -> unsigned E4M3 magnitude (0x00..0x7E).
__device__ __forceinline__ unsigned int qi21_mx_f32_to_ue4m3_sw(float val) {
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
__device__ __forceinline__ unsigned short qi21_mx_pack_f32x2_to_e4m3x2(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if QI21_MX_HAS_HW_E4M3_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = qi21_mx_f32_to_ue4m3_sw(fabsf(a0));
  const unsigned int m1 = qi21_mx_f32_to_ue4m3_sw(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

__device__ __forceinline__ unsigned int qi21_mx_pack_f32x4_to_e4m3x4(
    float x0, float x1, float x2, float x3) {
  const unsigned short lo = qi21_mx_pack_f32x2_to_e4m3x2(x0, x1);
  const unsigned short hi = qi21_mx_pack_f32x2_to_e4m3x2(x2, x3);
  return static_cast<unsigned int>(lo) | (static_cast<unsigned int>(hi) << 16);
}

// Exact power-of-2 ceiling UE8M0 scale matching MLX / CUTLASS / mxfp8_dense.cu.inc:
//   target = amax / 448.0f -> ceil to 2^(exp - 127), clamped to exp <= 254.
//   out_inv_scale = 2^(127 - exp) = (exp == 254) ? 0x00400000u : ((254 - exp) << 23).
__device__ __forceinline__ void qi21_mx_f32_to_ue8m0_ceil(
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

// F8_128x4 swizzled uint32 offset for 4 consecutive UE8M0 scales of row `r`,
// 4-group column tile `cb` (out of `cbg_cnt = pad_4(K/32) / 4`).
__device__ __forceinline__ size_t qi21_mx_swz_u32_idx(
    int r, int cb, int cbg_cnt) {
  const size_t rb = static_cast<size_t>(r >> 7);
  const size_t r_32 = static_cast<size_t>(r & 31);
  const size_t q_row = static_cast<size_t>((r >> 5) & 3);
  return (rb * static_cast<size_t>(cbg_cnt) + static_cast<size_t>(cb)) * 128u +
      r_32 * 4u + q_row;
}

__device__ __forceinline__ float qi21_mx_warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
  }
  return v;
}

__device__ __forceinline__ float qi21_mx_block256_sum(
    float v, float* smem, int lane, int warp) {
  v = qi21_mx_warp_sum(v);
  if (lane == 0) {
    smem[warp] = v;
  }
  __syncthreads();
  const float tot = (lane < 8) ? smem[lane] : 0.0f;
  return qi21_mx_warp_sum(tot);
}

// NaN-preserving variance clamp (matches qi21_clamp_var in qwen_image_ops.cu.inc).
__device__ __forceinline__ float qi21_mx_clamp_var(float var) {
  return isnan(var) ? var : fmaxf(var, 0.0f);
}

__device__ __forceinline__ float qi21_mx_silu_f32(float x) {
  if (x >= 0.0f) {
    return __fdividef(x, 1.0f + __expf(-x));
  }
  const float ex = __expf(x);
  return (ex == 0.0f) ? 0.0f : __fdividef(x * ex, 1.0f + ex);
}
)cuda"
R"cuda(
// ============================================================================
// 1. Symmetric Q8_0 -> Blackwell MXFP8 (E4M3 + F8_128x4 Swizzled UE8M0) Repack
//    Input:  w_u32 [N, K/4] u32 (biased +128 if w_is_signed==0, else signed int8)
//            w_sc  [N, K/32] fp16
//    Output: out_w     [total_N, K/4] u32 (writes rows [row_offset, row_offset+N))
//            out_s_swz [pad_128(total_N), pad_4(K/32)] u8 (F8_128x4 swizzled)
//    When (row_offset % 128) == 0, uses coalesced uint4 SMEM tile stores and
//    automatically zero-pads tail rows [N..pad_128(N)) and tail cols [K/32..pad_4).
//    Grid: dim3(ceil_4(K/32)/4, ceil_128(N)/128, 1), Block: dim3(256, 1, 1).
//    Requires: N >= 1, K >= 32 && K % 32 == 0.
// ============================================================================
__global__ __launch_bounds__(256, 4) void qi21_q8_to_mxfp8_repack(
    const unsigned int* __restrict__ w_u32,
    const __half* __restrict__ w_sc,
    unsigned int* __restrict__ out_w,
    unsigned char* __restrict__ out_s_swz,
    int N,
    int K,
    int w_is_signed,
    int row_offset) {
  const int k_groups = K >> 5;
  const int cbg_cnt = (k_groups + 3) >> 2;
  const int cb = static_cast<int>(blockIdx.x);
  const int rb = static_cast<int>(blockIdx.y);
  if (cb >= cbg_cnt) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_in_warp = lane >> 4;  // 0..1 (2 rows/warp)
  const int in_row16 = lane & 15;     // 0..15 (128 elems = 16 uint2s contiguous)
  const int c_in = (lane >> 2) & 3;   // 0..3 (4 consecutive 32-elem groups)
  const int base16 = lane & ~15;

  const int g = cb * 4 + c_in;
  const int col_u2 = cb * 16 + in_row16;
  const size_t stride_u2 = static_cast<size_t>(K) >> 3;
  const uint2* w_in_u2 = reinterpret_cast<const uint2*>(w_u32);
  uint2* w_out_u2 = reinterpret_cast<uint2*>(out_w);
  const bool aligned_row_off = ((row_offset & 127) == 0);

  __shared__ unsigned int s_tile[32][5];

#pragma unroll
  for (int pass = 0; pass < 8; ++pass) {
    const int r_in = pass * 16 + warp * 2 + row_in_warp;  // 0..127
    const int r = rb * 128 + r_in;
    const bool valid = (r < N) && (g < k_groups);

    int q[8];
    int qmax = 0;
    if (valid) {
      uint2 raw = w_in_u2[static_cast<size_t>(r) * stride_u2 + static_cast<size_t>(col_u2)];
      if (!w_is_signed) {
        raw.x ^= 0x80808080u;
        raw.y ^= 0x80808080u;
      }
      q[0] = static_cast<int>(static_cast<signed char>(raw.x & 0xFFu));
      q[1] = static_cast<int>(static_cast<signed char>((raw.x >> 8) & 0xFFu));
      q[2] = static_cast<int>(static_cast<signed char>((raw.x >> 16) & 0xFFu));
      q[3] = static_cast<int>(static_cast<signed char>((raw.x >> 24) & 0xFFu));
      q[4] = static_cast<int>(static_cast<signed char>(raw.y & 0xFFu));
      q[5] = static_cast<int>(static_cast<signed char>((raw.y >> 8) & 0xFFu));
      q[6] = static_cast<int>(static_cast<signed char>((raw.y >> 16) & 0xFFu));
      q[7] = static_cast<int>(static_cast<signed char>((raw.y >> 24) & 0xFFu));
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const int aq = (q[k] < 0) ? -q[k] : q[k];
        if (aq > qmax) qmax = aq;
      }
    }

    // Unconditional 4-lane warp reduction (all 32 lanes active -> zero UB).
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 1, 4));
    qmax = max(qmax, __shfl_xor_sync(0xFFFFFFFFu, qmax, 2, 4));

    unsigned int q_s = 0u;
    if (valid) {
      const float sc = __half2float(w_sc[static_cast<size_t>(r) * k_groups + g]);
      const float amax = isfinite(sc)
          ? (static_cast<float>(qmax) * fabsf(sc))
          : __int_as_float(0x7fc00000);
      float inv = 0.0f;
      qi21_mx_f32_to_ue8m0_ceil(amax, q_s, inv);

      uint2 out2 = make_uint2(0u, 0u);
      if (inv > 0.0f) {
        const float mul = sc * inv;
        out2.x = qi21_mx_pack_f32x4_to_e4m3x4(
            static_cast<float>(q[0]) * mul,
            static_cast<float>(q[1]) * mul,
            static_cast<float>(q[2]) * mul,
            static_cast<float>(q[3]) * mul);
        out2.y = qi21_mx_pack_f32x4_to_e4m3x4(
            static_cast<float>(q[4]) * mul,
            static_cast<float>(q[5]) * mul,
            static_cast<float>(q[6]) * mul,
            static_cast<float>(q[7]) * mul);
      }
      w_out_u2[static_cast<size_t>(row_offset + r) * stride_u2 + static_cast<size_t>(col_u2)] =
          out2;
    }

    const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 0);
    const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 4);
    const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 8);
    const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 12);
    if (in_row16 == 0) {
      const unsigned int packed = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
      if (aligned_row_off) {
        s_tile[r_in & 31][r_in >> 5] = packed;
      } else if (r < N) {
        reinterpret_cast<unsigned int*>(out_s_swz)[
            qi21_mx_swz_u32_idx(row_offset + r, cb, cbg_cnt)] = packed;
      }
    }
  }

  if (aligned_row_off) {
    __syncthreads();
    if (tid < 32) {
      const uint4 sv = make_uint4(
          s_tile[tid][0], s_tile[tid][1], s_tile[tid][2], s_tile[tid][3]);
      const size_t out_rb = static_cast<size_t>((row_offset >> 7) + rb);
      reinterpret_cast<uint4*>(out_s_swz)[
          (out_rb * static_cast<size_t>(cbg_cnt) + static_cast<size_t>(cb)) * 32u +
          static_cast<size_t>(tid)] = sv;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. Scale-Only AdaLN + LayerNorm + MXFP8 Quantize (`qi21_ln_mod_4096_mxfp8`)
//    BF16, C == 4096. Preserves tid*2 / tid*2+1 reduction & qi21_mx_clamp_var!
//    Outputs:
//      out_m      [B, S, 4096] BF16 (written iff EMIT_M != 0)
//      out_xq     [M, 1024] u32     (packed 4096 E4M3 bytes per row, M = B*S)
//      out_xs_swz [pad_m, 128] u8   (F8_128x4 swizzled UE8M0, zero-pads M..pad_m)
//    Grid: dim3(min(pad_m, 1048576), 1, 1), Block: dim3(256, 1, 1).
// ============================================================================
template <int HAS_PREFIX, int PRECOMPUTED, int EMIT_M>
__global__ __launch_bounds__(256) void qi21_ln_mod_4096_mxfp8(
    const nv_bfloat16* __restrict__ x,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    nv_bfloat16* __restrict__ out_m,
    unsigned int* __restrict__ out_xq,
    unsigned char* __restrict__ out_xs_swz,
    int B,
    int S,
    int prefix_len,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  constexpr float kInvC = 1.0f / 4096.0f;
  const long long M = static_cast<long long>(B) * static_cast<long long>(S);
  if (M <= 0) {
    return;
  }
  const long long pad_m = ((M + 127ll) / 128ll) * 128ll;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i0 = tid * 2;
  const int i1 = i0 + 1;
  const int grp8 = lane & ~7;
  const int cb = tid >> 3;  // 0..31 (cbg_cnt = 32 for K = 4096)

  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  uint4* xq16 = reinterpret_cast<uint4*>(out_xq);
  unsigned int* xs_swz_u32 = reinterpret_cast<unsigned int*>(out_xs_swz);

  for (long long m = static_cast<long long>(blockIdx.x); m < pad_m;
       m += static_cast<long long>(gridDim.x)) {
    if (m >= M) {
      if (tid < 32) {
        xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), tid, 32)] = 0u;
      }
      continue;
    }

    const int b = (B == 1) ? 0 : static_cast<int>(m / S);
    const long long s = (B == 1) ? m : (m - static_cast<long long>(b) * S);
    const size_t row8 = static_cast<size_t>(m) * 512u;
    const size_t sc_t_boff =
        static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b);
    const size_t sc_0_boff = (HAS_PREFIX != 0)
        ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b))
        : 0u;

    const uint4 ux0 = x8[row8 + static_cast<size_t>(i0)];
    const uint4 ux1 = x8[row8 + static_cast<size_t>(i1)];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);

    float v[16];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a = __bfloat1622float2(p0[k]);
      v[k * 2] = a.x;
      v[k * 2 + 1] = a.y;
      sum += a.x + a.y;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 a = __bfloat1622float2(p1[k]);
      v[8 + k * 2] = a.x;
      v[8 + k * 2 + 1] = a.y;
      sum += a.x + a.y;
    }

    const float mean = qi21_mx_block256_sum(sum, smem_sum, lane, warp) * kInvC;

    float vsq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] -= mean;
      vsq += v[k] * v[k];
    }

    const float var = qi21_mx_block256_sum(vsq, smem_var, lane, warp) * kInvC;
    const float inv_std = rsqrtf(qi21_mx_clamp_var(var) + eps);
    const bool use_prefix = (HAS_PREFIX != 0) && (s < prefix_len);

    float sc[16];
    if constexpr (PRECOMPUTED != 0) {
      const int f0 = tid * 4;
      const float4* scf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_0_raw) + sc_0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_t_raw) + sc_t_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 s4 = scf[f0 + k];
        sc[k * 4 + 0] = s4.x;
        sc[k * 4 + 1] = s4.y;
        sc[k * 4 + 2] = s4.z;
        sc[k * 4 + 3] = s4.w;
      }
    } else {
      const uint4* sc8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_0_raw) + sc_0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_t_raw) + sc_t_boff);
      const uint4 us0 = sc8[i0];
      const uint4 us1 = sc8[i1];
      const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&us0);
      const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&us1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s0[k]);
        sc[k * 2] = a.x + 1.0f;
        sc[k * 2 + 1] = a.y + 1.0f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s1[k]);
        sc[8 + k * 2] = a.x + 1.0f;
        sc[8 + k * 2 + 1] = a.y + 1.0f;
      }
    }

    nv_bfloat16 bf[EMIT_M != 0 ? 16 : 1];
    float fq[16];
    float amax = 0.0f;
    unsigned int nf_any = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const nv_bfloat16 bfk = __float2bfloat16((v[k] * inv_std) * sc[k]);
      if constexpr (EMIT_M != 0) {
        bf[k] = bfk;
      }
      const float fk = __bfloat162float(bfk);
      fq[k] = fk;
      if (isfinite(fk)) {
        amax = fmaxf(amax, fabsf(fk));
      } else {
        nf_any = 1u;
      }
    }

    if constexpr (EMIT_M != 0) {
      uint4* out_m8 = reinterpret_cast<uint4*>(out_m);
      uint4 uo0, uo1;
      nv_bfloat16* e0 = reinterpret_cast<nv_bfloat16*>(&uo0);
      nv_bfloat16* e1 = reinterpret_cast<nv_bfloat16*>(&uo1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        e0[k] = bf[k];
        e1[k] = bf[8 + k];
      }
      out_m8[row8 + static_cast<size_t>(i0)] = uo0;
      out_m8[row8 + static_cast<size_t>(i1)] = uo1;
    } else {
      (void)bf;
    }

    // 2-lane reduction -> 32-element MXFP8 group.
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 1, 2);

    unsigned int q_s = 0u;
    float inv = 0.0f;
    if (nf_any == 0u) {
      qi21_mx_f32_to_ue8m0_ceil(amax, q_s, inv);
    }

    uint4 xq_val = make_uint4(0u, 0u, 0u, 0u);
    if (inv > 0.0f) {
      xq_val.x = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[0] * inv, fq[1] * inv, fq[2] * inv, fq[3] * inv);
      xq_val.y = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[4] * inv, fq[5] * inv, fq[6] * inv, fq[7] * inv);
      xq_val.z = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[8] * inv, fq[9] * inv, fq[10] * inv, fq[11] * inv);
      xq_val.w = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[12] * inv, fq[13] * inv, fq[14] * inv, fq[15] * inv);
    }
    xq16[static_cast<size_t>(m) * 256u + static_cast<size_t>(tid)] = xq_val;

    const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 0);
    const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 2);
    const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 4);
    const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 6);
    if ((lane & 7) == 0) {
      xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), cb, 32)] =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }

    if (m + static_cast<long long>(gridDim.x) < M) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3. Tanh-Gated Residual Add + Scale-Only AdaLN + LN + MXFP8 Quantize
//    (`qi21_tanh_gated_add_ln_mod_4096_mxfp8`)
//    BF16, C == 4096. Computes h = BF16(x + tanh(gate) * delta) before LN.
//    Outputs:
//      h_out      [B, S, 4096] BF16 (written iff EMIT_H != 0)
//      out_m      [B, S, 4096] BF16 (written iff EMIT_M != 0)
//      out_xq     [M, 1024] u32     (packed 4096 E4M3 bytes per row, M = B*S)
//      out_xs_swz [pad_m, 128] u8   (F8_128x4 swizzled UE8M0, zero-pads M..pad_m)
//    Grid: dim3(min(pad_m, 1048576), 1, 1), Block: dim3(256, 1, 1).
// ============================================================================
template <int HAS_PREFIX, int PRECOMPUTED, int EMIT_H, int EMIT_M>
__global__ __launch_bounds__(256) void qi21_tanh_gated_add_ln_mod_4096_mxfp8(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ delta,
    const void* __restrict__ gate_t_raw,
    const void* __restrict__ gate_0_raw,
    const void* __restrict__ scale_t_raw,
    const void* __restrict__ scale_0_raw,
    nv_bfloat16* __restrict__ h_out,
    nv_bfloat16* __restrict__ out_m,
    unsigned int* __restrict__ out_xq,
    unsigned char* __restrict__ out_xs_swz,
    int B,
    int S,
    int prefix_len,
    int gate_t_stride_b,
    int gate_0_stride_b,
    int scale_t_stride_b,
    int scale_0_stride_b,
    float eps) {
  constexpr float kInvC = 1.0f / 4096.0f;
  const long long M = static_cast<long long>(B) * static_cast<long long>(S);
  if (M <= 0) {
    return;
  }
  const long long pad_m = ((M + 127ll) / 128ll) * 128ll;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int i0 = tid * 2;
  const int i1 = i0 + 1;
  const int grp8 = lane & ~7;
  const int cb = tid >> 3;

  __shared__ float smem_sum[8];
  __shared__ float smem_var[8];

  const uint4* x8 = reinterpret_cast<const uint4*>(x);
  const uint4* d8 = reinterpret_cast<const uint4*>(delta);
  uint4* xq16 = reinterpret_cast<uint4*>(out_xq);
  unsigned int* xs_swz_u32 = reinterpret_cast<unsigned int*>(out_xs_swz);

  for (long long m = static_cast<long long>(blockIdx.x); m < pad_m;
       m += static_cast<long long>(gridDim.x)) {
    if (m >= M) {
      if (tid < 32) {
        xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), tid, 32)] = 0u;
      }
      continue;
    }

    const int b = (B == 1) ? 0 : static_cast<int>(m / S);
    const long long s = (B == 1) ? m : (m - static_cast<long long>(b) * S);
    const size_t row8 = static_cast<size_t>(m) * 512u;
    const bool use_prefix = (HAS_PREFIX != 0) && (s < prefix_len);

    const size_t gt_boff =
        static_cast<size_t>(b) * static_cast<size_t>(gate_t_stride_b);
    const size_t g0_boff = (HAS_PREFIX != 0)
        ? (static_cast<size_t>(b) * static_cast<size_t>(gate_0_stride_b))
        : 0u;
    const size_t st_boff =
        static_cast<size_t>(b) * static_cast<size_t>(scale_t_stride_b);
    const size_t s0_boff = (HAS_PREFIX != 0)
        ? (static_cast<size_t>(b) * static_cast<size_t>(scale_0_stride_b))
        : 0u;

    const uint4 ux0 = x8[row8 + static_cast<size_t>(i0)];
    const uint4 ux1 = x8[row8 + static_cast<size_t>(i1)];
    const uint4 ud0 = d8[row8 + static_cast<size_t>(i0)];
    const uint4 ud1 = d8[row8 + static_cast<size_t>(i1)];
    const __nv_bfloat162* px0 = reinterpret_cast<const __nv_bfloat162*>(&ux0);
    const __nv_bfloat162* px1 = reinterpret_cast<const __nv_bfloat162*>(&ux1);
    const __nv_bfloat162* pd0 = reinterpret_cast<const __nv_bfloat162*>(&ud0);
    const __nv_bfloat162* pd1 = reinterpret_cast<const __nv_bfloat162*>(&ud1);

    float gv[16];
    if constexpr (PRECOMPUTED != 0) {
      const int f0 = tid * 4;
      const float4* gf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(gate_0_raw) + g0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(gate_t_raw) + gt_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 g4 = gf[f0 + k];
        gv[k * 4 + 0] = g4.x;
        gv[k * 4 + 1] = g4.y;
        gv[k * 4 + 2] = g4.z;
        gv[k * 4 + 3] = g4.w;
      }
    } else {
      const uint4* g8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(gate_0_raw) + g0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(gate_t_raw) + gt_boff);
      const uint4 ug0 = g8[i0];
      const uint4 ug1 = g8[i1];
      const __nv_bfloat162* pg0 = reinterpret_cast<const __nv_bfloat162*>(&ug0);
      const __nv_bfloat162* pg1 = reinterpret_cast<const __nv_bfloat162*>(&ug1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(pg0[k]);
        gv[k * 2] = tanhf(a.x);
        gv[k * 2 + 1] = tanhf(a.y);
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(pg1[k]);
        gv[8 + k * 2] = tanhf(a.x);
        gv[8 + k * 2 + 1] = tanhf(a.y);
      }
    }

    nv_bfloat16 ht[16];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(px0[k]);
      const float2 df = __bfloat1622float2(pd0[k]);
      ht[k * 2] = __float2bfloat16(xf.x + gv[k * 2] * df.x);
      ht[k * 2 + 1] = __float2bfloat16(xf.y + gv[k * 2 + 1] * df.y);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 xf = __bfloat1622float2(px1[k]);
      const float2 df = __bfloat1622float2(pd1[k]);
      ht[8 + k * 2] = __float2bfloat16(xf.x + gv[8 + k * 2] * df.x);
      ht[8 + k * 2 + 1] = __float2bfloat16(xf.y + gv[8 + k * 2 + 1] * df.y);
    }

    if constexpr (EMIT_H != 0) {
      uint4* h8 = reinterpret_cast<uint4*>(h_out);
      uint4 uh0, uh1;
      nv_bfloat16* eh0 = reinterpret_cast<nv_bfloat16*>(&uh0);
      nv_bfloat16* eh1 = reinterpret_cast<nv_bfloat16*>(&uh1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        eh0[k] = ht[k];
        eh1[k] = ht[8 + k];
      }
      h8[row8 + static_cast<size_t>(i0)] = uh0;
      h8[row8 + static_cast<size_t>(i1)] = uh1;
    }

    float v[16];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] = __bfloat162float(ht[k]);
      sum += v[k];
    }

    const float mean = qi21_mx_block256_sum(sum, smem_sum, lane, warp) * kInvC;

    float vsq = 0.0f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      v[k] -= mean;
      vsq += v[k] * v[k];
    }

    const float var = qi21_mx_block256_sum(vsq, smem_var, lane, warp) * kInvC;
    const float inv_std = rsqrtf(qi21_mx_clamp_var(var) + eps);

    float sc[16];
    if constexpr (PRECOMPUTED != 0) {
      const int f0 = tid * 4;
      const float4* scf = use_prefix
          ? reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_0_raw) + s0_boff)
          : reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(scale_t_raw) + st_boff);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float4 s4 = scf[f0 + k];
        sc[k * 4 + 0] = s4.x;
        sc[k * 4 + 1] = s4.y;
        sc[k * 4 + 2] = s4.z;
        sc[k * 4 + 3] = s4.w;
      }
    } else {
      const uint4* sc8 = use_prefix
          ? reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_0_raw) + s0_boff)
          : reinterpret_cast<const uint4*>(
                reinterpret_cast<const nv_bfloat16*>(scale_t_raw) + st_boff);
      const uint4 us0 = sc8[i0];
      const uint4 us1 = sc8[i1];
      const __nv_bfloat162* s0 = reinterpret_cast<const __nv_bfloat162*>(&us0);
      const __nv_bfloat162* s1 = reinterpret_cast<const __nv_bfloat162*>(&us1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s0[k]);
        sc[k * 2] = a.x + 1.0f;
        sc[k * 2 + 1] = a.y + 1.0f;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 a = __bfloat1622float2(s1[k]);
        sc[8 + k * 2] = a.x + 1.0f;
        sc[8 + k * 2 + 1] = a.y + 1.0f;
      }
    }

    nv_bfloat16 bf[EMIT_M != 0 ? 16 : 1];
    float fq[16];
    float amax = 0.0f;
    unsigned int nf_any = 0u;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
      const nv_bfloat16 bfk = __float2bfloat16((v[k] * inv_std) * sc[k]);
      if constexpr (EMIT_M != 0) {
        bf[k] = bfk;
      }
      const float fk = __bfloat162float(bfk);
      fq[k] = fk;
      if (isfinite(fk)) {
        amax = fmaxf(amax, fabsf(fk));
      } else {
        nf_any = 1u;
      }
    }

    if constexpr (EMIT_M != 0) {
      uint4* out_m8 = reinterpret_cast<uint4*>(out_m);
      uint4 uo0, uo1;
      nv_bfloat16* e0 = reinterpret_cast<nv_bfloat16*>(&uo0);
      nv_bfloat16* e1 = reinterpret_cast<nv_bfloat16*>(&uo1);
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        e0[k] = bf[k];
        e1[k] = bf[8 + k];
      }
      out_m8[row8 + static_cast<size_t>(i0)] = uo0;
      out_m8[row8 + static_cast<size_t>(i1)] = uo1;
    } else {
      (void)bf;
    }

    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 2));
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 1, 2);

    unsigned int q_s = 0u;
    float inv = 0.0f;
    if (nf_any == 0u) {
      qi21_mx_f32_to_ue8m0_ceil(amax, q_s, inv);
    }

    uint4 xq_val = make_uint4(0u, 0u, 0u, 0u);
    if (inv > 0.0f) {
      xq_val.x = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[0] * inv, fq[1] * inv, fq[2] * inv, fq[3] * inv);
      xq_val.y = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[4] * inv, fq[5] * inv, fq[6] * inv, fq[7] * inv);
      xq_val.z = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[8] * inv, fq[9] * inv, fq[10] * inv, fq[11] * inv);
      xq_val.w = qi21_mx_pack_f32x4_to_e4m3x4(
          fq[12] * inv, fq[13] * inv, fq[14] * inv, fq[15] * inv);
    }
    xq16[static_cast<size_t>(m) * 256u + static_cast<size_t>(tid)] = xq_val;

    const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 0);
    const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 2);
    const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 4);
    const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, grp8 + 6);
    if ((lane & 7) == 0) {
      xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), cb, 32)] =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }

    if (m + static_cast<long long>(gridDim.x) < M) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4. SDPA BHSD/BSHD [B, H, S, 128] (or pair x0/x1 [1, H, S, 128]) -> MXFP8
//    (`qi21_bhsd_to_mxfp8<PAIR_MODE>`)
//    Outputs:
//      out_xq     [M, H * 32] u32   (packed H * 128 E4M3 bytes/row)
//      out_xs_swz [pad_m, H * 4] u8 (F8_128x4 swizzled UE8M0, zero-pads M..pad_m)
//    where M = PAIR_MODE ? (2 * S) : (B * S), pad_m = ceil_128(M).
//    Zero SMEM, zero barriers: 4 warps = 4 heads/CTA, 1 head = 1 cb tile (128).
//    Grid: dim3(min(pad_m, 1048576), ceil(H / 4), 1), Block: dim3(128, 1, 1).
// ============================================================================
template <int PAIR_MODE>
__global__ __launch_bounds__(128) void qi21_bhsd_to_mxfp8(
    const nv_bfloat16* __restrict__ x0,
    const nv_bfloat16* __restrict__ x1,
    unsigned int* __restrict__ out_xq,
    unsigned char* __restrict__ out_xs_swz,
    int B,
    int H,
    int S,
    int x0_is_bshd = 0,
    int x1_is_bshd = 0) {
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const long long h = static_cast<long long>(blockIdx.y) * 4ll + warp;
  const long long M = (PAIR_MODE != 0)
      ? (2ll * static_cast<long long>(S))
      : (static_cast<long long>(B) * static_cast<long long>(S));
  if (h >= H || M <= 0) {
    return;
  }
  const long long pad_m = ((M + 127ll) / 128ll) * 128ll;
  if (static_cast<long long>(blockIdx.x) >= pad_m) {
    return;
  }

  unsigned int* xs_swz_u32 = reinterpret_cast<unsigned int*>(out_xs_swz);

  for (long long m = static_cast<long long>(blockIdx.x); m < pad_m;
       m += static_cast<long long>(gridDim.x)) {
    if (m >= M) {
      if (lane == 0) {
        xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), static_cast<int>(h), H)] = 0u;
      }
      continue;
    }

    const nv_bfloat16* src_head;
    if constexpr (PAIR_MODE != 0) {
      const bool use_x1 = (m >= S);
      const long long s = use_x1 ? (m - S) : m;
      const nv_bfloat16* base_ptr = use_x1 ? x1 : x0;
      const bool bshd = use_x1 ? (x1_is_bshd != 0) : (x0_is_bshd != 0);
      const size_t head_idx = bshd
          ? (static_cast<size_t>(s) * static_cast<size_t>(H) + static_cast<size_t>(h))
          : (static_cast<size_t>(h) * static_cast<size_t>(S) + static_cast<size_t>(s));
      src_head = base_ptr + head_idx * 128u;
    } else {
      size_t head_idx;
      if (x0_is_bshd != 0) {
        head_idx = static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(h);
      } else {
        const long long b = (B == 1) ? 0ll : (m / S);
        const long long s = (B == 1) ? m : (m - b * S);
        head_idx =
            (static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h)) *
                static_cast<size_t>(S) +
            static_cast<size_t>(s);
      }
      src_head = x0 + head_idx * 128u;
    }

    const uint2 raw = reinterpret_cast<const uint2*>(src_head)[lane];
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f01 = __bfloat1622float2(p2[0]);
    const float2 f23 = __bfloat1622float2(p2[1]);
    const float f[4] = {f01.x, f01.y, f23.x, f23.y};

    float amax = 0.0f;
    unsigned int nf_any = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (isfinite(f[k])) {
        amax = fmaxf(amax, fabsf(f[k]));
      } else {
        nf_any = 1u;
      }
    }

    // 8 contiguous lanes x 4 elems = 32-element MXFP8 group.
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4, 8));
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 1, 8);
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 2, 8);
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 4, 8);

    unsigned int q_s = 0u;
    float inv = 0.0f;
    if (nf_any == 0u) {
      qi21_mx_f32_to_ue8m0_ceil(amax, q_s, inv);
    }

    unsigned int xq_val = 0u;
    if (inv > 0.0f) {
      xq_val = qi21_mx_pack_f32x4_to_e4m3x4(
          f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv);
    }
    const size_t dst_head =
        static_cast<size_t>(m) * static_cast<size_t>(H) + static_cast<size_t>(h);
    out_xq[dst_head * 32u + static_cast<size_t>(lane)] = xq_val;

    const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, 0);
    const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, 8);
    const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, 16);
    const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, 24);
    if (lane == 0) {
      xs_swz_u32[qi21_mx_swz_u32_idx(static_cast<int>(m), static_cast<int>(h), H)] =
          s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
}

// ============================================================================
// 5. Fused SwiGLU + MXFP8 Quantize (`qi21_swiglu_to_mxfp8`)
//    Input:  gu [M, 2 * N] BF16 (row m: gate[0..N) at +0, up[0..N) at +N)
//    Output: out_xq     [M, N/4] u32          (packed N E4M3 bytes/row)
//            out_xs_swz [pad_m, pad_4(N/32)] u8 (F8_128x4 swizzled, 0-padded)
//    16 contiguous lanes/row -> 256B coalesced gate/up loads, 128B xq stores,
//    512B coalesced F8_128x4 scale tile stores (zero tail-padding kernel!).
//    Grid: dim3(ceil_4(N/32)/4, ceil_128(M)/128, 1), Block: dim3(256, 1, 1).
//    Requires: M >= 1, N >= 32 && N % 32 == 0.
// ============================================================================
__global__ __launch_bounds__(256, 4) void qi21_swiglu_to_mxfp8(
    const nv_bfloat16* __restrict__ gu,
    unsigned int* __restrict__ out_xq,
    unsigned char* __restrict__ out_xs_swz,
    int M,
    int N) {
  const int n_groups = N >> 5;
  const int cbg_cnt = (n_groups + 3) >> 2;
  const int cb = static_cast<int>(blockIdx.x);
  const int rb = static_cast<int>(blockIdx.y);
  if (cb >= cbg_cnt) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int row_in_warp = lane >> 4;  // 0..1 (2 rows/warp)
  const int in_row16 = lane & 15;     // 0..15 (128 elems = 16 uint4s contiguous)
  const int base16 = lane & ~15;

  const int col8 = cb * 16 + in_row16;
  const int n_u4 = N >> 3;            // N / 8 BF16s per uint4
  const size_t gu_stride_u4 = static_cast<size_t>(N) >> 2;  // 2*N / 8
  const size_t xq_stride_u2 = static_cast<size_t>(N) >> 3;  // N / 8 bytes = N/4 u32 / 2
  const uint4* gu_u4 = reinterpret_cast<const uint4*>(gu);
  uint2* xq_u2 = reinterpret_cast<uint2*>(out_xq);

  __shared__ unsigned int s_tile[32][5];

#pragma unroll
  for (int pass = 0; pass < 8; ++pass) {
    const int r_in = pass * 16 + warp * 2 + row_in_warp;  // 0..127
    const int r = rb * 128 + r_in;
    const bool valid = (r < M) && (col8 < n_u4);

    float y[8];
    float amax = 0.0f;
    unsigned int nf_any = 0u;
    if (valid) {
      const size_t row_off = static_cast<size_t>(r) * gu_stride_u4 +
          static_cast<size_t>(col8);
      const uint4 rg = gu_u4[row_off];
      const uint4 ru = gu_u4[row_off + static_cast<size_t>(n_u4)];
      const __nv_bfloat162* pg = reinterpret_cast<const __nv_bfloat162*>(&rg);
      const __nv_bfloat162* pu = reinterpret_cast<const __nv_bfloat162*>(&ru);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float2 fg = __bfloat1622float2(pg[k]);
        const float2 fu = __bfloat1622float2(pu[k]);
        const float y0 = qi21_mx_silu_f32(fg.x) * fu.x;
        const float y1 = qi21_mx_silu_f32(fg.y) * fu.y;
        y[k * 2] = y0;
        y[k * 2 + 1] = y1;
        if (isfinite(y0)) {
          amax = fmaxf(amax, fabsf(y0));
        } else {
          nf_any = 1u;
        }
        if (isfinite(y1)) {
          amax = fmaxf(amax, fabsf(y1));
        } else {
          nf_any = 1u;
        }
      }
    }

    // Unconditional 4-lane warp reduction (4 lanes x 8 elems = 32-elem MXFP8 group).
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2, 4));
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 1, 4);
    nf_any |= __shfl_xor_sync(0xFFFFFFFFu, nf_any, 2, 4);

    unsigned int q_s = 0u;
    if (valid) {
      float inv = 0.0f;
      if (nf_any == 0u) {
        qi21_mx_f32_to_ue8m0_ceil(amax, q_s, inv);
      }
      uint2 out2 = make_uint2(0u, 0u);
      if (inv > 0.0f) {
        out2.x = qi21_mx_pack_f32x4_to_e4m3x4(
            y[0] * inv, y[1] * inv, y[2] * inv, y[3] * inv);
        out2.y = qi21_mx_pack_f32x4_to_e4m3x4(
            y[4] * inv, y[5] * inv, y[6] * inv, y[7] * inv);
      }
      xq_u2[static_cast<size_t>(r) * xq_stride_u2 + static_cast<size_t>(col8)] = out2;
    }

    const unsigned int s0 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 0);
    const unsigned int s1 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 4);
    const unsigned int s2 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 8);
    const unsigned int s3 = __shfl_sync(0xFFFFFFFFu, q_s, base16 + 12);
    if (in_row16 == 0) {
      s_tile[r_in & 31][r_in >> 5] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
  }
  __syncthreads();

  if (tid < 32) {
    const uint4 sv = make_uint4(
        s_tile[tid][0], s_tile[tid][1], s_tile[tid][2], s_tile[tid][3]);
    reinterpret_cast<uint4*>(out_xs_swz)[
        (static_cast<size_t>(rb) * static_cast<size_t>(cbg_cnt) +
         static_cast<size_t>(cb)) * 32u +
        static_cast<size_t>(tid)] = sv;
  }
}
)cuda"
