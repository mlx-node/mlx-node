R"cuda(
// ============================================================================
// NemoChonk CUDA Quantizers, Linear, Split2, LM Head, TopK16 & Sparse Sampler
//   Requires ptx_helpers.cu.inc and hy4_fp4_helpers.cu.inc prepended.
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define NC_HAS_HW_BF16_FP8_FP4_CVT 1
#else
#define NC_HAS_HW_BF16_FP8_FP4_CVT 0
#endif

// Exact UE8M0 scale byte -> FP32 (bit-exact with Metal `nc_qlm_decode_e8m0`):
//   0      -> 2^-127 (0x00400000u)
//   1..254 -> 2^(b - 127)
//   255    -> quiet NaN (0x7FC00000u)
__device__ __forceinline__ float nc_decode_ue8m0(unsigned int b) {
  const unsigned int e = b & 0xFFu;
  return __uint_as_float(
      (e == 0u) ? 0x00400000u : ((e == 255u) ? 0x7FC00000u : (e << 23)));
}

// Bit-exact match to MLX `fp8.h::fp8_e4m3` & Metal `nc_qlm_fp8_e4m3_encode`
// (round-to-nearest-even, saturating +-448, preserving NaN as 0x7F/0xFF).
__device__ __forceinline__ unsigned char nc_fp8_e4m3_encode(float f) {
  const unsigned int fp8_max = 543u << 21u;
  const unsigned int denorm_mask = 141u << 23u;
  unsigned int f_bits = __float_as_uint(f);
  const unsigned int sign = f_bits & 0x80000000u;
  f_bits ^= sign;
  unsigned char bits;
  if (f_bits >= fp8_max) {
    bits = (f_bits > 0x7F800000u) ? 0x7Fu : 0x7Eu;
  } else if (f_bits < (121u << 23u)) {
    f_bits = __float_as_uint(
        __fadd_rn(__uint_as_float(f_bits), __uint_as_float(denorm_mask)));
    bits = static_cast<unsigned char>(f_bits - denorm_mask);
  } else {
    const unsigned char mant_odd = static_cast<unsigned char>((f_bits >> 20u) & 1u);
    f_bits += (static_cast<unsigned int>(7 - 127) << 23u) + 0x7FFFFu;
    f_bits += mant_odd;
    bits = static_cast<unsigned char>(f_bits >> 20u);
  }
  bits |= static_cast<unsigned char>(sign >> 24u);
  return bits;
}

__device__ __forceinline__ unsigned char nc_f32_to_e8m0(float s, float& s_eff) {
  if (!isfinite(s)) {
    s_eff = 0.0f;
    return 0xFFu;
  }
  if (!(s > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float min_scale = __uint_as_float(0x00400000u);  // 2^-127
  if (s <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  const unsigned int bits = __float_as_uint(s);
  unsigned int exp_byte = (bits >> 23u) & 0xFFu;
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = __uint_as_float(exp_byte << 23u);
  return static_cast<unsigned char>(exp_byte);
}

__device__ __forceinline__ unsigned char nc_ue8m0_ceil_from_amax_fp8(
    float amax, float& s_eff) {
  if (!(amax > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float r = __fmul_rn(amax, 1.0f / 448.0f);
  const float min_scale = __uint_as_float(0x00400000u);  // 2^-127 (sb=0)
  const float min_norm = __uint_as_float(0x00800000u);   // 2^-126 (sb=1)
  const float max_scale = __uint_as_float(0x7F000000u);  // 2^127  (sb=254)
  if (r <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  if (r <= min_norm) {
    s_eff = min_norm;
    return 0x01u;
  }
  if (r >= max_scale) {
    s_eff = max_scale;
    return 0xFEu;
  }
  const unsigned int bits = __float_as_uint(r);
  unsigned int exp_byte = (bits >> 23u) & 0xFFu;
  if ((bits & 0x007FFFFFu) != 0u) {
    exp_byte += 1u;
  }
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = __uint_as_float(exp_byte << 23u);
  return static_cast<unsigned char>(exp_byte);
}

__device__ __forceinline__ unsigned char nc_fp4_e2m1_encode(float x) {
  if (isnan(x)) {
    return 0x7u;
  }
  const unsigned char sign_bit = signbit(x) ? 0x8u : 0x0u;
  x = fabsf(x);
  unsigned char bits;
  if (x > 5.0f) {
    bits = 0x7u;
  } else if (x >= 3.5f) {
    bits = 0x6u;
  } else if (x > 2.5f) {
    bits = 0x5u;
  } else if (x >= 1.75f) {
    bits = 0x4u;
  } else if (x > 1.25f) {
    bits = 0x3u;
  } else if (x >= 0.75f) {
    bits = 0x2u;
  } else if (x > 0.25f) {
    bits = 0x1u;
  } else {
    bits = 0x0u;
  }
  return static_cast<unsigned char>(bits | sign_bit);
}

__device__ __forceinline__ unsigned char nc_ue8m0_ceil_from_amax_fp4(
    float amax, float& s_eff) {
  if (!(amax > 0.0f)) {
    s_eff = 0.0f;
    return 0x00u;
  }
  const float r = __fdiv_rn(amax, 6.0f);
  const float min_scale = __uint_as_float(0x00400000u);  // 2^-127 (sb=0)
  const float min_norm = __uint_as_float(0x00800000u);   // 2^-126 (sb=1)
  const float max_scale = __uint_as_float(0x7F000000u);  // 2^127  (sb=254)
  if (r <= min_scale) {
    s_eff = min_scale;
    return 0x00u;
  }
  if (r <= min_norm) {
    s_eff = min_norm;
    return 0x01u;
  }
  if (r >= max_scale) {
    s_eff = max_scale;
    return 0xFEu;
  }
  const unsigned int bits = __float_as_uint(r);
  unsigned int exp_byte = (bits >> 23u) & 0xFFu;
  if ((bits & 0x007FFFFFu) != 0u) {
    exp_byte += 1u;
  }
  if (exp_byte > 0xFEu) {
    exp_byte = 0xFEu;
  }
  s_eff = __uint_as_float(exp_byte << 23u);
  return static_cast<unsigned char>(exp_byte);
}

__device__ __forceinline__ unsigned int nc_pack_fp4_8(
    float4 v0, float4 v1, float inv_s) {
  const unsigned int n0 = nc_fp4_e2m1_encode(__fmul_rn(v0.x, inv_s));
  const unsigned int n1 = nc_fp4_e2m1_encode(__fmul_rn(v0.y, inv_s));
  const unsigned int n2 = nc_fp4_e2m1_encode(__fmul_rn(v0.z, inv_s));
  const unsigned int n3 = nc_fp4_e2m1_encode(__fmul_rn(v0.w, inv_s));
  const unsigned int n4 = nc_fp4_e2m1_encode(__fmul_rn(v1.x, inv_s));
  const unsigned int n5 = nc_fp4_e2m1_encode(__fmul_rn(v1.y, inv_s));
  const unsigned int n6 = nc_fp4_e2m1_encode(__fmul_rn(v1.z, inv_s));
  const unsigned int n7 = nc_fp4_e2m1_encode(__fmul_rn(v1.w, inv_s));
  return n0 | (n1 << 4u) | (n2 << 8u) | (n3 << 12u) |
      (n4 << 16u) | (n5 << 20u) | (n6 << 24u) | (n7 << 28u);
}

__device__ __forceinline__ unsigned int nc_e4m3x2_to_bf16x2(
    unsigned short pair16) {
#if NC_HAS_HW_BF16_FP8_FP4_CVT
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

__device__ __forceinline__ float2 nc_e4m3x2_to_f2(unsigned short pair16) {
#if NC_HAS_HW_BF16_FP8_FP4_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif HY4_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = hy4_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ unsigned int nc_e2m1x2_to_bf16x2(
    unsigned int byte8) {
#if NC_HAS_HW_BF16_FP8_FP4_CVT
  unsigned int out;
  unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#else
  return hy4_e2m1x2_to_bf16x2(byte8);
#endif
}

__device__ __forceinline__ float2 nc_e2m1x2_to_f2(unsigned int byte8) {
  const unsigned int bf2 = nc_e2m1x2_to_bf16x2(byte8);
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
}

__device__ __forceinline__ unsigned int nc_mul_bf16x2_u32(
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

__device__ __forceinline__ void nc_prescale_w_bf16(
    unsigned int a_lo[4], unsigned int a_hi[4],
    unsigned int sb0, unsigned int sb1) {
  const unsigned int s0_bf2 = (sb0 << 7u) | (sb0 << 23u);
  const unsigned int s1_bf2 = (sb1 << 7u) | (sb1 << 23u);
  a_lo[0] = nc_mul_bf16x2_u32(a_lo[0], s0_bf2);
  a_lo[1] = nc_mul_bf16x2_u32(a_lo[1], s1_bf2);
  a_lo[2] = nc_mul_bf16x2_u32(a_lo[2], s0_bf2);
  a_lo[3] = nc_mul_bf16x2_u32(a_lo[3], s1_bf2);
  a_hi[0] = nc_mul_bf16x2_u32(a_hi[0], s0_bf2);
  a_hi[1] = nc_mul_bf16x2_u32(a_hi[1], s1_bf2);
  a_hi[2] = nc_mul_bf16x2_u32(a_hi[2], s0_bf2);
  a_hi[3] = nc_mul_bf16x2_u32(a_hi[3], s1_bf2);
}

template <bool HAS_CLAMP>
__device__ __forceinline__ nv_bfloat16 nc_bf16_linear_epilogue(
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

__device__ __forceinline__ bool nc_argmax_better(
    float cand_v, int cand_i, float best_v, int best_i) {
  return cand_i >= 0 &&
      (best_i < 0 || cand_v > best_v || (cand_v == best_v && cand_i < best_i));
}

__device__ __forceinline__ bool nc_topk_better(
    float cand_v, int cand_i, float best_v, int best_i) {
  return cand_i >= 0 && !isnan(cand_v) &&
      (best_i < 0 || cand_v > best_v || (cand_v == best_v && cand_i < best_i));
}
)cuda"
R"cuda(
// ============================================================================
// 1a. nc_mxfp8_pack_with_scale
//     Grid: (ceil(total_words / 256), 1, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_mxfp8_pack_with_scale(
    const unsigned char* __restrict__ w_raw,
    const float* __restrict__ qscale_w,
    unsigned int* __restrict__ w_packed,
    unsigned char* __restrict__ e8m0_scales,
    unsigned long long n_rows,
    unsigned int K,
    unsigned int flags) {
  const unsigned long long words_per_row = static_cast<unsigned long long>(K >> 2u);
  const unsigned long long total_words = n_rows * words_per_row;
  const unsigned long long word_idx =
      static_cast<unsigned long long>(blockIdx.x) * 256ull + threadIdx.x;
  if (word_idx >= total_words) {
    return;
  }
  const unsigned long long group_idx = word_idx >> 3u;
  const unsigned int word_in_group = static_cast<unsigned int>(word_idx & 7ull);

  float s_eff = 0.0f;
  const unsigned char sb = nc_f32_to_e8m0(qscale_w[group_idx], s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  const bool w_is_f32 = (flags & 1u) != 0u;
  float4 vals;
  if (w_is_f32) {
    vals = reinterpret_cast<const float4*>(w_raw)[word_idx];
  } else {
    const uint2 raw = reinterpret_cast<const uint2*>(w_raw)[word_idx];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    const float2 f0 = __bfloat1622float2(p[0]);
    const float2 f1 = __bfloat1622float2(p[1]);
    vals = make_float4(f0.x, f0.y, f1.x, f1.y);
  }

  unsigned char b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  if (s_eff > 0.0f) {
    const float inv_s = __fdiv_rn(1.0f, s_eff);
    b0 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.x, inv_s), -448.0f), 448.0f));
    b1 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.y, inv_s), -448.0f), 448.0f));
    b2 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.z, inv_s), -448.0f), 448.0f));
    b3 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.w, inv_s), -448.0f), 448.0f));
  }
  w_packed[word_idx] =
      static_cast<unsigned int>(b0) |
      (static_cast<unsigned int>(b1) << 8u) |
      (static_cast<unsigned int>(b2) << 16u) |
      (static_cast<unsigned int>(b3) << 24u);
}

// ============================================================================
// 1b. nc_mxfp8_quantize
//     Grid: (ceil(total_groups / 32), 1, 1), Block: (256, 1, 1)
//     8 consecutive lanes pack one 32-element group (32 groups/CTA, 0 barriers).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_mxfp8_quantize(
    const unsigned char* __restrict__ w_raw,
    unsigned int* __restrict__ w_packed,
    unsigned char* __restrict__ e8m0_scales,
    unsigned long long n_rows,
    unsigned int K,
    unsigned int flags) {
  const unsigned long long total_groups = n_rows * static_cast<unsigned long long>(K >> 5u);
  const unsigned int tid = threadIdx.x;
  const unsigned long long group_idx =
      static_cast<unsigned long long>(blockIdx.x) * 32ull + (tid >> 3u);
  const bool valid = (group_idx < total_groups);
  const unsigned int word_in_group = tid & 7u;
  const unsigned long long word_idx = (group_idx << 3u) + word_in_group;
  const bool w_is_f32 = (flags & 1u) != 0u;

  float4 vals = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (valid) {
    if (w_is_f32) {
      vals = reinterpret_cast<const float4*>(w_raw)[word_idx];
    } else {
      const uint2 raw = reinterpret_cast<const uint2*>(w_raw)[word_idx];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p[0]);
      const float2 f1 = __bfloat1622float2(p[1]);
      vals = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
  }

  float amax = fmaxf(
      fmaxf(fabsf(vals.x), fabsf(vals.y)),
      fmaxf(fabsf(vals.z), fabsf(vals.w)));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

  if (!valid) {
    return;
  }

  float s_eff = 0.0f;
  const unsigned char sb = nc_ue8m0_ceil_from_amax_fp8(amax, s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  unsigned char b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
  if (s_eff > 0.0f) {
    const float inv_s = __fdiv_rn(1.0f, s_eff);
    b0 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.x, inv_s), -448.0f), 448.0f));
    b1 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.y, inv_s), -448.0f), 448.0f));
    b2 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.z, inv_s), -448.0f), 448.0f));
    b3 = nc_fp8_e4m3_encode(fminf(fmaxf(__fmul_rn(vals.w, inv_s), -448.0f), 448.0f));
  }
  w_packed[word_idx] =
      static_cast<unsigned int>(b0) |
      (static_cast<unsigned int>(b1) << 8u) |
      (static_cast<unsigned int>(b2) << 16u) |
      (static_cast<unsigned int>(b3) << 24u);
}

// ============================================================================
// 1c. nc_mxfp4_quantize
//     Grid: (ceil(total_groups / 64), 1, 1), Block: (256, 1, 1)
//     4 consecutive lanes pack one 32-element group (8 elems -> 4 bytes U32/lane).
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nc_mxfp4_quantize(
    const unsigned char* __restrict__ w_raw,
    unsigned int* __restrict__ w_packed,
    unsigned char* __restrict__ e8m0_scales,
    unsigned long long n_rows,
    unsigned int K,
    unsigned int flags) {
  const unsigned long long total_groups = n_rows * static_cast<unsigned long long>(K >> 5u);
  const unsigned int tid = threadIdx.x;
  const unsigned long long group_idx =
      static_cast<unsigned long long>(blockIdx.x) * 64ull + (tid >> 2u);
  const bool valid = (group_idx < total_groups);
  const unsigned int word_in_group = tid & 3u;
  const unsigned long long word_idx = (group_idx << 2u) + word_in_group;
  const bool w_is_f32 = (flags & 1u) != 0u;

  float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (valid) {
    if (w_is_f32) {
      const float4* src4 = reinterpret_cast<const float4*>(w_raw);
      v0 = src4[word_idx * 2ull + 0ull];
      v1 = src4[word_idx * 2ull + 1ull];
    } else {
      const uint4 raw = reinterpret_cast<const uint4*>(w_raw)[word_idx];
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p[0]);
      const float2 f1 = __bfloat1622float2(p[1]);
      const float2 f2 = __bfloat1622float2(p[2]);
      const float2 f3 = __bfloat1622float2(p[3]);
      v0 = make_float4(f0.x, f0.y, f1.x, f1.y);
      v1 = make_float4(f2.x, f2.y, f3.x, f3.y);
    }
  }

  float amax = fmaxf(
      fmaxf(fmaxf(fabsf(v0.x), fabsf(v1.x)), fmaxf(fabsf(v0.y), fabsf(v1.y))),
      fmaxf(fmaxf(fabsf(v0.z), fabsf(v1.z)), fmaxf(fabsf(v0.w), fabsf(v1.w))));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));

  if (!valid) {
    return;
  }

  float s_eff = 0.0f;
  const unsigned char sb = nc_ue8m0_ceil_from_amax_fp4(amax, s_eff);
  if (word_in_group == 0u) {
    e8m0_scales[group_idx] = sb;
  }

  unsigned int packed = 0u;
  if (s_eff > 0.0f) {
    packed = nc_pack_fp4_8(v0, v1, __fdiv_rn(1.0f, s_eff));
  }
  w_packed[word_idx] = packed;
}
)cuda"
R"cuda(
// ============================================================================
// 2a. BF16 Streaming uint4 Warp GEMV / Few-Row Kernel (M <= 8)
//     0 SMEM (carveout=0 for max L1), 2x unrolled ld.global.cs.v4.u32.
//     OUT_MODE 0: bf16_linear (+ optional fused ClampedReLU2)
//     OUT_MODE 1: bf16_linear_split2 (writes out0 & out1 in 1 launch)
//     OUT_MODE 2: lm_head_f32 (writes FP32 directly)
//     Grid: dim3((N + NUM_WARPS - 1) / NUM_WARPS, ceil(M / M_CAP), 1), Block: dim3(32, NUM_WARPS, 1)
// ============================================================================
template <int M_CAP>
__device__ __forceinline__ void nc_bf16_u4_step(
    const uint4& wv,
    const uint4* __restrict__ x_u4,
    size_t x_stride_u4,
    int kv,
    int M,
    float acc[M_CAP]) {
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
  const float2 w0 = __bfloat1622float2(wp[0]);
  const float2 w1 = __bfloat1622float2(wp[1]);
  const float2 w2 = __bfloat1622float2(wp[2]);
  const float2 w3 = __bfloat1622float2(wp[3]);
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      const uint4 xv = x_u4[static_cast<size_t>(m) * x_stride_u4 + kv];
      const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
      const float2 x0 = __bfloat1622float2(xp[0]);
      const float2 x1 = __bfloat1622float2(xp[1]);
      const float2 x2 = __bfloat1622float2(xp[2]);
      const float2 x3 = __bfloat1622float2(xp[3]);
      float d = acc[m];
      d = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, d));
      d = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, d));
      d = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, d));
      d = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, d));
      acc[m] = d;
    }
  }
}

template <int M_CAP, int NUM_WARPS, int OUT_MODE, bool HAS_CLAMP>
__global__ __launch_bounds__(NUM_WARPS * 32, 4) void nc_bf16_u4(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    void* __restrict__ out0,
    void* __restrict__ out1,
    int M, int N, int K, int split_n, float clamp_scale) {
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int n = static_cast<int>(blockIdx.x) * NUM_WARPS + warp;
  const int m0 = static_cast<int>(blockIdx.y) * M_CAP;
  const int m_rem = M - m0;
  if (n >= N || m_rem <= 0) {
    return;
  }

  const int k_vec = K >> 3;  // K / 8 (uint4 = 8 bf16)
  const uint4* w_row =
      reinterpret_cast<const uint4*>(w) + static_cast<size_t>(n) * k_vec;
  const uint4* x_u4 =
      reinterpret_cast<const uint4*>(x) + static_cast<size_t>(m0) * k_vec;

  float acc0[M_CAP];
  float acc1[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    acc0[m] = 0.0f;
    acc1[m] = 0.0f;
  }

  int kv = lane;
#pragma unroll 1
  for (; kv + 32 < k_vec; kv += 64) {
    const uint4 wv0 = ptx_ld_cs_u4(w_row + kv);
    const uint4 wv1 = ptx_ld_cs_u4(w_row + kv + 32);
    nc_bf16_u4_step<M_CAP>(wv0, x_u4, static_cast<size_t>(k_vec), kv, m_rem, acc0);
    nc_bf16_u4_step<M_CAP>(wv1, x_u4, static_cast<size_t>(k_vec), kv + 32, m_rem, acc1);
  }
  if (kv < k_vec) {
    const uint4 wv0 = ptx_ld_cs_u4(w_row + kv);
    nc_bf16_u4_step<M_CAP>(wv0, x_u4, static_cast<size_t>(k_vec), kv, m_rem, acc0);
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < m_rem) {
      const float v = hy4_warp_sum(acc0[m] + acc1[m]);
      if (lane == 0) {
        const size_t gm = static_cast<size_t>(m0 + m);
        if constexpr (OUT_MODE == 0) {
          reinterpret_cast<nv_bfloat16*>(out0)[gm * N + n] =
              nc_bf16_linear_epilogue<HAS_CLAMP>(v, clamp_scale);
        } else if constexpr (OUT_MODE == 1) {
          const nv_bfloat16 bv = __float2bfloat16_rn(v);
          if (n < split_n) {
            reinterpret_cast<nv_bfloat16*>(out0)[gm * split_n + n] = bv;
          } else {
            const int n1_stride = N - split_n;
            reinterpret_cast<nv_bfloat16*>(out1)[
                gm * n1_stride + (n - split_n)] = bv;
          }
        } else {
          reinterpret_cast<float*>(out0)[gm * N + n] = v;
        }
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2a-bis. BF16 Single-Pass Few-Row Tensor Core MMA (M = 5..24, 1x DRAM weight read)
//         2-stage cp.async.cg (K_TILE = 256 BF16 = 8 KB/stage), 8 warps = 256 thr,
//         BN = 16 rows/CTA, persistent CTA row loop with inter-row cp.async pipelining,
//         0 bank conflicts, supports arbitrary K >= 8 (K % 8 == 0), arbitrary N & split_n.
//         OUT_MODE 0: bf16_linear (+ optional fused ClampedReLU2)
//         OUT_MODE 1: bf16_linear_split2 (100% bit-exact with bf16_linear!)
//         OUT_MODE 2: lm_head_f32 (direct exact FP32 logits)
//         Grid: dim3(persistent_ctas, 1, 1), Block: dim3(32, 8, 1)
// ============================================================================
template <int M_TILES, int OUT_MODE, bool HAS_CLAMP>
__global__ __launch_bounds__(256, M_TILES <= 2 ? 4 : 3)
void nc_bf16_few_mma(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    void* __restrict__ out0,
    void* __restrict__ out1,
    int M, int N, int K, int split_n, float clamp_scale) {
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
  const int tail_k = K & 255;    // multiple of 8
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 3;

  __shared__ uint4 s_w[2][16][32];  // 16 KB (2 stages x 8 KB, 0 bank conflicts)
  static_assert(sizeof(s_w[0]) >= 8 * 256 * sizeof(float), "stage must fit reduce buffer");

  const int ld_row = tid >> 4;
  const int ld_col = tid & 15;
  const int ld_rperm = ((ld_row & 1) << 2) | ((ld_row >> 1) & 3);
  const int ld_swz0 = ld_col ^ ld_rperm;

  const int col_u4 = warp * 4 + t;
  const int g_rperm = ((g & 1) << 2) | (g >> 1);
  const int swz_col = col_u4 ^ g_rperm;

  const uint4* w_base_u4 = reinterpret_cast<const uint4*>(w) + ld_col;
  const uint4* x_base_u4 = reinterpret_cast<const uint4*>(x) + col_u4;
  const uint4* x_g_u4 = x_base_u4 + static_cast<size_t>(g) * w_stride_u4;
  const size_t x_step8_u4 = w_stride_u4 * 8;

  const int init_ld_r = (row_start + ld_row < N) ? (row_start + ld_row) : (N - 1);
  const uint4* w_load_ptr = w_base_u4 + static_cast<size_t>(init_ld_r) * w_stride_u4;

  int stage = 0;
  if (num_tiles > 0) {
    ptx_cp_async16_cg(&s_w[0][ld_row][ld_swz0], w_load_ptr);
    ptx_cp_async16_cg(&s_w[0][ld_row][ld_swz0 + 16], w_load_ptr + 16);
    ptx_cp_commit();
    ptx_cp_wait<0>();
    __syncthreads();
  }

  for (int row0 = row_start; row0 < N; row0 += row_step) {
    const int next_row0 = row0 + row_step;
    const bool has_next_row = (next_row0 < N);

    float total[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
      total[mt][0] = 0.0f;
      total[mt][1] = 0.0f;
      total[mt][2] = 0.0f;
      total[mt][3] = 0.0f;
    }

    int cur = stage;
    if (num_tiles > 0) {
#pragma unroll 1
      for (int i = 0; i < num_tiles; ++i) {
        const int nxt = cur ^ 1;
        if (i + 1 < num_tiles) {
          const uint4* w_nxt = w_load_ptr + static_cast<size_t>(i + 1) * 32;
          ptx_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0], w_nxt);
          ptx_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0 + 16], w_nxt + 16);
          ptx_cp_commit();
        } else if (has_next_row) {
          const int next_ld_r =
              (next_row0 + ld_row < N) ? (next_row0 + ld_row) : (N - 1);
          w_load_ptr = w_base_u4 + static_cast<size_t>(next_ld_r) * w_stride_u4;
          ptx_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0], w_load_ptr);
          ptx_cp_async16_cg(&s_w[nxt][ld_row][ld_swz0 + 16], w_load_ptr + 16);
          ptx_cp_commit();
        }

        const uint4 w0 = s_w[cur][g][swz_col];
        const uint4 w1 = s_w[cur][g + 8][swz_col];
        const size_t x_tile_off = static_cast<size_t>(i) * 32;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const uint4 xv = (m_idx < M)
              ? x_g_u4[static_cast<size_t>(mt) * x_step8_u4 + x_tile_off]
              : make_uint4(0u, 0u, 0u, 0u);
          ptx_mma_m16n8k16_bf16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
          ptx_mma_m16n8k16_bf16(
              total[mt][0], total[mt][1], total[mt][2], total[mt][3],
              w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
        }

        if (i + 1 < num_tiles) {
          ptx_cp_wait<0>();
          __syncthreads();
          cur = nxt;
        } else {
          stage = nxt;
        }
      }
    }

    if (tail_k > 0) {
      const int r0 = (row0 + g < N) ? (row0 + g) : (N - 1);
      const int r1 = (row0 + g + 8 < N) ? (row0 + g + 8) : (N - 1);
      for (int k_base = num_tiles * 256 + warp * 16; k_base < K; k_base += 128) {
        const int k_off = k_base + t * 4;
        const bool valid_k = (k_off < K);
        const uint2 w0 = valid_k
            ? *reinterpret_cast<const uint2*>(
                  w + static_cast<size_t>(r0) * static_cast<size_t>(K) + k_off)
            : make_uint2(0u, 0u);
        const uint2 w1 = valid_k
            ? *reinterpret_cast<const uint2*>(
                  w + static_cast<size_t>(r1) * static_cast<size_t>(K) + k_off)
            : make_uint2(0u, 0u);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
          const int m_idx = mt * 8 + g;
          const uint2 xb = (m_idx < M && valid_k)
              ? *reinterpret_cast<const uint2*>(
                    x + static_cast<size_t>(m_idx) * static_cast<size_t>(K) + k_off)
              : make_uint2(0u, 0u);
          ptx_mma_m16n8k16_bf16(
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
        if constexpr (OUT_MODE == 0) {
          reinterpret_cast<nv_bfloat16*>(out0)[static_cast<size_t>(m) * N + n_col] =
              nc_bf16_linear_epilogue<HAS_CLAMP>(sum, clamp_scale);
        } else if constexpr (OUT_MODE == 1) {
          const nv_bfloat16 bv = __float2bfloat16_rn(sum);
          if (n_col < split_n) {
            reinterpret_cast<nv_bfloat16*>(out0)[static_cast<size_t>(m) * split_n + n_col] = bv;
          } else {
            const int n1_stride = N - split_n;
            reinterpret_cast<nv_bfloat16*>(out1)[
                static_cast<size_t>(m) * n1_stride + (n_col - split_n)] = bv;
          }
        } else {
          reinterpret_cast<float*>(out0)[static_cast<size_t>(m) * N + n_col] = sum;
        }
      }
    }

    if (has_next_row) {
      if (num_tiles > 0) {
        ptx_cp_wait<0>();
      }
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2b. BF16 2-Stage cp.async.cg + m16n8k16 Tensor Core MMA Prefill GEMM
//     (BM=32 BN=64 4 warps 12 KB SMEM; BM=64 BN=128 8 warps 24 KB SMEM; BK=32)
//     Zero bank conflicts (4 uint4s/row = 16 banks -> even/odd rows cover all 32).
//     Supports arbitrary K >= 8 (K % 8 == 0), arbitrary M, N, split_n.
//     OUT_MODE 0: bf16_linear (+ optional fused ClampedReLU2)
//     OUT_MODE 1: bf16_linear_split2 (direct out0/out1 write)
//     OUT_MODE 2: lm_head_f32 (direct FP32 write, also accelerates MoE router)
//     Grid: dim3(ceil(M / BM) * ceil(N / BN), 1, 1), Block: dim3(32, BN/16, 1)
// ============================================================================
template <int BM, int BN, int OUT_MODE, bool HAS_CLAMP>
__global__ __launch_bounds__((BN / 16) * 32, (BN == 64) ? 4 : 2)
void nc_bf16_gemm_mma(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    void* __restrict__ out0,
    void* __restrict__ out1,
    int M, int N, int K, int split_n, float clamp_scale) {
  constexpr int NUM_WARPS = BN / 16;
  constexpr int M_SLICES = BM / 8;
  constexpr int THREADS = NUM_WARPS * 32;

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
      alignas(16) uint4 w[2][BN][4];             // 8 KB (BN=64) / 16 KB (BN=128)
      alignas(16) uint4 x[2][BM][4];             // 4 KB (BM=32) / 8 KB (BM=64)
    } pipe;
    alignas(16) nv_bfloat16 s_bf16[NUM_WARPS][16][16];
    alignas(16) float s_f32[NUM_WARPS][16][17];
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 5;   // full 32-bf16 steps (4 uint4s)
  const int tail_k = K & 31;    // 0, 8, 16, or 24
  const size_t stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * THREADS + tid;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c];
      if (gn < N) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int total_x = load_x_rows * 4;
    for (int idx = tid; idx < total_x; idx += THREADS) {
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      uint4* dst = &sh.pipe.x[st][r][c];
      if (gm < M) {
        ptx_cp_async16_ca(
            dst, x_u4 + static_cast<size_t>(gm) * stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx_cp_commit();
  };

  float tot[M_SLICES][4];
#pragma unroll
  for (int ms = 0; ms < M_SLICES; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

  if (k_steps > 0) {
    load_stage(0, 0);
  }

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int cur = step & 1;
    const int nxt = step + 1;
    ptx_cp_wait<0>();
    __syncthreads();
    if (nxt < k_steps) {
      load_stage(nxt & 1, nxt);
    }

    const uint4 w0 = sh.pipe.w[cur][r0][t];
    const uint4 w1 = sh.pipe.w[cur][r1][t];
#pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
      if (ms < n_slices) {
        const uint4 xv = sh.pipe.x[cur][ms * 8 + g][t];
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
      }
    }
  }

  if (tail_k > 0) {
    const int k_u4 = k_steps * 4 + t;
    const bool valid_k = (k_u4 < static_cast<int>(stride_u4));
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const uint4 w0 = (gn0 < N && valid_k)
        ? w_u4[static_cast<size_t>(gn0) * stride_u4 + k_u4]
        : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (gn1 < N && valid_k)
        ? w_u4[static_cast<size_t>(gn1) * stride_u4 + k_u4]
        : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
      if (ms < n_slices) {
        const int gm = m0 + ms * 8 + g;
        const uint4 xv = (gm < M && valid_k)
            ? x_u4[static_cast<size_t>(gm) * stride_u4 + k_u4]
            : make_uint4(0u, 0u, 0u, 0u);
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
      }
    }
  }
  __syncthreads();

  const int w_col0 = n0 + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
  if constexpr (OUT_MODE == 2) {
    float* out_f32 = reinterpret_cast<float*>(out0);
    const bool full_n16 = (w_col0 + 16 <= N) && ((N & 3) == 0);
#pragma unroll
    for (int pass = 0; pass < (BM / 16); ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_f32[warp][2 * t][g]         = tot[s0][0];
        sh.s_f32[warp][2 * t + 1][g]     = tot[s0][1];
        sh.s_f32[warp][2 * t][g + 8]     = tot[s0][2];
        sh.s_f32[warp][2 * t + 1][g + 8] = tot[s0][3];
        if (s1 < n_slices) {
          sh.s_f32[warp][8 + 2 * t][g]         = tot[s1][0];
          sh.s_f32[warp][8 + 2 * t + 1][g]     = tot[s1][1];
          sh.s_f32[warp][8 + 2 * t][g + 8]     = tot[s1][2];
          sh.s_f32[warp][8 + 2 * t + 1][g + 8] = tot[s1][3];
        }
        __syncwarp();
        if (full_n16) {
#pragma unroll
          for (int it = 0; it < 2; ++it) {
            const int idx = it * 32 + lane;
            const int r_in = idx >> 2;
            const int c4 = idx & 3;
            const int r_loc = pass * 16 + r_in;
            if (r_loc < cnt) {
              const float* src = &sh.s_f32[warp][r_in][c4 * 4];
              *reinterpret_cast<float4*>(
                  out_f32 + static_cast<size_t>(m0 + r_loc) * N + w_col0 + c4 * 4) =
                  make_float4(src[0], src[1], src[2], src[3]);
            }
          }
        } else {
          for (int i = lane; i < 256; i += 32) {
            const int r_in = i >> 4;
            const int c_in = i & 15;
            const int r_loc = pass * 16 + r_in;
            const int gn = w_col0 + c_in;
            if (r_loc < cnt && gn < N) {
              out_f32[static_cast<size_t>(m0 + r_loc) * N + gn] =
                  sh.s_f32[warp][r_in][c_in];
            }
          }
        }
        __syncwarp();
      }
    }
  } else {
    nv_bfloat16* o0 = reinterpret_cast<nv_bfloat16*>(out0);
    nv_bfloat16* o1 = reinterpret_cast<nv_bfloat16*>(out1);
    const int n1_stride = N - split_n;
    const bool all_in_0 = (OUT_MODE == 0) || (w_col0 + 16 <= split_n);
    const bool all_in_1 = (OUT_MODE == 1) && (w_col0 >= split_n);
    const bool vec_o0 = all_in_0 && (w_col0 + 16 <= (OUT_MODE == 0 ? N : split_n)) &&
        (((OUT_MODE == 0 ? N : split_n) & 7) == 0);
    const bool vec_o1 = all_in_1 && (w_col0 + 16 <= N) &&
        ((n1_stride & 7) == 0) && (((w_col0 - split_n) & 7) == 0);
#pragma unroll
    for (int pass = 0; pass < (BM / 16); ++pass) {
      if (pass < n_passes) {
        const int s0 = pass * 2;
        const int s1 = s0 + 1;
        sh.s_bf16[warp][2 * t][g]         = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][0], clamp_scale);
        sh.s_bf16[warp][2 * t + 1][g]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][1], clamp_scale);
        sh.s_bf16[warp][2 * t][g + 8]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][2], clamp_scale);
        sh.s_bf16[warp][2 * t + 1][g + 8] = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][3], clamp_scale);
        if (s1 < n_slices) {
          sh.s_bf16[warp][8 + 2 * t][g]         = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][0], clamp_scale);
          sh.s_bf16[warp][8 + 2 * t + 1][g]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][1], clamp_scale);
          sh.s_bf16[warp][8 + 2 * t][g + 8]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][2], clamp_scale);
          sh.s_bf16[warp][8 + 2 * t + 1][g + 8] = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][3], clamp_scale);
        }
        __syncwarp();
        if (vec_o0) {
          const int r_in = lane >> 1;
          const int half = lane & 1;
          const int r_loc = pass * 16 + r_in;
          if (r_loc < cnt) {
            const size_t row_s = static_cast<size_t>(OUT_MODE == 0 ? N : split_n);
            *(reinterpret_cast<uint4*>(o0 + static_cast<size_t>(m0 + r_loc) * row_s + w_col0) + half) =
                reinterpret_cast<const uint4*>(sh.s_bf16[warp][r_in])[half];
          }
        } else if (vec_o1) {
          const int r_in = lane >> 1;
          const int half = lane & 1;
          const int r_loc = pass * 16 + r_in;
          if (r_loc < cnt) {
            *(reinterpret_cast<uint4*>(
                  o1 + static_cast<size_t>(m0 + r_loc) * n1_stride + (w_col0 - split_n)) + half) =
                reinterpret_cast<const uint4*>(sh.s_bf16[warp][r_in])[half];
          }
        } else {
          for (int i = lane; i < 256; i += 32) {
            const int r_in = i >> 4;
            const int c_in = i & 15;
            const int r_loc = pass * 16 + r_in;
            const int gn = w_col0 + c_in;
            if (r_loc < cnt && gn < N) {
              const nv_bfloat16 v = sh.s_bf16[warp][r_in][c_in];
              if constexpr (OUT_MODE == 0) {
                o0[static_cast<size_t>(m0 + r_loc) * N + gn] = v;
              } else {
                if (gn < split_n) {
                  o0[static_cast<size_t>(m0 + r_loc) * split_n + gn] = v;
                } else {
                  o1[static_cast<size_t>(m0 + r_loc) * n1_stride + (gn - split_n)] = v;
                }
              }
            }
          }
        }
        __syncwarp();
      }
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3. MXFP8 Linear Kernels (Decode M <= 8 uint4 + Prefill M > 8 2-Stage MMA)
// ============================================================================
__device__ __forceinline__ void nc_mxfp8_unpack8_f2(
    unsigned int u0, unsigned int u1, float2 wf[4]) {
  wf[0] = nc_e4m3x2_to_f2(static_cast<unsigned short>(u0 & 0xFFFFu));
  wf[1] = nc_e4m3x2_to_f2(static_cast<unsigned short>(u0 >> 16));
  wf[2] = nc_e4m3x2_to_f2(static_cast<unsigned short>(u1 & 0xFFFFu));
  wf[3] = nc_e4m3x2_to_f2(static_cast<unsigned short>(u1 >> 16));
}

__device__ __forceinline__ void nc_dot8_f2_bf16u4(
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
__device__ __forceinline__ void nc_mxfp8_u4_step(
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
    nc_mxfp8_unpack8_f2(wv.x, wv.y, wf);
    nc_dot8_f2_bf16u4(wf, x_col[0], d);
    nc_mxfp8_unpack8_f2(wv.z, wv.w, wf);
    nc_dot8_f2_bf16u4(wf, x_col[1], d);
    acc[0] = fmaf(sc, d, acc[0]);
  } else {
    float d[M_CAP];
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      d[m] = 0.0f;
    }
    float2 wf[4];
    nc_mxfp8_unpack8_f2(wv.x, wv.y, wf);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m < M) {
        nc_dot8_f2_bf16u4(wf, x_col[static_cast<size_t>(m) * x_stride_u4], d[m]);
      }
    }
    nc_mxfp8_unpack8_f2(wv.z, wv.w, wf);
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      if (m < M) {
        nc_dot8_f2_bf16u4(wf, x_col[static_cast<size_t>(m) * x_stride_u4 + 1], d[m]);
        acc[m] = fmaf(sc, d[m], acc[m]);
      }
    }
  }
}

__device__ __forceinline__ void nc_mxfp8_unpack_w_g32(
    unsigned int r0_u0, unsigned int r0_u1,
    unsigned int r1_u0, unsigned int r1_u1,
    unsigned int a_lo[4], unsigned int a_hi[4]) {
  a_lo[0] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 & 0xFFFFu));
  a_lo[1] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 & 0xFFFFu));
  a_lo[2] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u0 >> 16));
  a_lo[3] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u0 >> 16));

  a_hi[0] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 & 0xFFFFu));
  a_hi[1] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 & 0xFFFFu));
  a_hi[2] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r0_u1 >> 16));
  a_hi[3] = nc_e4m3x2_to_bf16x2(static_cast<unsigned short>(r1_u1 >> 16));
}

template <int M_CAP, int NUM_WARPS, bool HAS_CLAMP>
__global__ __launch_bounds__(NUM_WARPS * 32, 4) void nc_mxfp8_linear_u4(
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
    const float sc0 = nc_decode_ue8m0(s_row[u >> 1]);
    nc_mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
    const float sc1 = nc_decode_ue8m0(s_row[(u + 32) >> 1]);
    nc_mxfp8_u4_step<M_CAP>(
        wv1, sc1, x_u4, x_stride_u4, static_cast<size_t>(u + 32) * 2, M, acc);
  }
  if (u < num_u4) {
    const uint4 wv0 = ptx_ld_cs_u4(w_row + u);
    const float sc0 = nc_decode_ue8m0(s_row[u >> 1]);
    nc_mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
  }

#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    if (m < M) {
      const float v = hy4_warp_sum(acc[m]);
      if (lane == 0) {
        out[static_cast<size_t>(m) * N + n] =
            nc_bf16_linear_epilogue<HAS_CLAMP>(v, clamp_scale);
      }
    }
  }
}

)cuda"
R"cuda(
template <int BM, int BN, bool HAS_CLAMP>
__global__ __launch_bounds__((BN / 16) * 32, (BN == 64) ? 4 : 2)
void nc_mxfp8_gemm_mma(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    nv_bfloat16* __restrict__ out,
    int M, int N, int K, float clamp_scale) {
  constexpr int NUM_WARPS = BN / 16;
  constexpr int M_SLICES = BM / 8;
  constexpr int THREADS = NUM_WARPS * 32;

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
      alignas(16) uint4 w[2][BN][4];
      alignas(16) uint4 x[2][BM][8];
      alignas(16) unsigned char sc[2][BN][2];
    } pipe;
    alignas(16) nv_bfloat16 s_out[NUM_WARPS][16][16];
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;
  const bool has_tail32 = ((K & 63) != 0);
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const size_t sc_stride = static_cast<size_t>(K) >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * THREADS + tid;
      const int r = idx >> 2;
      const int c = idx & 3;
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
    for (int idx = tid; idx < total_x; idx += THREADS) {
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
      const int sc_r = tid >> 1;
      const int sc_c = tid & 1;
      const int gn = n0 + sc_r;
      sh.pipe.sc[st][sc_r][sc_c] = (gn < N)
          ? scales[static_cast<size_t>(gn) * sc_stride + static_cast<size_t>(step) * 2 + sc_c]
          : 0u;
    }
  };

  float tot[M_SLICES][4];
#pragma unroll
  for (int ms = 0; ms < M_SLICES; ++ms) {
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
      nc_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
      const float sc0 = nc_decode_ue8m0(sh.pipe.sc[cur][r0][grp]);
      const float sc1 = nc_decode_ue8m0(sh.pipe.sc[cur][r1][grp]);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
      for (int ms = 0; ms < M_SLICES; ++ms) {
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
    nc_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
    const float sc0 = (gn0 < N)
        ? nc_decode_ue8m0(scales[static_cast<size_t>(gn0) * sc_stride + grp_global])
        : 0.0f;
    const float sc1 = (gn1 < N)
        ? nc_decode_ue8m0(scales[static_cast<size_t>(gn1) * sc_stride + grp_global])
        : 0.0f;
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;
#pragma unroll
    for (int ms = 0; ms < M_SLICES; ++ms) {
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
  __syncthreads();

  const int w_col0 = n0 + warp * 16;
  const bool full_n16 = (w_col0 + 16 <= N) && ((N & 7) == 0);
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < (BM / 16); ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][0], clamp_scale);
      sh.s_out[warp][2 * t + 1][g]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][1], clamp_scale);
      sh.s_out[warp][2 * t][g + 8]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][2], clamp_scale);
      sh.s_out[warp][2 * t + 1][g + 8] = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s0][3], clamp_scale);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][0], clamp_scale);
        sh.s_out[warp][8 + 2 * t + 1][g]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][1], clamp_scale);
        sh.s_out[warp][8 + 2 * t][g + 8]     = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][2], clamp_scale);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = nc_bf16_linear_epilogue<HAS_CLAMP>(tot[s1][3], clamp_scale);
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
R"cuda(
// ============================================================================
// 4a. Stage-1 LM Head Argmax: BF16 & MXFP8 (U4 Decode + MMA Prefill) + Shared S2
//     Each split covers 64 vocab rows: num_splits = (V + 63) / 64.
// ============================================================================
__device__ __forceinline__ void nc_warp_argmax_mma_tile(
    float tot[4][4], int n_slices, int m0, int cnt, int v_base_warp, int V,
    int split, int num_splits, int warp, int g, int t, int lane,
    float s_v[32][4], int s_i[32][4],
    float* __restrict__ partial_vals, int* __restrict__ partial_idxs) {
  const float neg_inf = -__int_as_float(0x7f800000);
  const int v0 = v_base_warp + g;
  const int v1 = v_base_warp + g + 8;
  const int i0_valid = (v0 < V) ? v0 : -1;
  const int i1_valid = (v1 < V) ? v1 : -1;

#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    if (ms < n_slices) {
      float bv0 = (i0_valid >= 0) ? tot[ms][0] : neg_inf;
      int bi0 = i0_valid;
      if (nc_argmax_better(tot[ms][2], i1_valid, bv0, bi0)) {
        bv0 = tot[ms][2];
        bi0 = i1_valid;
      }
      float bv1 = (i0_valid >= 0) ? tot[ms][1] : neg_inf;
      int bi1 = i0_valid;
      if (nc_argmax_better(tot[ms][3], i1_valid, bv1, bi1)) {
        bv1 = tot[ms][3];
        bi1 = i1_valid;
      }
#pragma unroll
      for (int off = 16; off >= 4; off >>= 1) {
        const float ov0 = __shfl_xor_sync(0xFFFFFFFFu, bv0, off);
        const int oi0 = __shfl_xor_sync(0xFFFFFFFFu, bi0, off);
        if (nc_argmax_better(ov0, oi0, bv0, bi0)) {
          bv0 = ov0;
          bi0 = oi0;
        }
        const float ov1 = __shfl_xor_sync(0xFFFFFFFFu, bv1, off);
        const int oi1 = __shfl_xor_sync(0xFFFFFFFFu, bi1, off);
        if (nc_argmax_better(ov1, oi1, bv1, bi1)) {
          bv1 = ov1;
          bi1 = oi1;
        }
      }
      if (g == 0) {
        const int r_even = ms * 8 + 2 * t;
        s_v[r_even][warp] = bv0;
        s_i[r_even][warp] = bi0;
        s_v[r_even + 1][warp] = bv1;
        s_i[r_even + 1][warp] = bi1;
      }
    }
  }
  __syncthreads();

  if (warp == 0 && lane < cnt) {
    float bv = s_v[lane][0];
    int bi = s_i[lane][0];
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      if (nc_argmax_better(s_v[lane][s], s_i[lane][s], bv, bi)) {
        bv = s_v[lane][s];
        bi = s_i[lane][s];
      }
    }
    const size_t slot = static_cast<size_t>(m0 + lane) * num_splits + split;
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

template <int M_CAP>
__global__ __launch_bounds__(128, 4) void nc_lm_head_argmax_s1_u4(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  if (split >= num_splits) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int start = split * 64;
  const int end = min(start + 64, V);
  const int k_vec = K >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

  const float neg_inf = -__int_as_float(0x7f800000);
  float best_v[M_CAP];
  int best_i[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    best_v[m] = neg_inf;
    best_i[m] = -1;
  }

  for (int v_base = start; v_base < end; v_base += 4) {
    const int v = v_base + warp;
    if (v < end) {
      const uint4* w_row = w_u4 + static_cast<size_t>(v) * k_vec;
      float acc0[M_CAP];
      float acc1[M_CAP];
#pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
      }
      int kv = lane;
#pragma unroll 1
      for (; kv + 32 < k_vec; kv += 64) {
        const uint4 wv0 = ptx_ld_cs_u4(w_row + kv);
        const uint4 wv1 = ptx_ld_cs_u4(w_row + kv + 32);
        nc_bf16_u4_step<M_CAP>(wv0, x_u4, static_cast<size_t>(k_vec), kv, M, acc0);
        nc_bf16_u4_step<M_CAP>(wv1, x_u4, static_cast<size_t>(k_vec), kv + 32, M, acc1);
      }
      if (kv < k_vec) {
        const uint4 wv0 = ptx_ld_cs_u4(w_row + kv);
        nc_bf16_u4_step<M_CAP>(wv0, x_u4, static_cast<size_t>(k_vec), kv, M, acc0);
      }
#pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
          const float val = hy4_warp_sum(acc0[m] + acc1[m]);
          if (lane == 0 && nc_argmax_better(val, v, best_v[m], best_i[m])) {
            best_v[m] = val;
            best_i[m] = v;
          }
        }
      }
    }
  }

  __shared__ float tg_v[M_CAP][4];
  __shared__ int tg_i[M_CAP][4];
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      tg_v[m][warp] = best_v[m];
      tg_i[m][warp] = best_i[m];
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    float bv = tg_v[lane][0];
    int bi = tg_i[lane][0];
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const size_t slot = static_cast<size_t>(lane) * num_splits + split;
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_lm_head_argmax_s1_mma(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (split >= num_splits || m0 >= M) {
    return;
  }
  const int n0 = split * 64;
  const int cnt = min(32, M - m0);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][32][4];
    } pipe;
    struct {
      float v[32][4];
      int i[32][4];
    } red;
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 5;
  const size_t stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 128 + tid;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c];
      if (gn < V) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int total_x = load_x_rows * 4;
    for (int idx = tid; idx < total_x; idx += 128) {
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gm = m0 + r;
      uint4* dst = &sh.pipe.x[st][r][c];
      if (gm < M) {
        ptx_cp_async16_ca(
            dst, x_u4 + static_cast<size_t>(gm) * stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx_cp_commit();
  };

  float tot[4][4];
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }

  if (k_steps > 0) {
    load_stage(0, 0);
  }
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

#pragma unroll 1
  for (int step = 0; step < k_steps; ++step) {
    const int cur = step & 1;
    const int nxt = step + 1;
    ptx_cp_wait<0>();
    __syncthreads();
    if (nxt < k_steps) {
      load_stage(nxt & 1, nxt);
    }
    const uint4 w0 = sh.pipe.w[cur][r0][t];
    const uint4 w1 = sh.pipe.w[cur][r1][t];
#pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
      if (ms < n_slices) {
        const uint4 xv = sh.pipe.x[cur][ms * 8 + g][t];
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
        ptx_mma_m16n8k16_bf16(
            tot[ms][0], tot[ms][1], tot[ms][2], tot[ms][3],
            w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
      }
    }
  }
  __syncthreads();

  nc_warp_argmax_mma_tile(
      tot, n_slices, m0, cnt, n0 + warp * 16, V, split, num_splits,
      warp, g, t, lane, sh.red.v, sh.red.i, partial_vals, partial_idxs);
}

)cuda"
R"cuda(
template <int M_CAP>
__global__ __launch_bounds__(128, 4) void nc_mxfp8_lm_head_argmax_s1_u4(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  if (split >= num_splits) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int start = split * 64;
  const int end = min(start + 64, V);
  const int num_u4 = K >> 4;
  const int groups = K >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  const float neg_inf = -__int_as_float(0x7f800000);
  float best_v[M_CAP];
  int best_i[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    best_v[m] = neg_inf;
    best_i[m] = -1;
  }

  for (int v_base = start; v_base < end; v_base += 4) {
    const int v = v_base + warp;
    if (v < end) {
      const uint4* w_row = w_u4 + static_cast<size_t>(v) * num_u4;
      const unsigned char* s_row = scales + static_cast<size_t>(v) * groups;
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
        const float sc0 = nc_decode_ue8m0(s_row[u >> 1]);
        nc_mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
        const float sc1 = nc_decode_ue8m0(s_row[(u + 32) >> 1]);
        nc_mxfp8_u4_step<M_CAP>(
            wv1, sc1, x_u4, x_stride_u4, static_cast<size_t>(u + 32) * 2, M, acc);
      }
      if (u < num_u4) {
        const uint4 wv0 = ptx_ld_cs_u4(w_row + u);
        const float sc0 = nc_decode_ue8m0(s_row[u >> 1]);
        nc_mxfp8_u4_step<M_CAP>(wv0, sc0, x_u4, x_stride_u4, static_cast<size_t>(u) * 2, M, acc);
      }
#pragma unroll
      for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
          const float val = hy4_warp_sum(acc[m]);
          if (lane == 0 && nc_argmax_better(val, v, best_v[m], best_i[m])) {
            best_v[m] = val;
            best_i[m] = v;
          }
        }
      }
    }
  }

  __shared__ float tg_v[M_CAP][4];
  __shared__ int tg_i[M_CAP][4];
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      tg_v[m][warp] = best_v[m];
      tg_i[m][warp] = best_i[m];
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    float bv = tg_v[lane][0];
    int bi = tg_i[lane][0];
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const size_t slot = static_cast<size_t>(lane) * num_splits + split;
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

extern "C" __global__ __launch_bounds__(128, 4) void nc_mxfp8_lm_head_argmax_s1_mma(
    const nv_bfloat16* __restrict__ x,
    const unsigned int* __restrict__ w,
    const unsigned char* __restrict__ scales,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (split >= num_splits || m0 >= M) {
    return;
  }
  const int n0 = split * 64;
  const int cnt = min(32, M - m0);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][64][4];
      alignas(16) uint4 x[2][32][8];
      alignas(16) unsigned char sc[2][64][2];
    } pipe;
    struct {
      float v[32][4];
      int i[32][4];
    } red;
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;
  const bool has_tail32 = ((K & 63) != 0);
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 4;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const size_t sc_stride = static_cast<size_t>(K) >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = i * 128 + tid;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c ^ (r & 2)];
      if (gn < V) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 4 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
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
      const int sc_r = tid >> 1;
      const int sc_c = tid & 1;
      const int gn = n0 + sc_r;
      sh.pipe.sc[st][sc_r][sc_c] = (gn < V)
          ? scales[static_cast<size_t>(gn) * sc_stride + static_cast<size_t>(step) * 2 + sc_c]
          : 0u;
    }
  };

  float tot[4][4];
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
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
      nc_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
      const float sc0 = nc_decode_ue8m0(sh.pipe.sc[cur][r0][grp]);
      const float sc1 = nc_decode_ue8m0(sh.pipe.sc[cur][r1][grp]);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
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

  if (has_tail32) {
    const int grp_global = k_steps * 2;
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const size_t w_stride_u2 = static_cast<size_t>(K) >> 3;
    const uint2* w_u2 = reinterpret_cast<const uint2*>(w);
    const uint2 w0 = (gn0 < V)
        ? w_u2[static_cast<size_t>(gn0) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);
    const uint2 w1 = (gn1 < V)
        ? w_u2[static_cast<size_t>(gn1) * w_stride_u2 + static_cast<size_t>(grp_global) * 4 + t]
        : make_uint2(0u, 0u);
    unsigned int a_lo[4], a_hi[4];
    nc_mxfp8_unpack_w_g32(w0.x, w0.y, w1.x, w1.y, a_lo, a_hi);
    const float sc0 = (gn0 < V)
        ? nc_decode_ue8m0(scales[static_cast<size_t>(gn0) * sc_stride + grp_global])
        : 0.0f;
    const float sc1 = (gn1 < V)
        ? nc_decode_ue8m0(scales[static_cast<size_t>(gn1) * sc_stride + grp_global])
        : 0.0f;
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;
#pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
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
  __syncthreads();

  nc_warp_argmax_mma_tile(
      tot, n_slices, m0, cnt, n0 + warp * 16, V, split, num_splits,
      warp, g, t, lane, sh.red.v, sh.red.i, partial_vals, partial_idxs);
}
)cuda"
R"cuda(
// ============================================================================
// 4b. MXFP4 Helpers + Stage-1 Argmax (U4 + MMA) + Shared Stage-2 Argmax
// ============================================================================
__device__ __forceinline__ void nc_mxfp4_unpack8_f2(
    unsigned int word, float2 wf[4]) {
  wf[0] = nc_e2m1x2_to_f2(word & 0xFFu);
  wf[1] = nc_e2m1x2_to_f2((word >> 8u) & 0xFFu);
  wf[2] = nc_e2m1x2_to_f2((word >> 16u) & 0xFFu);
  wf[3] = nc_e2m1x2_to_f2(word >> 24u);
}

template <int M_CAP>
__device__ __forceinline__ void nc_mxfp4_dot32_step(
    const uint4& wq,
    float sc,
    const uint4* __restrict__ x_u4,
    size_t x_stride_u4,
    size_t g4,
    int m0,
    int nr,
    float acc[M_CAP]) {
  const uint4* x_col = x_u4 + static_cast<size_t>(m0) * x_stride_u4 + g4;
  if constexpr (M_CAP == 1) {
    float2 wf[4];
    float d = 0.0f;
    nc_mxfp4_unpack8_f2(wq.x, wf);
    nc_dot8_f2_bf16u4(wf, x_col[0], d);
    nc_mxfp4_unpack8_f2(wq.y, wf);
    nc_dot8_f2_bf16u4(wf, x_col[1], d);
    nc_mxfp4_unpack8_f2(wq.z, wf);
    nc_dot8_f2_bf16u4(wf, x_col[2], d);
    nc_mxfp4_unpack8_f2(wq.w, wf);
    nc_dot8_f2_bf16u4(wf, x_col[3], d);
    acc[0] = fmaf(sc, d, acc[0]);
  } else {
    float d[M_CAP];
#pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
      d[r] = 0.0f;
    }
    const unsigned int words[4] = {wq.x, wq.y, wq.z, wq.w};
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
      float2 wf[4];
      nc_mxfp4_unpack8_f2(words[wi], wf);
#pragma unroll
      for (int r = 0; r < M_CAP; ++r) {
        if (r < nr) {
          nc_dot8_f2_bf16u4(wf, x_col[static_cast<size_t>(r) * x_stride_u4 + wi], d[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < M_CAP; ++r) {
      if (r < nr) {
        acc[r] = fmaf(sc, d[r], acc[r]);
      }
    }
  }
}

__device__ __forceinline__ float nc_mxfp4_dot_u32_f2x4(
    unsigned int word, float2 x0, float2 x1, float2 x2, float2 x3) {
  const float2 w0 = nc_e2m1x2_to_f2(word & 0xFFu);
  const float2 w1 = nc_e2m1x2_to_f2((word >> 8u) & 0xFFu);
  const float2 w2 = nc_e2m1x2_to_f2((word >> 16u) & 0xFFu);
  const float2 w3 = nc_e2m1x2_to_f2(word >> 24u);
  float d = fmaf(w0.x, x0.x, w0.y * x0.y);
  d = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, d));
  d = fmaf(w2.x, x2.x, fmaf(w2.y, x2.y, d));
  d = fmaf(w3.x, x3.x, fmaf(w3.y, x3.y, d));
  return d;
}

template <int M_CAP>
__device__ __forceinline__ void nc_mxfp4_dot32_4row_step(
    const uint4& wq0, const uint4& wq1, const uint4& wq2, const uint4& wq3,
    float sc0, float sc1, float sc2, float sc3,
    const uint4* __restrict__ x_u4,
    size_t x_stride_u4,
    size_t g4,
    int m0,
    int nr,
    float acc[4][M_CAP]) {
  const uint4* x_base = x_u4 + static_cast<size_t>(m0) * x_stride_u4 + g4;
  const unsigned int w0[4] = {wq0.x, wq0.y, wq0.z, wq0.w};
  const unsigned int w1[4] = {wq1.x, wq1.y, wq1.z, wq1.w};
  const unsigned int w2[4] = {wq2.x, wq2.y, wq2.z, wq2.w};
  const unsigned int w3[4] = {wq3.x, wq3.y, wq3.z, wq3.w};
#pragma unroll
  for (int r = 0; r < M_CAP; ++r) {
    if (r < nr) {
      const uint4* xr = x_base + static_cast<size_t>(r) * x_stride_u4;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const uint4 xv = __ldg(xr + wi);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        d0 += nc_mxfp4_dot_u32_f2x4(w0[wi], f0, f1, f2, f3);
        d1 += nc_mxfp4_dot_u32_f2x4(w1[wi], f0, f1, f2, f3);
        d2 += nc_mxfp4_dot_u32_f2x4(w2[wi], f0, f1, f2, f3);
        d3 += nc_mxfp4_dot_u32_f2x4(w3[wi], f0, f1, f2, f3);
      }
      acc[0][r] = fmaf(sc0, d0, acc[0][r]);
      acc[1][r] = fmaf(sc1, d1, acc[1][r]);
      acc[2][r] = fmaf(sc2, d2, acc[2][r]);
      acc[3][r] = fmaf(sc3, d3, acc[3][r]);
    }
  }
}

__device__ __forceinline__ void nc_mxfp4_unpack_w_g32(
    unsigned int r0_u, unsigned int r1_u,
    unsigned int a_lo[4], unsigned int a_hi[4]) {
  a_lo[0] = nc_e2m1x2_to_bf16x2(r0_u & 0xFFu);
  a_lo[1] = nc_e2m1x2_to_bf16x2(r1_u & 0xFFu);
  a_lo[2] = nc_e2m1x2_to_bf16x2((r0_u >> 8u) & 0xFFu);
  a_lo[3] = nc_e2m1x2_to_bf16x2((r1_u >> 8u) & 0xFFu);

  a_hi[0] = nc_e2m1x2_to_bf16x2((r0_u >> 16u) & 0xFFu);
  a_hi[1] = nc_e2m1x2_to_bf16x2((r1_u >> 16u) & 0xFFu);
  a_hi[2] = nc_e2m1x2_to_bf16x2(r0_u >> 24u);
  a_hi[3] = nc_e2m1x2_to_bf16x2(r1_u >> 24u);
}

template <int M_CAP>
__global__ __launch_bounds__(128, 8) void nc_mxfp4_lm_head_argmax_s1_u4(
    const nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  if (split >= num_splits) {
    return;
  }
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int start = split * 64;
  const int end = min(start + 64, V);
  const int n_groups = K >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  const float neg_inf = -__int_as_float(0x7f800000);
  float best_v[M_CAP];
  int best_i[M_CAP];
#pragma unroll
  for (int m = 0; m < M_CAP; ++m) {
    best_v[m] = neg_inf;
    best_i[m] = -1;
  }

  for (int v_base = start; v_base < end; v_base += 16) {
    const int v0 = v_base + warp * 4;
    if (v0 < end) {
      const int last_v = end - 1;
      const int v1 = min(v0 + 1, last_v);
      const int v2 = min(v0 + 2, last_v);
      const int v3 = min(v0 + 3, last_v);
      const size_t b0 = static_cast<size_t>(v0) * n_groups;
      const size_t b1 = static_cast<size_t>(v1) * n_groups;
      const size_t b2 = static_cast<size_t>(v2) * n_groups;
      const size_t b3 = static_cast<size_t>(v3) * n_groups;

      float acc[4][M_CAP];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
          acc[q][m] = 0.0f;
        }
      }
      for (int g = lane; g < n_groups; g += 32) {
        const uint4 wq0 = ptx_ld_cs_u4(w_u4 + b0 + g);
        const uint4 wq1 = ptx_ld_cs_u4(w_u4 + b1 + g);
        const uint4 wq2 = ptx_ld_cs_u4(w_u4 + b2 + g);
        const uint4 wq3 = ptx_ld_cs_u4(w_u4 + b3 + g);
        const float sc0 = nc_decode_ue8m0(__ldg(w_s + b0 + g));
        const float sc1 = nc_decode_ue8m0(__ldg(w_s + b1 + g));
        const float sc2 = nc_decode_ue8m0(__ldg(w_s + b2 + g));
        const float sc3 = nc_decode_ue8m0(__ldg(w_s + b3 + g));
        nc_mxfp4_dot32_4row_step<M_CAP>(
            wq0, wq1, wq2, wq3, sc0, sc1, sc2, sc3,
            x_u4, x_stride_u4, static_cast<size_t>(g) * 4, 0, M, acc);
      }
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int vq = v0 + q;
        if (vq < end) {
#pragma unroll
          for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
              const float val = hy4_warp_sum(acc[q][m]);
              if (lane == 0 && nc_argmax_better(val, vq, best_v[m], best_i[m])) {
                best_v[m] = val;
                best_i[m] = vq;
              }
            }
          }
        }
      }
    }
  }

  __shared__ float tg_v[M_CAP][4];
  __shared__ int tg_i[M_CAP][4];
  if (lane == 0) {
#pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
      tg_v[m][warp] = best_v[m];
      tg_i[m][warp] = best_i[m];
    }
  }
  __syncthreads();

  if (warp == 0 && lane < M) {
    float bv = tg_v[lane][0];
    int bi = tg_i[lane][0];
#pragma unroll
    for (int s = 1; s < 4; ++s) {
      if (nc_argmax_better(tg_v[lane][s], tg_i[lane][s], bv, bi)) {
        bv = tg_v[lane][s];
        bi = tg_i[lane][s];
      }
    }
    const size_t slot = static_cast<size_t>(lane) * num_splits + split;
    partial_vals[slot] = bv;
    partial_idxs[slot] = bi;
  }
}

)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 4) void nc_mxfp4_lm_head_argmax_s1_mma(
    const nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_idxs,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (split >= num_splits || m0 >= M) {
    return;
  }
  const int n0 = split * 64;
  const int cnt = min(32, M - m0);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][64][3];   // stride 3 uint4 = 48 B -> 0 bank conflicts
      alignas(16) uint4 x[2][32][8];
      alignas(16) unsigned char sc[2][64][2];
    } pipe;
    struct {
      float v[32][4];
      int i[32][4];
    } red;
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;
  const bool has_tail32 = ((K & 63) != 0);
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 5;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
    {
      const int r = tid >> 1;
      const int c = tid & 1;
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c];
      if (gn < V) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 2 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
      sh.pipe.sc[st][r][c] = (gn < V)
          ? w_s[static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 2 + c]
          : 127u;
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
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
  };

  float tot[4][4];
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }
  if (k_steps > 0) {
    load_stage(0, 0);
  }
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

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
      const unsigned int w0 =
          reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][grp])[t];
      const unsigned int w1 =
          reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][grp])[t];
      unsigned int a_lo[4], a_hi[4];
      nc_mxfp4_unpack_w_g32(w0, w1, a_lo, a_hi);
      const unsigned int sb0 = sh.pipe.sc[cur][r0][grp];
      const unsigned int sb1 = sh.pipe.sc[cur][r1][grp];
      const bool in_range = (sb0 >= 2u && sb0 <= 252u && sb1 >= 2u && sb1 <= 252u);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
      if (__all_sync(0xFFFFFFFFu, in_range)) {
        // 0-ULP exact lossless BF16 pre-scaling (E2M1 exp in [-1, 2] -> normal BF16 for sb in [2, 252]).
        nc_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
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
        const float sc0 = nc_decode_ue8m0(sb0);
        const float sc1 = nc_decode_ue8m0(sb1);
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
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

  if (has_tail32) {
    const int grp_global = k_steps * 2;
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const size_t w_stride_u32 = static_cast<size_t>(K) >> 3;
    const unsigned int* w_u32 = reinterpret_cast<const unsigned int*>(w_q);
    const unsigned int w0 = (gn0 < V)
        ? w_u32[static_cast<size_t>(gn0) * w_stride_u32 + static_cast<size_t>(grp_global) * 4 + t]
        : 0u;
    const unsigned int w1 = (gn1 < V)
        ? w_u32[static_cast<size_t>(gn1) * w_stride_u32 + static_cast<size_t>(grp_global) * 4 + t]
        : 0u;
    unsigned int a_lo[4], a_hi[4];
    nc_mxfp4_unpack_w_g32(w0, w1, a_lo, a_hi);
    const unsigned int sb0 = (gn0 < V)
        ? w_s[static_cast<size_t>(gn0) * w_stride_u4 + grp_global]
        : 127u;
    const unsigned int sb1 = (gn1 < V)
        ? w_s[static_cast<size_t>(gn1) * w_stride_u4 + grp_global]
        : 127u;
    const bool in_range = (sb0 >= 2u && sb0 <= 252u && sb1 >= 2u && sb1 <= 252u);
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;
    if (__all_sync(0xFFFFFFFFu, in_range)) {
      nc_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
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
      const float sc0 = (gn0 < V) ? nc_decode_ue8m0(sb0) : 0.0f;
      const float sc1 = (gn1 < V) ? nc_decode_ue8m0(sb1) : 0.0f;
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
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

  nc_warp_argmax_mma_tile(
      tot, n_slices, m0, cnt, n0 + warp * 16, V, split, num_splits,
      warp, g, t, lane, sh.red.v, sh.red.i, partial_vals, partial_idxs);
}

// Shared Stage 2 Argmax Reduction: [M, num_splits] -> [M] Int32
extern "C" __global__ __launch_bounds__(256, 4) void nc_lm_head_argmax_s2(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_idxs,
    int* __restrict__ out_ids,
    int M,
    int num_splits) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const size_t base = static_cast<size_t>(row) * num_splits;

  const float neg_inf = -__int_as_float(0x7f800000);
  float bv = neg_inf;
  int bi = -1;
  for (int s = tid; s < num_splits; s += 256) {
    const float v = partial_vals[base + s];
    const int i = partial_idxs[base + s];
    if (nc_argmax_better(v, i, bv, bi)) {
      bv = v;
      bi = i;
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
    const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
    if (nc_argmax_better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }

  __shared__ float tg_v[8];
  __shared__ int tg_i[8];
  if (lane == 0) {
    tg_v[warp] = bv;
    tg_i[warp] = bi;
  }
  __syncthreads();

  if (warp == 0) {
    float v = (lane < 8) ? tg_v[lane] : neg_inf;
    int i = (lane < 8) ? tg_i[lane] : -1;
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
      if (nc_argmax_better(ov, oi, v, i)) {
        v = ov;
        i = oi;
      }
    }
    if (lane == 0) {
      out_ids[row] = i;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5a. MXFP4 LM Head TopK16 Stage 1 (U4 Decode & Arbitrary V + MMA Prefill)
//     Zero [M, V] logits DRAM write! Outputs descending top-16 per split + has_nan.
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(128, 8) void nc_mxfp4_lm_head_topk16_s1_u4(
    const nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    unsigned int* __restrict__ partial_has_nan,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * M_CAP;
  if (split >= num_splits || m0 >= M) {
    return;
  }
  const int nr = min(M_CAP, M - m0);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int n_groups = K >> 5;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;

  const int chunk = (V + num_splits - 1) / num_splits;
  const int v_start = min(split * chunk, V);
  const int v_end = min(v_start + chunk, V);

  __shared__ float tg_v[M_CAP][64];
  const float neg_inf = -__int_as_float(0x7f800000);

  float run_v = neg_inf;
  int run_i = -1;
  unsigned int run_nan = 0u;

  for (int blk = v_start; blk < v_end; blk += 64) {
    const int blk_end = min(blk + 64, v_end);
    for (int v_off = 0; v_off < 64; v_off += 16) {
      const int local_idx0 = v_off + warp * 4;
      const int v0 = blk + local_idx0;
      if (v0 < blk_end) {
        const int last_v = blk_end - 1;
        const int v1 = min(v0 + 1, last_v);
        const int v2 = min(v0 + 2, last_v);
        const int v3 = min(v0 + 3, last_v);
        const size_t b0 = static_cast<size_t>(v0) * n_groups;
        const size_t b1 = static_cast<size_t>(v1) * n_groups;
        const size_t b2 = static_cast<size_t>(v2) * n_groups;
        const size_t b3 = static_cast<size_t>(v3) * n_groups;

        float acc[4][M_CAP];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int r = 0; r < M_CAP; ++r) {
            acc[q][r] = 0.0f;
          }
        }
        for (int g = lane; g < n_groups; g += 32) {
          const uint4 wq0 = ptx_ld_cs_u4(w_u4 + b0 + g);
          const uint4 wq1 = ptx_ld_cs_u4(w_u4 + b1 + g);
          const uint4 wq2 = ptx_ld_cs_u4(w_u4 + b2 + g);
          const uint4 wq3 = ptx_ld_cs_u4(w_u4 + b3 + g);
          const float sc0 = nc_decode_ue8m0(__ldg(w_s + b0 + g));
          const float sc1 = nc_decode_ue8m0(__ldg(w_s + b1 + g));
          const float sc2 = nc_decode_ue8m0(__ldg(w_s + b2 + g));
          const float sc3 = nc_decode_ue8m0(__ldg(w_s + b3 + g));
          nc_mxfp4_dot32_4row_step<M_CAP>(
              wq0, wq1, wq2, wq3, sc0, sc1, sc2, sc3,
              x_u4, x_stride_u4, static_cast<size_t>(g) * 4, m0, nr, acc);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const bool q_valid = (v0 + q < blk_end);
#pragma unroll
          for (int r = 0; r < M_CAP; ++r) {
            if (r < nr) {
              const float val = hy4_warp_sum(acc[q][r]);
              if (lane == 0) {
                tg_v[r][local_idx0 + q] = q_valid ? val : neg_inf;
              }
            }
          }
        }
      } else if (lane == 0) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
          for (int r = 0; r < M_CAP; ++r) {
            if (r < nr) {
              tg_v[r][local_idx0 + q] = neg_inf;
            }
          }
        }
      }
    }
    __syncthreads();

    if (warp < nr) {
      const int r = warp;
      const int j0 = lane;
      const int j1 = lane + 32;
      const bool ok0 = (blk + j0 < blk_end);
      const bool ok1 = (blk + j1 < blk_end);
      float v0 = ok0 ? tg_v[r][j0] : neg_inf;
      int i0 = ok0 ? (blk + j0) : -1;
      float v1 = ok1 ? tg_v[r][j1] : neg_inf;
      int i1 = ok1 ? (blk + j1) : -1;
      if (__any_sync(0xFFFFFFFFu, (ok0 && isnan(v0)) || (ok1 && isnan(v1)))) {
        run_nan = 1u;
      }
      if (isnan(v0)) {
        v0 = neg_inf;
        i0 = -1;
      }
      if (isnan(v1)) {
        v1 = neg_inf;
        i1 = -1;
      }

      float next_v = neg_inf;
      int next_i = -1;
      for (int k = 0; k < 16; ++k) {
        float cv = v0;
        int ci = i0;
        if (nc_topk_better(v1, i1, cv, ci)) {
          cv = v1;
          ci = i1;
        }
        if (nc_topk_better(run_v, run_i, cv, ci)) {
          cv = run_v;
          ci = run_i;
        }
        float bv = cv;
        int bi = ci;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
          const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
          const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
          if (nc_topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
          }
        }
        if (lane == k) {
          next_v = bv;
          next_i = bi;
        }
        if (bi >= 0) {
          if (i0 == bi) {
            v0 = neg_inf;
            i0 = -1;
          } else if (i1 == bi) {
            v1 = neg_inf;
            i1 = -1;
          } else if (run_i == bi) {
            run_v = neg_inf;
            run_i = -1;
          }
        }
      }
      run_v = next_v;
      run_i = next_i;
    }
    if (blk + 64 < v_end) {
      __syncthreads();
    }
  }

  if (warp < nr) {
    const size_t split_idx = static_cast<size_t>(m0 + warp) * num_splits + split;
    const size_t out_base = split_idx * 16;
    if (lane < 16) {
      partial_vals[out_base + lane] = run_v;
      partial_ids[out_base + lane] = run_i;
    }
    if (lane == 0) {
      partial_has_nan[split_idx] = run_nan;
    }
  }
}

)cuda"
R"cuda(
// MMA Stage 1 TopK16 for M >= 4 && V <= 262144 (each split is exactly <= 64 vocab rows).
extern "C" __global__ __launch_bounds__(128, 4) void nc_mxfp4_lm_head_topk16_s1_mma(
    const nv_bfloat16* __restrict__ x,
    const unsigned char* __restrict__ w_q,
    const unsigned char* __restrict__ w_s,
    float* __restrict__ partial_vals,
    int* __restrict__ partial_ids,
    unsigned int* __restrict__ partial_has_nan,
    int M, int V, int K, int num_splits) {
  const int split = static_cast<int>(blockIdx.x);
  const int m0 = static_cast<int>(blockIdx.y) * 32;
  if (split >= num_splits || m0 >= M) {
    return;
  }
  const int n0 = split * 64;
  const int v_end = min(n0 + 64, V);
  const int cnt = min(32, M - m0);
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedBuf {
    struct {
      alignas(16) uint4 w[2][64][3];
      alignas(16) uint4 x[2][32][8];
      alignas(16) unsigned char sc[2][64][2];
    } pipe;
    alignas(16) float s_logits[32][64];
  };
  __shared__ SharedBuf sh;

  const int k_steps = K >> 6;
  const bool has_tail32 = ((K & 63) != 0);
  const size_t w_stride_u4 = static_cast<size_t>(K) >> 5;
  const size_t x_stride_u4 = static_cast<size_t>(K) >> 3;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w_q);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int st, int step) {
    {
      const int r = tid >> 1;
      const int c = tid & 1;
      const int gn = n0 + r;
      uint4* dst = &sh.pipe.w[st][r][c];
      if (gn < V) {
        ptx_cp_async16_cg(
            dst, w_u4 + static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 2 + c);
      } else {
        *dst = make_uint4(0u, 0u, 0u, 0u);
      }
      sh.pipe.sc[st][r][c] = (gn < V)
          ? w_s[static_cast<size_t>(gn) * w_stride_u4 + static_cast<size_t>(step) * 2 + c]
          : 127u;
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 128) {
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
  };

  float tot[4][4];
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }
  if (k_steps > 0) {
    load_stage(0, 0);
  }
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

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
      const unsigned int w0 =
          reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r0][grp])[t];
      const unsigned int w1 =
          reinterpret_cast<const unsigned int*>(&sh.pipe.w[cur][r1][grp])[t];
      unsigned int a_lo[4], a_hi[4];
      nc_mxfp4_unpack_w_g32(w0, w1, a_lo, a_hi);
      const unsigned int sb0 = sh.pipe.sc[cur][r0][grp];
      const unsigned int sb1 = sh.pipe.sc[cur][r1][grp];
      const bool in_range = (sb0 >= 2u && sb0 <= 252u && sb1 >= 2u && sb1 <= 252u);
      const int x_col = (grp * 4 + t) ^ ((g & 1) << 2);
      if (__all_sync(0xFFFFFFFFu, in_range)) {
        // 0-ULP exact lossless BF16 pre-scaling (E2M1 exp in [-1, 2] -> normal BF16 for sb in [2, 252]).
        nc_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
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
        const float sc0 = nc_decode_ue8m0(sb0);
        const float sc1 = nc_decode_ue8m0(sb1);
#pragma unroll
        for (int ms = 0; ms < 4; ++ms) {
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

  if (has_tail32) {
    const int grp_global = k_steps * 2;
    const int gn0 = n0 + r0;
    const int gn1 = n0 + r1;
    const size_t w_stride_u32 = static_cast<size_t>(K) >> 3;
    const unsigned int* w_u32 = reinterpret_cast<const unsigned int*>(w_q);
    const unsigned int w0 = (gn0 < V)
        ? w_u32[static_cast<size_t>(gn0) * w_stride_u32 + static_cast<size_t>(grp_global) * 4 + t]
        : 0u;
    const unsigned int w1 = (gn1 < V)
        ? w_u32[static_cast<size_t>(gn1) * w_stride_u32 + static_cast<size_t>(grp_global) * 4 + t]
        : 0u;
    unsigned int a_lo[4], a_hi[4];
    nc_mxfp4_unpack_w_g32(w0, w1, a_lo, a_hi);
    const unsigned int sb0 = (gn0 < V)
        ? w_s[static_cast<size_t>(gn0) * w_stride_u4 + grp_global]
        : 127u;
    const unsigned int sb1 = (gn1 < V)
        ? w_s[static_cast<size_t>(gn1) * w_stride_u4 + grp_global]
        : 127u;
    const bool in_range = (sb0 >= 2u && sb0 <= 252u && sb1 >= 2u && sb1 <= 252u);
    const size_t x_off = static_cast<size_t>(grp_global) * 4 + t;
    if (__all_sync(0xFFFFFFFFu, in_range)) {
      nc_prescale_w_bf16(a_lo, a_hi, sb0, sb1);
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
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
      const float sc0 = (gn0 < V) ? nc_decode_ue8m0(sb0) : 0.0f;
      const float sc1 = (gn1 < V) ? nc_decode_ue8m0(sb1) : 0.0f;
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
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

  const int c0 = warp * 16 + g;
  const int c1 = c0 + 8;
#pragma unroll
  for (int ms = 0; ms < 4; ++ms) {
    if (ms < n_slices) {
      sh.s_logits[ms * 8 + 2 * t][c0]     = tot[ms][0];
      sh.s_logits[ms * 8 + 2 * t + 1][c0] = tot[ms][1];
      sh.s_logits[ms * 8 + 2 * t][c1]     = tot[ms][2];
      sh.s_logits[ms * 8 + 2 * t + 1][c1] = tot[ms][3];
    }
  }
  __syncthreads();

  const float neg_inf = -__int_as_float(0x7f800000);
  const bool ok0 = (n0 + lane < v_end);
  const bool ok1 = (n0 + lane + 32 < v_end);
  for (int r = warp; r < cnt; r += 4) {
    float v0 = ok0 ? sh.s_logits[r][lane] : neg_inf;
    int i0 = ok0 ? (n0 + lane) : -1;
    float v1 = ok1 ? sh.s_logits[r][lane + 32] : neg_inf;
    int i1 = ok1 ? (n0 + lane + 32) : -1;
    const unsigned int has_nan =
        __any_sync(0xFFFFFFFFu, (ok0 && isnan(v0)) || (ok1 && isnan(v1))) ? 1u : 0u;
    if (isnan(v0)) {
      v0 = neg_inf;
      i0 = -1;
    }
    if (isnan(v1)) {
      v1 = neg_inf;
      i1 = -1;
    }
    float out_v = neg_inf;
    int out_i = -1;
    for (int k = 0; k < 16; ++k) {
      float cv = v0;
      int ci = i0;
      if (nc_topk_better(v1, i1, cv, ci)) {
        cv = v1;
        ci = i1;
      }
      float bv = cv;
      int bi = ci;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
        if (nc_topk_better(ov, oi, bv, bi)) {
          bv = ov;
          bi = oi;
        }
      }
      if (lane == k) {
        out_v = bv;
        out_i = bi;
      }
      if (bi >= 0) {
        if (i0 == bi) {
          v0 = neg_inf;
          i0 = -1;
        } else if (i1 == bi) {
          v1 = neg_inf;
          i1 = -1;
        }
      }
    }
    const size_t split_idx = static_cast<size_t>(m0 + r) * num_splits + split;
    const size_t out_base = split_idx * 16;
    if (lane < 16) {
      partial_vals[out_base + lane] = out_v;
      partial_ids[out_base + lane] = out_i;
    }
    if (lane == 0) {
      partial_has_nan[split_idx] = has_nan;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5b. MXFP4 LM Head TopK16 Stage 2 Merge + no_nan (Ascending Output)
//     Grid: (M, 1, 1), Block: (stage2_threads, 1, 1) (power of 2 in [32, 1024])
// ============================================================================
extern "C" __global__ void nc_mxfp4_lm_head_topk16_s2(
    const float* __restrict__ partial_vals,
    const int* __restrict__ partial_ids,
    const unsigned int* __restrict__ partial_has_nan,
    int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    unsigned char* __restrict__ out_no_nan,
    int M,
    int num_splits,
    int stage2_threads) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) {
    return;
  }
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int num_warps = stage2_threads >> 5;
  const size_t row_split_base = static_cast<size_t>(row) * num_splits;
  const float neg_inf = -__int_as_float(0x7f800000);

  __shared__ float tg_v[32];
  __shared__ int tg_i[32];
  __shared__ unsigned int tg_tid[32];
  __shared__ unsigned int tg_nan[32];
  __shared__ unsigned int tg_win[1];

  float lv[4] = {neg_inf, neg_inf, neg_inf, neg_inf};
  int li[4] = {-1, -1, -1, -1};
  unsigned char lp[4] = {0u, 0u, 0u, 0u};
  unsigned int local_nan = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int s = tid + j * stage2_threads;
    if (s < num_splits) {
      if (partial_has_nan[row_split_base + s] != 0u) {
        local_nan = 1u;
      }
      const size_t sb = (row_split_base + s) * 16;
      lv[j] = partial_vals[sb];
      li[j] = partial_ids[sb];
    }
  }

  const unsigned int warp_any_nan = __any_sync(0xFFFFFFFFu, local_nan != 0u) ? 1u : 0u;
  if (lane == 0) {
    tg_nan[warp] = warp_any_nan;
  }
  __syncthreads();
  if (warp == 0 && lane == 0) {
    unsigned int any_n = 0u;
    for (int s = 0; s < num_warps; ++s) {
      any_n |= tg_nan[s];
    }
    out_no_nan[row] = (any_n == 0u) ? 1u : 0u;
  }

  const size_t out_base = static_cast<size_t>(row) * 16;
  for (int rank = 0; rank < 16; ++rank) {
    float bv = lv[0];
    int bi = li[0];
    int b_j = 0;
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      if (nc_topk_better(lv[j], li[j], bv, bi)) {
        bv = lv[j];
        bi = li[j];
        b_j = j;
      }
    }
    unsigned int bt = static_cast<unsigned int>(tid);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, mask);
      const int oi = __shfl_xor_sync(0xFFFFFFFFu, bi, mask);
      const unsigned int ot = __shfl_xor_sync(0xFFFFFFFFu, bt, mask);
      if (nc_topk_better(ov, oi, bv, bi)) {
        bv = ov;
        bi = oi;
        bt = ot;
      }
    }
    if (lane == 0) {
      tg_v[warp] = bv;
      tg_i[warp] = bi;
      tg_tid[warp] = bt;
    }
    __syncthreads();

    if (warp == 0) {
      float sv = (lane < num_warps) ? tg_v[lane] : neg_inf;
      int si = (lane < num_warps) ? tg_i[lane] : -1;
      unsigned int st = (lane < num_warps) ? tg_tid[lane] : 0u;
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, sv, mask);
        const int oi = __shfl_xor_sync(0xFFFFFFFFu, si, mask);
        const unsigned int ot = __shfl_xor_sync(0xFFFFFFFFu, st, mask);
        if (nc_topk_better(ov, oi, sv, si)) {
          sv = ov;
          si = oi;
          st = ot;
        }
      }
      if (lane == 0) {
        const size_t slot = out_base + static_cast<size_t>(15 - rank);
        out_ids[slot] = si;
        out_vals[slot] = sv;
        tg_win[0] = st;
      }
    }
    __syncthreads();

    if (static_cast<unsigned int>(tid) == tg_win[0] && li[b_j] >= 0) {
      const unsigned int next_p = static_cast<unsigned int>(lp[b_j]) + 1u;
      lp[b_j] = static_cast<unsigned char>(next_p);
      if (next_p < 16u) {
        const int s = tid + b_j * stage2_threads;
        const size_t sb = (row_split_base + s) * 16 + next_p;
        lv[b_j] = partial_vals[sb];
        li[b_j] = partial_ids[sb];
      } else {
        lv[b_j] = neg_inf;
        li[b_j] = -1;
      }
    }
  }
}

// ============================================================================
// 6. nc_sparse_topk16_sample (1 warp per row M, exact parity with Metal)
//    Grid: (M, 1, 1), Block: (32, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(32) void nc_sparse_topk16_sample(
    const int* __restrict__ top16_ids,
    const float* __restrict__ top16_vals,
    const unsigned char* __restrict__ no_nan,
    const float* __restrict__ uniforms,
    int* __restrict__ out_sampled,
    int* __restrict__ out_sparse_ids,
    float* __restrict__ out_sparse_probs,
    int M,
    int eff_k,
    int vocab_size,
    float temperature,
    float top_p,
    float min_p,
    unsigned int flags) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M || threadIdx.x != 0u) {
    return;
  }
  const float neg_inf = -__int_as_float(0x7f800000);
  const bool is_greedy = (flags & 1u) != 0u;
  const bool temp_first = ((flags >> 1u) & 1u) != 0u;
  const bool row_no_nan = (no_nan[row] != 0u);
  const size_t in_base = static_cast<size_t>(row) * 16;
  const size_t out_base = static_cast<size_t>(row) * static_cast<size_t>(eff_k);

  if (is_greedy) {
    const int raw_id = top16_ids[in_base + 15];
    const float raw_val = top16_vals[in_base + 15];
    const bool valid =
        row_no_nan && isfinite(raw_val) && raw_id >= 0 && raw_id < vocab_size;
    out_sampled[row] = valid ? raw_id : -1;
    out_sparse_ids[out_base] = valid ? raw_id : 0;
    out_sparse_probs[out_base] = 1.0f;
    return;
  }

  const int start = 16 - eff_k;
  int ids[16];
  float vals[16];
  bool valid_row = row_no_nan;
  for (int i = 0; i < eff_k; ++i) {
    ids[i] = top16_ids[in_base + static_cast<size_t>(start + i)];
    vals[i] = top16_vals[in_base + static_cast<size_t>(start + i)];
    if (ids[i] < 0 || ids[i] >= vocab_size || isnan(vals[i])) {
      valid_row = false;
    }
  }

  const bool use_top_p = (top_p > 0.0f && top_p < 1.0f);
  const bool use_min_p = (min_p > 0.0f);
  const bool needs_filters = use_top_p || use_min_p;
  const float inv_temp = 1.0f / temperature;

  float probs[16];
  if (!needs_filters) {
    float max_s = neg_inf;
    float scaled[16];
    for (int i = 0; i < eff_k; ++i) {
      scaled[i] = vals[i] * inv_temp;
      if (scaled[i] > max_s) {
        max_s = scaled[i];
      }
    }
    if (!isfinite(max_s)) {
      valid_row = false;
    }
    float esum = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
      const float e = (scaled[i] == neg_inf) ? 0.0f : expf(scaled[i] - max_s);
      probs[i] = e;
      esum += e;
    }
    for (int i = 0; i < eff_k; ++i) {
      probs[i] = (esum > 0.0f && isfinite(esum)) ? (probs[i] / esum) : 0.0f;
    }
  } else {
    float lp[16];
    float max_l = neg_inf;
    for (int i = 0; i < eff_k; ++i) {
      lp[i] = temp_first ? (vals[i] * inv_temp) : vals[i];
      if (lp[i] > max_l) {
        max_l = lp[i];
      }
    }
    if (!isfinite(max_l)) {
      valid_row = false;
    }
    float sum_e = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
      sum_e += (lp[i] == neg_inf) ? 0.0f : expf(lp[i] - max_l);
    }
    const float lse = max_l + logf(sum_e);
    for (int i = 0; i < eff_k; ++i) {
      lp[i] = (lp[i] == neg_inf) ? neg_inf : (lp[i] - lse);
    }

    if (use_top_p) {
      int ord[16];
      for (int i = 0; i < eff_k; ++i) {
        ord[i] = i;
      }
      if (!temp_first) {
        // Stable ascending insertion sort on lp (matches MLX `argsort(logprobs)`).
        for (int i = 1; i < eff_k; ++i) {
          const int key_i = ord[i];
          const float key_v = lp[key_i];
          int j = i;
          while (j > 0 && lp[ord[j - 1]] > key_v) {
            ord[j] = ord[j - 1];
            --j;
          }
          ord[j] = key_i;
        }
        const float threshold = 1.0f - (top_p - 1e-7f);
        float cum = 0.0f;
        for (int j = 0; j < eff_k; ++j) {
          const int idx = ord[j];
          cum += (lp[idx] == neg_inf) ? 0.0f : expf(lp[idx]);
          if (!(cum > threshold)) {
            lp[idx] = neg_inf;
          }
        }
      } else {
        // Stable descending insertion sort on lp (matches MLX `argsort(-logprobs)`).
        for (int i = 1; i < eff_k; ++i) {
          const int key_i = ord[i];
          const float key_v = lp[key_i];
          int j = i;
          while (j > 0 && lp[ord[j - 1]] < key_v) {
            ord[j] = ord[j - 1];
            --j;
          }
          ord[j] = key_i;
        }
        float cum = 0.0f;
        for (int j = 0; j < eff_k; ++j) {
          const int idx = ord[j];
          const float p_cur = (lp[idx] == neg_inf) ? 0.0f : expf(lp[idx]);
          const float cum_before = cum;
          cum += p_cur;
          if (!(cum_before < top_p)) {
            lp[idx] = neg_inf;
          }
        }
      }
    }

    if (use_min_p) {
      int ord[16];
      for (int i = 0; i < eff_k; ++i) {
        ord[i] = i;
      }
      for (int i = 1; i < eff_k; ++i) {
        const int key_i = ord[i];
        const float key_v = lp[key_i];
        int j = i;
        while (j > 0 && lp[ord[j - 1]] < key_v) {
          ord[j] = ord[j - 1];
          --j;
        }
        ord[j] = key_i;
      }
      const float top_lp = lp[ord[0]];
      const float scaled_min_p = top_lp + logf(min_p);
      for (int j = 1; j < eff_k; ++j) {
        const int idx = ord[j];
        if (lp[idx] < scaled_min_p) {
          lp[idx] = neg_inf;
        }
      }
    }

    const float final_inv_t = temp_first ? 1.0f : inv_temp;
    float scaled[16];
    float max_s = neg_inf;
    for (int i = 0; i < eff_k; ++i) {
      scaled[i] = (lp[i] == neg_inf) ? neg_inf : (lp[i] * final_inv_t);
      if (scaled[i] > max_s) {
        max_s = scaled[i];
      }
    }
    if (!isfinite(max_s)) {
      valid_row = false;
    }
    float esum = 0.0f;
    for (int i = 0; i < eff_k; ++i) {
      const float e = (scaled[i] == neg_inf) ? 0.0f : expf(scaled[i] - max_s);
      probs[i] = e;
      esum += e;
    }
    for (int i = 0; i < eff_k; ++i) {
      probs[i] = (esum > 0.0f && isfinite(esum)) ? (probs[i] / esum) : 0.0f;
    }
  }

  float raw_sum = 0.0f;
  for (int i = 0; i < eff_k; ++i) {
    if (!(probs[i] >= 0.0f) || !isfinite(probs[i])) {
      valid_row = false;
    }
    raw_sum += probs[i];
  }
  if (!(raw_sum > 0.0f) || !isfinite(raw_sum)) {
    valid_row = false;
  }

  const float safe_sum = valid_row ? raw_sum : 1.0f;
  float norm_p[16];
  float norm_sum = 0.0f;
  for (int i = 0; i < eff_k; ++i) {
    norm_p[i] = probs[i] / safe_sum;
    norm_sum += norm_p[i];
  }
  if (!(norm_sum > 0.0f) || !isfinite(norm_sum)) {
    valid_row = false;
  }

  const float u = uniforms[row];
  float cdf = 0.0f;
  int chosen_slot = -1;
  int fb_slot = 0;
  float fb_max = norm_p[0];
  for (int i = 0; i < eff_k; ++i) {
    cdf += norm_p[i];
    if (chosen_slot < 0 && cdf > u) {
      chosen_slot = i;
    }
    if (norm_p[i] > fb_max) {
      fb_max = norm_p[i];
      fb_slot = i;
    }
  }
  const int slot = (chosen_slot >= 0) ? chosen_slot : fb_slot;
  out_sampled[row] = valid_row ? ids[slot] : -1;
  for (int i = 0; i < eff_k; ++i) {
    out_sparse_ids[out_base + static_cast<size_t>(i)] = valid_row ? ids[i] : i;
    out_sparse_probs[out_base + static_cast<size_t>(i)] =
        valid_row ? norm_p[i] : ((i == 0) ? 1.0f : 0.0f);
  }
}
)cuda"
