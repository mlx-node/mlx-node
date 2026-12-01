R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// ============================================================================
// Inkling-2-Mini Grouped MoE Prefill CUDA Kernels (M >= 17)
//   E = 128, top_k = 8, H = 2304, I = 1152, route_scale = 8.0, no shared expert
//   Self-contained NVRTC CUDA (zero CuTe headers; safe on Windows CUDA!)
//   Modes: 0=NVFP4, 1=SymQ8, 2=AffineQ8, 3=Q5_K (gate_up only), 4=MXFP8
//   Native turbo: persistent N-block-major BM=128 (hot) / BM=32 (cold) gate_up
//   + 2D grid (18 x tiles) BM=128/BM=32 down with 4-stage 1-barrier cp.async
//   (NVFP4) / 2-stage cp.async (INT8/FP8), coalesced SMEM-staged st.cs.v4 BF16
//   down_out + fused combine_sconv_res (0 B spills)
//   Exact fallback: BM=64 (Q5_K uses BM=32/BN=64) -> down_out + combine
// ============================================================================

__device__ __forceinline__ unsigned int i2p_pack_bf16x2(float f0, float f1) {
  __nv_bfloat162 v = __floats2bfloat162_rn(f0, f1);
  return *reinterpret_cast<const unsigned int*>(&v);
}

__device__ __forceinline__ float i2p_sum_bf16x8(const uint4& v) {
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&v);
  const float2 f0 = __bfloat1622float2(p[0]);
  const float2 f1 = __bfloat1622float2(p[1]);
  const float2 f2 = __bfloat1622float2(p[2]);
  const float2 f3 = __bfloat1622float2(p[3]);
  return ((f0.x + f0.y) + (f1.x + f1.y)) + ((f2.x + f2.y) + (f3.x + f3.y));
}

// PTX ISA 9.2 (CUDA 13.2+) Blackwell arch-specific direct FP4/FP8 -> bf16x2 conversions.
// Earlier toolchains (e.g. CUDA 13.0 on Blackwell) fall back to PTX 8.1 cvt.rn.f16x2.e4m3x2
// for FP8 and the SMEM E2M1 LUT for NVFP4 so NVRTC never emits unsupported PTX 9.2 ops.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 13) || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2))
#define I2P_HAS_HW_FP4_CVT 1
#else
#define I2P_HAS_HW_FP4_CVT 0
#endif

// PTX ISA 8.1 (CUDA 12.1+) Ada/Hopper/Blackwell FP8 E4M3FN -> f16x2 conversion.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define I2P_HAS_HW_FP8_F16_CVT 1
#else
#define I2P_HAS_HW_FP8_F16_CVT 0
#endif

// PTX ISA 8.7+ (CUDA 12.8+) Blackwell arch-specific E2M1x2 hardware encoder.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)) && \
    defined(__CUDACC_VER_MAJOR__) && defined(__CUDACC_VER_MINOR__) && \
    ((__CUDACC_VER_MAJOR__ > 12) || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 8))
#define I2P_HAS_HW_FP4_ENCODE 1
#else
#define I2P_HAS_HW_FP4_ENCODE 0
#endif

// Blackwell sm_120a/sm_121a native block-scaled FP4xFP4 m16n8k64 Tensor Core MMA.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && \
    (defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__) || \
     defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define I2P_HAS_SM120_FP4_MMA 1
#else
#define I2P_HAS_SM120_FP4_MMA 0
#endif

// Ada/Hopper/Blackwell native FP8 E4M3 m16n8k32 Tensor Core MMA.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define I2P_HAS_FP8_MMA 1
#else
#define I2P_HAS_FP8_MMA 0
#endif

__device__ __forceinline__ uint2 i2p_ld_cs_u2(const uint2* ptr) {
  uint2 v;
  asm("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
      : "=r"(v.x), "=r"(v.y)
      : "l"(ptr));
  return v;
}

__device__ __forceinline__ void i2p_cp_async16_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 16 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ void i2p_cp_async4_ca_zfill(
    void* smem_ptr, const void* glob_ptr, bool pred) {
  unsigned int addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
  int sz = pred ? 4 : 0;
  asm volatile(
      "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
      :: "r"(addr), "l"(glob_ptr), "r"(sz) : "memory");
}

__device__ __forceinline__ float2 i2p_decode_fp8_e4m3x2_unscaled(unsigned int pair16) {
  const unsigned int b0 = pair16 & 0xFFu;
  const unsigned int b1 = (pair16 >> 8) & 0xFFu;
  const unsigned int v0 = b0 & 127u;
  const unsigned int v1 = b1 & 127u;
  const unsigned int h0 = (v0 << 7) | (((v0 + 1u) >> 7) << 14) | ((b0 & 128u) << 8);
  const unsigned int h1 = (v1 << 7) | (((v1 + 1u) >> 7) << 14) | ((b1 & 128u) << 8);
  const unsigned int h2 = h0 | (h1 << 16);
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

// Exact 0-ULP 2x FP8 E4M3FN -> float2 (1-instr HW PTX on Ada/Hopper/Blackwell).
__device__ __forceinline__ float2 i2p_fast_e4m3x2_to_f2(unsigned short pair16) {
#if I2P_HAS_HW_FP4_CVT
  unsigned int bf2;
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(pair16));
  return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bf2));
#elif I2P_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(pair16));
  return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
  const float2 f = i2p_decode_fp8_e4m3x2_unscaled(pair16);
  return make_float2(f.x * 256.0f, f.y * 256.0f);
#endif
}

// Exact 0-ULP 2x FP8 E4M3FN -> bf16x2 (scale 1.0) for BF16 Tensor Cores.
__device__ __forceinline__ unsigned int i2p_decode_fp8_e4m3x2_bf16x2(unsigned int pair16) {
#if I2P_HAS_HW_FP4_CVT
  unsigned int bf2;
  const unsigned short p16 = static_cast<unsigned short>(pair16);
  asm("{ cvt.rn.bf16x2.e4m3x2 %0, %1; }" : "=r"(bf2) : "h"(p16));
  return bf2;
#elif I2P_HAS_HW_FP8_F16_CVT
  unsigned int h2;
  const unsigned short p16 = static_cast<unsigned short>(pair16);
  asm("{ cvt.rn.f16x2.e4m3x2 %0, %1; }" : "=r"(h2) : "h"(p16));
  const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&h2));
  return i2p_pack_bf16x2(f.x, f.y);
#else
  const float2 f = i2p_decode_fp8_e4m3x2_unscaled(pair16);
  return i2p_pack_bf16x2(f.x * 256.0f, f.y * 256.0f);
#endif
}

__device__ __forceinline__ float i2p_decode_ue8m0(unsigned int b) {
  return __uint_as_float((b == 0u) ? 0x00400000u : (b << 23));
}

__device__ __forceinline__ unsigned int i2p_e2m1_to_bf16(unsigned int nib) {
  const unsigned int m = nib & 7u;
  const unsigned int s = (nib & 8u) << 12;
  const unsigned int mag = (m >= 2u) ? (0x3F00u + (m << 6)) : (m ? 0x3F00u : 0u);
  return s | mag;
}

__device__ __forceinline__ unsigned int i2p_e2m1x2_to_bf16x2(unsigned int byte8) {
  return i2p_e2m1_to_bf16(byte8 & 0xFu) | (i2p_e2m1_to_bf16((byte8 >> 4) & 0xFu) << 16);
}

// Bit-exact 2x E2M1 -> bf16x2 (1-instr hardware PTX on Blackwell sm_100a/120a/121a).
__device__ __forceinline__ unsigned int i2p_fast_e2m1x2_to_bf16x2(unsigned int byte8) {
#if I2P_HAS_HW_FP4_CVT
  unsigned int out;
  const unsigned short tmp = static_cast<unsigned short>(byte8);
  asm("{ .reg .b8 b0, b1; mov.b16 {b0, b1}, %1; cvt.rn.bf16x2.e2m1x2 %0, b0; }"
      : "=r"(out) : "h"(tmp));
  return out;
#else
  return i2p_e2m1x2_to_bf16x2(byte8);
#endif
}

__device__ __forceinline__ float i2p_read_f16_or_bf16(unsigned short raw, int is_bf16) {
  return is_bf16 ? __bfloat162float(*reinterpret_cast<const nv_bfloat16*>(&raw))
                 : __half2float(__ushort_as_half(raw));
}

__device__ __forceinline__ unsigned int i2p_unpack4_q5k(unsigned int u) {
  return (u & 0x0000001fu) | ((u & 0x000003e0u) << 3) |
         ((u & 0x00007c00u) << 6) | ((u & 0x000f8000u) << 9);
}

__device__ __forceinline__ void i2p_load_pair_q5k(
    const unsigned int* seg, int t, unsigned int& out0, unsigned int& out1) {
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

  out0 = i2p_unpack4_q5k(u0);
  out1 = i2p_unpack4_q5k(u1);
}

__device__ __forceinline__ int i2p_min_dot8(const uint4& sc, const uint4& qsu4) {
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

)cuda"
R"cuda(
__device__ __forceinline__ float i2p_situ_f32(float g, float u) {
  const float g_sc = 4.0f * tanhf(fminf(fmaxf(g * 0.25f, -20.0f), 20.0f));
  const float u_sc = 25.0f * tanhf(fminf(fmaxf(u * 0.04f, -20.0f), 20.0f));
  const float g_sig = 1.0f / (1.0f + expf(-g));
  return g_sc * g_sig * u_sc;
}

__device__ __forceinline__ nv_bfloat16 i2p_situ_epilogue(
    float acc_g, float acc_u, float outer_scale) {
  const float g = __bfloat162float(__float2bfloat16_rn(acc_g)) * outer_scale;
  const float u = __bfloat162float(__float2bfloat16_rn(acc_u)) * outer_scale;
  return __float2bfloat16_rn(i2p_situ_f32(g, u));
}

// Non-negative FP32 -> unsigned FP8 E4M3FN byte (0x00..0x7E, satfinite, RN).
__device__ __forceinline__ unsigned int i2p_f32_to_ue4m3_rn(float x) {
  if (!(x > 0.0f)) return 0u;
  if (x >= 448.0f) return 0x7Eu;
#if I2P_HAS_HW_FP8_F16_CVT
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1; }" : "=h"(packed) : "f"(x));
  const unsigned int b = static_cast<unsigned int>(packed & 0x7Fu);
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

__device__ __forceinline__ float i2p_ue4m3_to_f32(unsigned int b) {
  return i2p_fast_e4m3x2_to_f2(static_cast<unsigned short>(b & 0x7Fu)).x;
}

__device__ __forceinline__ unsigned short i2p_pack_f32x2_to_e4m3x2(float v0, float v1) {
#if I2P_HAS_HW_FP8_F16_CVT
  unsigned short out;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(out) : "f"(v0), "f"(v1));
  return out;
#else
  const unsigned int s0 = (__float_as_uint(v0) >> 24) & 0x80u;
  const unsigned int s1 = (__float_as_uint(v1) >> 24) & 0x80u;
  const unsigned int b0 = s0 | i2p_f32_to_ue4m3_rn(fabsf(v0));
  const unsigned int b1 = s1 | i2p_f32_to_ue4m3_rn(fabsf(v1));
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

__device__ __forceinline__ unsigned int i2p_f32_to_e2m1_sw(float x) {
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

__device__ __forceinline__ unsigned short i2p_pack_f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3) {
#if I2P_HAS_HW_FP4_ENCODE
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
      i2p_f32_to_e2m1_sw(v0) | (i2p_f32_to_e2m1_sw(v1) << 4) |
      (i2p_f32_to_e2m1_sw(v2) << 8) | (i2p_f32_to_e2m1_sw(v3) << 12));
#endif
}

#if I2P_HAS_SM120_FP4_MMA
__device__ __forceinline__ void i2p_mma_fp4(
    float d[4], const unsigned int a[4], unsigned int b0, unsigned int b1,
    unsigned int sa, unsigned int sb) {
  const unsigned short z = 0;
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {%11, %12}, %13, {%14, %15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
}
#endif

#if I2P_HAS_FP8_MMA
__device__ __forceinline__ void i2p_mma_fp8_z(
    float d[4], const unsigned int a[4], unsigned int b0, unsigned int b1) {
  const float z = 0.0f;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
        "r"(b0), "r"(b1), "f"(z), "f"(z), "f"(z), "f"(z));
}
#endif

__device__ __forceinline__ void i2p_mma_s8_z(
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    int& d0, int& d1, int& d2, int& d3) {
  const int z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
}

template <int MODE>
__device__ __forceinline__ void i2p_unpack8_to_bf16x2(const uint2& w, unsigned int out[4]) {
  if constexpr (MODE == 1) {
    const unsigned int u0 = w.x ^ 0x80808080u;
    const unsigned int u1 = w.y ^ 0x80808080u;
    out[0] = i2p_pack_bf16x2(float(static_cast<signed char>(u0)), float(static_cast<signed char>(u0 >> 8)));
    out[1] = i2p_pack_bf16x2(float(static_cast<signed char>(u0 >> 16)), float(static_cast<signed char>(u0 >> 24)));
    out[2] = i2p_pack_bf16x2(float(static_cast<signed char>(u1)), float(static_cast<signed char>(u1 >> 8)));
    out[3] = i2p_pack_bf16x2(float(static_cast<signed char>(u1 >> 16)), float(static_cast<signed char>(u1 >> 24)));
  } else if constexpr (MODE == 2) {
    out[0] = i2p_pack_bf16x2(float(w.x & 0xFFu), float((w.x >> 8) & 0xFFu));
    out[1] = i2p_pack_bf16x2(float((w.x >> 16) & 0xFFu), float(w.x >> 24));
    out[2] = i2p_pack_bf16x2(float(w.y & 0xFFu), float((w.y >> 8) & 0xFFu));
    out[3] = i2p_pack_bf16x2(float((w.y >> 16) & 0xFFu), float(w.y >> 24));
  } else {
    out[0] = i2p_decode_fp8_e4m3x2_bf16x2(w.x);
    out[1] = i2p_decode_fp8_e4m3x2_bf16x2(w.x >> 16);
    out[2] = i2p_decode_fp8_e4m3x2_bf16x2(w.y);
    out[3] = i2p_decode_fp8_e4m3x2_bf16x2(w.y >> 16);
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 1. Prefill Exact-FP32 Router GEMM: logits[M, 128] = F32(x[M, 2304]) @ router_w[128, 2304]^T
//    BM = 16, BN = 16, BK = 32, Block: dim3(16, 16), Grid: dim3(8, ceil(M/16), 1)
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void inkling2_moe_prefill_router_gemm(
    const nv_bfloat16* __restrict__ x,
    const float* __restrict__ router_w,
    float* __restrict__ logits,
    int M) {
  const int n0 = blockIdx.x * 16;
  const int m0 = blockIdx.y * 16;
  const int tx = threadIdx.x; // 0..15 (col in tile)
  const int ty = threadIdx.y; // 0..15 (row in tile)
  const int m = m0 + ty;
  const int e = n0 + tx;

  __shared__ float s_a[16][33];
  __shared__ float s_b[16][33];

  float acc = 0.0f;
#pragma unroll 1
  for (int k0 = 0; k0 < 2304; k0 += 32) {
    if (m < M) {
      s_a[ty][tx]      = __bfloat162float(x[static_cast<size_t>(m) * 2304 + k0 + tx]);
      s_a[ty][tx + 16] = __bfloat162float(x[static_cast<size_t>(m) * 2304 + k0 + tx + 16]);
    } else {
      s_a[ty][tx] = 0.0f;
      s_a[ty][tx + 16] = 0.0f;
    }
    const int e_ld = n0 + ty;
    s_b[ty][tx]      = router_w[static_cast<size_t>(e_ld) * 2304 + k0 + tx];
    s_b[ty][tx + 16] = router_w[static_cast<size_t>(e_ld) * 2304 + k0 + tx + 16];
    __syncthreads();

#pragma unroll
    for (int k = 0; k < 32; ++k) {
      acc = fmaf(s_a[ty][k], s_b[tx][k], acc);
    }
    __syncthreads();
  }

  if (m < M) {
    logits[static_cast<size_t>(m) * 128 + e] = acc;
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 1B. Fast Hi+Lo BF16-TC Router GEMM (M >= 17, E = 128, D = 2304, FP32 router_w)
//     Splits FP32 router_w into (bf16_hi + bf16_lo) for ~1e-6 FP32 precision.
//     BM = 64, BN = 64, BK = 32, 4 warps (128 thr), 2-stage cp.async.cg.
//     Grid: dim3(2, (M + 63) / 64, 1), Block: dim3(32, 4, 1).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void i2p_f32x2_split_bf16x2(
    float a, float b, unsigned int& hi_out, unsigned int& lo_out) {
  const __nv_bfloat162 bh = __floats2bfloat162_rn(a, b);
  const float2 fh = __bfloat1622float2(bh);
  const __nv_bfloat162 bl = __floats2bfloat162_rn(
      isfinite(a) ? (a - fh.x) : 0.0f,
      isfinite(b) ? (b - fh.y) : 0.0f);
  hi_out = *reinterpret_cast<const unsigned int*>(&bh);
  lo_out = *reinterpret_cast<const unsigned int*>(&bl);
}

extern "C" __global__ __launch_bounds__(128, 4) void inkling2_moe_prefill_router_gemm_tc(
    const nv_bfloat16* __restrict__ x,
    const float* __restrict__ router_w,
    float* __restrict__ logits,
    int M) {
  constexpr int E = 128;
  constexpr int D = 2304;
  constexpr int BK = 32;
  constexpr int BK_U4 = 4;
  constexpr int N_STEPS = D / BK; // 72

  const int n0 = static_cast<int>(blockIdx.x) * 64;
  const int m0 = static_cast<int>(blockIdx.y) * 64;
  const int lane = static_cast<int>(threadIdx.x);
  const int warp = static_cast<int>(threadIdx.y);
  const int tid = warp * 32 + lane;
  const int warp_m = warp >> 1;
  const int warp_n = warp & 1;

  __shared__ alignas(16) uint4 s_a[2][64][BK_U4];
  __shared__ alignas(16) uint4 s_b0[2][64][BK_U4];
  __shared__ alignas(16) uint4 s_b1[2][64][BK_U4];

  auto swiz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const float4* w_f4 = reinterpret_cast<const float4*>(router_w);

  auto load_stage = [&](int st, int step) {
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 128;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int row = m0 + r;
      const bool valid = (row < M);
      const uint4* src = valid ? (x_u4 + static_cast<size_t>(row) * 288 + step * 4 + c) : x_u4;
      ptx_cp_async16_cg_zfill(&s_a[st][r][swiz(r, c)], src, valid);
    }
    ptx_cp_commit();
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
      const int idx = tid + iter * 128;
      const int r = idx >> 2;
      const int c = idx & 3;
      const int e_idx = n0 + r;
      const float4* wp = w_f4 + static_cast<size_t>(e_idx) * 576 + step * 8 + c * 2;
      const float4 f0 = wp[0];
      const float4 f1 = wp[1];
      uint4 hi_v, lo_v;
      i2p_f32x2_split_bf16x2(f0.x, f0.y, hi_v.x, lo_v.x);
      i2p_f32x2_split_bf16x2(f0.z, f0.w, hi_v.y, lo_v.y);
      i2p_f32x2_split_bf16x2(f1.x, f1.y, hi_v.z, lo_v.z);
      i2p_f32x2_split_bf16x2(f1.z, f1.w, hi_v.w, lo_v.w);
      const int cs = swiz(r, c);
      s_b0[st][r][cs] = hi_v;
      s_b1[st][r][cs] = lo_v;
    }
  };

  float acc[2][4][4];
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;
    }
  }

  load_stage(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();

  const int ra0 = warp_m * 32 + (lane & 15);
  const int ra1 = ra0 + 16;
  const int ca_off = lane >> 4;
  const int rb_base = warp_n * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int cb_off = (lane >> 3) & 1;

#pragma unroll 1
  for (int step = 0; step < N_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < N_STEPS) load_stage(nxt, step + 1);

#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const int ku = ks * 2;
      unsigned int a0[4], a1[4];
      ptx_ldmatrix_x4(a0[0], a0[1], a0[2], a0[3], &s_a[cur][ra0][swiz(ra0, ku + ca_off)]);
      ptx_ldmatrix_x4(a1[0], a1[1], a1[2], a1[3], &s_a[cur][ra1][swiz(ra1, ku + ca_off)]);
#pragma unroll
      for (int wn2 = 0; wn2 < 2; ++wn2) {
        const int rb = rb_base + wn2 * 16;
        const int cb = swiz(rb, ku + cb_off);
        unsigned int b0, b1, b2, b3;
        ptx_ldmatrix_x4(b0, b1, b2, b3, &s_b0[cur][rb][cb]);
        ptx_mma_m16n8k16_bf16(acc[0][wn2 * 2][0], acc[0][wn2 * 2][1], acc[0][wn2 * 2][2], acc[0][wn2 * 2][3], a0[0], a0[1], a0[2], a0[3], b0, b1);
        ptx_mma_m16n8k16_bf16(acc[0][wn2 * 2 + 1][0], acc[0][wn2 * 2 + 1][1], acc[0][wn2 * 2 + 1][2], acc[0][wn2 * 2 + 1][3], a0[0], a0[1], a0[2], a0[3], b2, b3);
        ptx_mma_m16n8k16_bf16(acc[1][wn2 * 2][0], acc[1][wn2 * 2][1], acc[1][wn2 * 2][2], acc[1][wn2 * 2][3], a1[0], a1[1], a1[2], a1[3], b0, b1);
        ptx_mma_m16n8k16_bf16(acc[1][wn2 * 2 + 1][0], acc[1][wn2 * 2 + 1][1], acc[1][wn2 * 2 + 1][2], acc[1][wn2 * 2 + 1][3], a1[0], a1[1], a1[2], a1[3], b2, b3);

        ptx_ldmatrix_x4(b0, b1, b2, b3, &s_b1[cur][rb][cb]);
        ptx_mma_m16n8k16_bf16(acc[0][wn2 * 2][0], acc[0][wn2 * 2][1], acc[0][wn2 * 2][2], acc[0][wn2 * 2][3], a0[0], a0[1], a0[2], a0[3], b0, b1);
        ptx_mma_m16n8k16_bf16(acc[0][wn2 * 2 + 1][0], acc[0][wn2 * 2 + 1][1], acc[0][wn2 * 2 + 1][2], acc[0][wn2 * 2 + 1][3], a0[0], a0[1], a0[2], a0[3], b2, b3);
        ptx_mma_m16n8k16_bf16(acc[1][wn2 * 2][0], acc[1][wn2 * 2][1], acc[1][wn2 * 2][2], acc[1][wn2 * 2][3], a1[0], a1[1], a1[2], a1[3], b0, b1);
        ptx_mma_m16n8k16_bf16(acc[1][wn2 * 2 + 1][0], acc[1][wn2 * 2 + 1][1], acc[1][wn2 * 2 + 1][2], acc[1][wn2 * 2 + 1][3], a1[0], a1[1], a1[2], a1[3], b2, b3);
      }
    }
    if (step + 1 < N_STEPS) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }

  const int g = lane >> 2;
  const int t = lane & 3;
#pragma unroll
  for (int wm = 0; wm < 2; ++wm) {
    const int row0 = m0 + warp_m * 32 + wm * 16 + g;
    const int row1 = row0 + 8;
#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
      const int col = n0 + warp_n * 32 + wn * 8 + t * 2;
      if (row0 < M) {
        logits[static_cast<size_t>(row0) * E + col]     = acc[wm][wn][0];
        logits[static_cast<size_t>(row0) * E + col + 1] = acc[wm][wn][1];
      }
      if (row1 < M) {
        logits[static_cast<size_t>(row1) * E + col]     = acc[wm][wn][2];
        logits[static_cast<size_t>(row1) * E + col + 1] = acc[wm][wn][3];
      }
    }
  }
}

// ---------------------------------------------------------------------------
// 2B2. 512-Thread 2-Bucket LPT Route Sort (E = 128)
//      Sorts experts descending by count (LPT: largest experts scheduled first
//      for 24 MB L2 residency!), emits hot (cnt > 32, BM = 1 << bm_hot_shift:
//      128 for native turbo, 64 for exact fallback) tiles into [0, num_tiles[1])
//      and cold (1..32, BM = 32) tiles into [num_tiles[1], num_tiles[0]).
//      Grid: 1, Block: 512.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(512, 1) void inkling2_moe_prefill_route_sort_v2(
    const int* __restrict__ expert_ids,
    int* __restrict__ sorted_pairs,
    int* __restrict__ inv_perm,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_begin,
    int* __restrict__ tile_end,
    int* __restrict__ num_tiles,
    int P,
    int bm_hot_shift) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bm_hot = 1 << bm_hot_shift;
  const int bm_hot_mask = bm_hot - 1;

  __shared__ int s_cnt[128];
  __shared__ unsigned int s_key[128];
  __shared__ int s_cursor[128];
  __shared__ int s_wc[4];
  __shared__ int s_wh[4];
  __shared__ int s_wco[4];
  __shared__ int s_tot_hot;

  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();

  for (int i = tid; i < P; i += 512) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < 128u) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  // Pack (count << 8) | (127 - e) so descending sort orders by largest count first,
  // breaking ties by smallest expert id.
  if (tid < 128) {
    s_key[tid] = (static_cast<unsigned int>(s_cnt[tid]) << 8) | static_cast<unsigned int>(127 - tid);
  }
  __syncthreads();

  // 128-element descending bitonic sort (28 tiny SMEM steps, ~2 us).
  for (int k = 2; k <= 128; k <<= 1) {
    for (int j = k >> 1; j > 0; j >>= 1) {
      if (tid < 128) {
        const int ixj = tid ^ j;
        if (ixj > tid) {
          const bool desc = ((tid & k) == 0);
          const unsigned int a = s_key[tid];
          const unsigned int b = s_key[ixj];
          if ((desc && a < b) || (!desc && a > b)) {
            s_key[tid] = b;
            s_key[ixj] = a;
          }
        }
      }
      __syncthreads();
    }
  }

  int e_ord = 0, c = 0, nt_h = 0, nt_c = 0;
  int scan_c = 0, scan_h = 0, scan_co = 0;
  if (tid < 128) {
    const unsigned int key = s_key[tid];
    e_ord = 127 - static_cast<int>(key & 127u);
    c = static_cast<int>(key >> 8);
    if (c > 32) {
      nt_h = (c + bm_hot_mask) >> bm_hot_shift;
    } else if (c > 0) {
      nt_c = 1;
    }
    scan_c = c;
    scan_h = nt_h;
    scan_co = nt_c;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, scan_c, off);
      const int nh = __shfl_up_sync(0xffffffffu, scan_h, off);
      const int nco = __shfl_up_sync(0xffffffffu, scan_co, off);
      if (lane >= off) { scan_c += nc; scan_h += nh; scan_co += nco; }
    }
    if (lane == 31) {
      s_wc[warp] = scan_c;
      s_wh[warp] = scan_h;
      s_wco[warp] = scan_co;
    }
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 4) ? s_wc[lane] : 0;
    int wh = (lane < 4) ? s_wh[lane] : 0;
    int wco = (lane < 4) ? s_wco[lane] : 0;
    const int nc1 = __shfl_up_sync(0xffffffffu, wc, 1);
    const int nh1 = __shfl_up_sync(0xffffffffu, wh, 1);
    const int nco1 = __shfl_up_sync(0xffffffffu, wco, 1);
    if (lane >= 1) { wc += nc1; wh += nh1; wco += nco1; }
    const int nc2 = __shfl_up_sync(0xffffffffu, wc, 2);
    const int nh2 = __shfl_up_sync(0xffffffffu, wh, 2);
    const int nco2 = __shfl_up_sync(0xffffffffu, wco, 2);
    if (lane >= 2) { wc += nc2; wh += nh2; wco += nco2; }
    if (lane == 3) {
      num_tiles[0] = wh + wco;
      num_tiles[1] = wh;
      s_tot_hot = wh;
    }
    if (lane < 4) {
      s_wc[lane] = wc - s_wc[lane];
      s_wh[lane] = wh - s_wh[lane];
      s_wco[lane] = wco - s_wco[lane];
    }
  }
  __syncthreads();

  if (tid < 128) {
    const int row_start = s_wc[warp] + (scan_c - c);
    s_cursor[e_ord] = row_start;
    if (nt_h > 0) {
      const int ts = s_wh[warp] + (scan_h - nt_h);
      for (int k = 0; k < nt_h; ++k) {
        const int b = row_start + (k << bm_hot_shift);
        const int en = (b + bm_hot < row_start + c) ? (b + bm_hot) : (row_start + c);
        tile_expert[ts + k] = e_ord;
        tile_begin[ts + k] = b;
        tile_end[ts + k] = en;
      }
    } else if (nt_c > 0) {
      const int ts = s_tot_hot + s_wco[warp] + (scan_co - 1);
      tile_expert[ts] = e_ord;
      tile_begin[ts] = row_start;
      tile_end[ts] = row_start + c;
    }
  }
  __syncthreads();

  for (int i = tid; i < P; i += 512) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < 128u) {
      const int dst = atomicAdd(&s_cursor[e], 1);
      sorted_pairs[dst] = i;
      inv_perm[i] = dst;
    }
  }
}
)cuda"
R"cuda(

// ---------------------------------------------------------------------------
// 2A. Prefill Exact Top-8 Routing (sigmoid + bias + smaller-ID tie-break + norm)
//     Grid: dim3((M + 7) / 8, 1, 1), Block: dim3(32, 8) (1 warp/token).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256, 4) void inkling2_moe_prefill_topk(
    const float* __restrict__ logits,
    const float* __restrict__ router_bias,
    const float* __restrict__ dn_outer_scale,
    int* __restrict__ expert_ids,
    float* __restrict__ gamma,
    int M,
    float route_scale) {
  const int t = blockIdx.x * 8 + threadIdx.y;
  if (t >= M) return;
  const int lane = threadIdx.x;

  float lp[4], ls[4];
  int lid[4];
  const float* lrow = logits + static_cast<size_t>(t) * 128;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int e = lane + j * 32;
    const float p = 1.0f / (1.0f + expf(-lrow[e]));
    const float b = router_bias ? router_bias[e] : 0.0f;
    lp[j] = p;
    ls[j] = p + b;
    lid[j] = e;
  }

  int sel_id[8];
  float sel_p[8];
  float sum_p = 0.0f;
#pragma unroll 1
  for (int k = 0; k < 8; ++k) {
    float best_s = -1e38f;
    int best_i = -1;
    float best_p = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int cid = lid[j];
      if (cid >= 0) {
        const float cs = ls[j];
        if (best_i < 0 || cs > best_s || (cs == best_s && cid < best_i)) {
          best_s = cs;
          best_i = cid;
          best_p = lp[j];
        }
      }
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
      const float os = __shfl_xor_sync(0xffffffffu, best_s, mask);
      const int oi = __shfl_xor_sync(0xffffffffu, best_i, mask);
      const float op = __shfl_xor_sync(0xffffffffu, best_p, mask);
      if (oi >= 0 && (best_i < 0 || os > best_s || (os == best_s && oi < best_i))) {
        best_s = os;
        best_i = oi;
        best_p = op;
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      if (lid[j] == best_i) lid[j] = -1;
    }
    if (lane == 0) {
      sel_id[k] = best_i;
      sel_p[k] = best_p;
      sum_p += best_p;
    }
  }

  if (lane == 0) {
    const float denom = sum_p + 1e-20f;
    const size_t base = static_cast<size_t>(t) * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int eid = sel_id[k];
      float w = (sel_p[k] / denom) * route_scale;
      if (dn_outer_scale) w *= dn_outer_scale[eid];
      expert_ids[base + k] = eid;
      gamma[base + k] = w;
    }
  }
}

// ---------------------------------------------------------------------------
// 2B. Prefill Counting Sort + Variable BM (32 or 64) Tile Table (E = 128)
//     Grid: 1, Block: 256.
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void inkling2_moe_prefill_route_sort(
    const int* __restrict__ expert_ids,
    int* __restrict__ sorted_pairs,
    int* __restrict__ inv_perm,
    int* __restrict__ tile_expert,
    int* __restrict__ tile_begin,
    int* __restrict__ tile_end,
    int* __restrict__ num_tiles,
    int P,
    int bm_shift) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int bm = 1 << bm_shift;
  const int bm_mask = bm - 1;

  __shared__ int s_cnt[128];
  __shared__ int s_cursor[128];
  __shared__ int s_wc[4];
  __shared__ int s_wt[4];

  if (tid < 128) s_cnt[tid] = 0;
  __syncthreads();
  for (int i = tid; i < P; i += 256) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < 128u) atomicAdd(&s_cnt[e], 1);
  }
  __syncthreads();

  int c = 0, nt = 0, scan_c = 0, scan_t = 0;
  if (tid < 128) {
    c = s_cnt[tid];
    nt = (c + bm_mask) >> bm_shift;
    scan_c = c;
    scan_t = nt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int nc = __shfl_up_sync(0xffffffffu, scan_c, off);
      const int n_t = __shfl_up_sync(0xffffffffu, scan_t, off);
      if (lane >= off) { scan_c += nc; scan_t += n_t; }
    }
    if (lane == 31) {
      s_wc[warp] = scan_c;
      s_wt[warp] = scan_t;
    }
  }
  __syncthreads();

  if (warp == 0) {
    int wc = (lane < 4) ? s_wc[lane] : 0;
    int wt = (lane < 4) ? s_wt[lane] : 0;
    const int nc1 = __shfl_up_sync(0xffffffffu, wc, 1);
    const int nt1 = __shfl_up_sync(0xffffffffu, wt, 1);
    if (lane >= 1) { wc += nc1; wt += nt1; }
    const int nc2 = __shfl_up_sync(0xffffffffu, wc, 2);
    const int nt2 = __shfl_up_sync(0xffffffffu, wt, 2);
    if (lane >= 2) { wc += nc2; wt += nt2; }
    if (lane == 3) {
      num_tiles[0] = wt;
      num_tiles[1] = 0;
    }
    if (lane < 4) {
      s_wc[lane] = wc - s_wc[lane];
      s_wt[lane] = wt - s_wt[lane];
    }
  }
  __syncthreads();

  if (tid < 128) {
    const int row_start = s_wc[warp] + (scan_c - c);
    s_cursor[tid] = row_start;
    if (c > 0) {
      const int ts = s_wt[warp] + (scan_t - nt);
      for (int k = 0; k < nt; ++k) {
        const int b = row_start + (k << bm_shift);
        const int en = (b + bm < row_start + c) ? (b + bm) : (row_start + c);
        tile_expert[ts + k] = tid;
        tile_begin[ts + k] = b;
        tile_end[ts + k] = en;
      }
    }
  }
  __syncthreads();

  for (int i = tid; i < P; i += 256) {
    const int e = expert_ids[i];
    if (static_cast<unsigned int>(e) < 128u) {
      const int dst = atomicAdd(&s_cursor[e], 1);
      sorted_pairs[dst] = i;
      inv_perm[i] = dst;
    }
  }
}

// ---------------------------------------------------------------------------
// 2C. Prefill Super-Block (GS=256) INT8 Activation Quantizer (for Q5_K gate_up)
//     Grid: ceil((M * 9) / 8), Block: 256 (1 warp = 1 super-block of 256).
// ---------------------------------------------------------------------------
extern "C" __global__ __launch_bounds__(256) void inkling2_moe_prefill_quantize_x_q5k(
    const nv_bfloat16* __restrict__ x,
    signed char* __restrict__ xq,
    float* __restrict__ x_scales,
    short* __restrict__ x_qsums,
    int M) {
  const int total_units = M * 9;
  const int warp_id = static_cast<int>((static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5);
  const int lane = threadIdx.x & 31;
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
#pragma unroll
  for (int off = 1; off < 32; off <<= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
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
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 1, 4);
  lsum += __shfl_xor_sync(0xffffffffu, lsum, 2, 4);
  if ((lane & 3) == 0) x_qsums[static_cast<size_t>(warp_id) * 8 + (lane >> 2)] = static_cast<short>(lsum);
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 3A. Prefill Gate + Up + SiTU(4, 25) BM=64, BN=128, BK=64 (NVFP4/SymQ8/AffineQ8/MXFP8)
//     8 warps (256 thr), 2-stage double-buffered cp.async.cg/ca weights + x +
//     async MXFP8 scales, 1-instr HW FP4/FP8 PTX decode, 0 bank conflicts, 0 B spills!
//     NVFP4: 25.25 KB SMEM (2 CTAs/SM <= 64 KB); 8-bit: 33.3..34.3 KB (2 CTAs/SM <= 100 KB).
//     Grid: dim3(9, max_tiles, 1), Block: dim3(32, 8).
// ---------------------------------------------------------------------------
template <int MODE, bool INTERLEAVED>
__global__ __launch_bounds__(256, 2) void inkling2_moe_prefill_gate_up_situ_bm64(
    const unsigned int* __restrict__ gu_w,
    const void* __restrict__ gu_scales,
    const void* __restrict__ gu_biases,
    const float* __restrict__ gu_outer_scale,
    const nv_bfloat16* __restrict__ x,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid,
    int sb_is_bf16) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;
  const int expert = tile_expert[tile_idx];
  const int begin = tile_begin[tile_idx];
  const int end = tile_end[tile_idx];
  const int cnt = end - begin;
  if (cnt <= 0) return;

  constexpr int I = 1152;
  constexpr int N2 = 2304;
  constexpr int BN = 128;
  constexpr int W_U4 = (MODE == 0) ? 2 : 4;
  constexpr int ROW_W_U4 = (MODE == 0) ? 72 : 144;
  constexpr int X_SWIZ_SHIFT = (MODE == 0) ? 1 : 2;
  constexpr int X_SWIZ_MASK = (MODE == 0) ? 3 : 1;
  const int base_row = blockIdx.x * BN;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  union SharedGu64 {
    struct {
      alignas(16) uint4 w[2][BN][W_U4];
      alignas(16) uint4 x[2][64][8];
      alignas(16) unsigned int sc[2][BN];
      alignas(16) unsigned int bi[MODE == 2 ? 2 : 1][BN];
      alignas(16) int tok[64];
    } pipe;
    alignas(16) nv_bfloat16 s_out[8][16][16];
  };
  __shared__ SharedGu64 sh;
#if !I2P_HAS_HW_FP4_CVT
  __shared__ unsigned int s_e2m1_lut[MODE == 0 ? 256 : 1];
  if constexpr (MODE == 0) {
    s_e2m1_lut[tid] = i2p_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  } else {
    (void)s_e2m1_lut;
  }
#endif

  if (tid < 64) sh.pipe.tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] >> 3) : -1;
  __syncthreads();

  const size_t exp_base = static_cast<size_t>(expert) * N2;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;
  const float outer_s = gu_outer_scale ? gu_outer_scale[expert] : 1.0f;

  auto row_idx_of = [&](int r, bool is_up) -> size_t {
    return exp_base + (INTERLEAVED ? (2 * (base_row + r) + (is_up ? 1 : 0)) : ((is_up ? I : 0) + base_row + r));
  };

  auto load_w = [&](int wst, bool is_up, int step) {
    if constexpr (MODE == 0) {
      const int r = tid >> 1;
      const int c = tid & 1;
      const size_t ri = row_idx_of(r, is_up);
      ptx_cp_async16_cg(&sh.pipe.w[wst][r][c ^ ((r >> 2) & 1)], w_u4 + ri * ROW_W_U4 + step * 2 + c);
      if (tid < BN) {
        const size_t sr = row_idx_of(tid, is_up);
        ptx_cp_async4_ca(&sh.pipe.sc[wst][tid],
                         reinterpret_cast<const unsigned int*>(gu_scales) + sr * 36 + step);
      }
    } else {
#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 2;
        const int c = idx & 3;
        const size_t ri = row_idx_of(r, is_up);
        ptx_cp_async16_cg(&sh.pipe.w[wst][r][c ^ (r & 3)], w_u4 + ri * ROW_W_U4 + step * 4 + c);
      }
      if (tid < BN) {
        const size_t sr = row_idx_of(tid, is_up);
        if constexpr (MODE == 4) {
          if ((step & 1) == 0) {
            ptx_cp_async4_ca(&sh.pipe.sc[wst][tid],
                             reinterpret_cast<const unsigned int*>(gu_scales) + sr * 18 + (step >> 1));
          }
        } else {
          ptx_cp_async4_ca(&sh.pipe.sc[wst][tid],
                           reinterpret_cast<const unsigned int*>(gu_scales) + sr * 36 + step);
        }
      } else if constexpr (MODE == 2) {
        const int r = tid - BN;
        const size_t sr = row_idx_of(r, is_up);
        ptx_cp_async4_ca(&sh.pipe.bi[wst][r],
                         reinterpret_cast<const unsigned int*>(gu_biases) + sr * 36 + step);
      }
    }
  };

  auto load_x = [&](int xst, int step) {
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 256) {
      const int r = idx >> 3;
      const int c = idx & 7;
      const int tok = sh.pipe.tok[r];
      uint4* dst = &sh.pipe.x[xst][r][c ^ ((r & X_SWIZ_MASK) << X_SWIZ_SHIFT)];
      if (tok >= 0) ptx_cp_async16_ca(dst, x_u4 + static_cast<size_t>(tok) * 288 + step * 8 + c);
      else *dst = make_uint4(0u, 0u, 0u, 0u);
    }
  };

  load_w(0, false, 0);
  load_x(0, 0);
  ptx_cp_commit();
  ptx_cp_wait<0>();
  __syncthreads();

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  float g_tot[8][4];
  float u_tot[8][4];
#pragma unroll
  for (int ms = 0; ms < 8; ++ms) {
    g_tot[ms][0] = g_tot[ms][1] = g_tot[ms][2] = g_tot[ms][3] = 0.0f;
    u_tot[ms][0] = u_tot[ms][1] = u_tot[ms][2] = u_tot[ms][3] = 0.0f;
  }

)cuda"
R"cuda(
  auto compute_mat = [&](int wst, int xst, int step, float tot[8][4]) {
    if constexpr (MODE == 0) {
      const unsigned int sc_w0 = sh.pipe.sc[wst][r0];
      const unsigned int sc_w1 = sh.pipe.sc[wst][r1];
      const int sw0 = (r0 >> 2) & 1;
      const int sw1 = (r1 >> 2) & 1;
#pragma unroll 1
      for (int lg2 = 0; lg2 < 2; ++lg2) {
        const float2 sf0 = i2p_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
        const float2 sf1 = i2p_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
        const unsigned short* wp0 = reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r0][lg2 ^ sw0]);
        const unsigned short* wp1 = reinterpret_cast<const unsigned short*>(&sh.pipe.w[wst][r1][lg2 ^ sw1]);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int lg = lg2 * 2 + sub;
          const unsigned short w0 = wp0[sub * 4 + t];
          const unsigned short w1 = wp1[sub * 4 + t];
#if I2P_HAS_HW_FP4_CVT
          const unsigned int a0 = i2p_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
          const unsigned int a2 = i2p_fast_e2m1x2_to_bf16x2(w0 >> 8);
          const unsigned int a1 = i2p_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
          const unsigned int a3 = i2p_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
          const unsigned int a0 = s_e2m1_lut[w0 & 0xFFu];
          const unsigned int a2 = s_e2m1_lut[w0 >> 8];
          const unsigned int a1 = s_e2m1_lut[w1 & 0xFFu];
          const unsigned int a3 = s_e2m1_lut[w1 >> 8];
#endif
          const float sc0 = (sub == 0) ? sf0.x : sf0.y;
          const float sc1 = (sub == 0) ? sf1.x : sf1.y;
          const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
          const int x_hf = t & 1;
#pragma unroll
          for (int ms = 0; ms < 8; ++ms) {
            if (ms < n_slices) {
              const int rx = ms * 8 + g;
              const uint2 xv = reinterpret_cast<const uint2*>(
                  &sh.pipe.x[xst][rx][x_col])[x_hf];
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
    } else {
      const unsigned int sc_w0 = sh.pipe.sc[wst][r0];
      const unsigned int sc_w1 = sh.pipe.sc[wst][r1];
      [[maybe_unused]] const unsigned int bi_w0 = (MODE == 2) ? sh.pipe.bi[wst][r0] : 0u;
      [[maybe_unused]] const unsigned int bi_w1 = (MODE == 2) ? sh.pipe.bi[wst][r1] : 0u;
      [[maybe_unused]] const int sc_half_sh = (step & 1) * 16;
#pragma unroll
      for (int lg = 0; lg < 2; ++lg) {
        const int col_u4 = lg * 2 + (t >> 1);
        const int hf = t & 1;
        const uint2 w0 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[wst][r0][col_u4 ^ (r0 & 3)])[hf];
        const uint2 w1 = reinterpret_cast<const uint2*>(
            &sh.pipe.w[wst][r1][col_u4 ^ (r1 & 3)])[hf];
        unsigned int wb0[4], wb1[4];
        i2p_unpack8_to_bf16x2<MODE>(w0, wb0);
        i2p_unpack8_to_bf16x2<MODE>(w1, wb1);

        float sc0, sc1;
        [[maybe_unused]] float bi0 = 0.0f;
        [[maybe_unused]] float bi1 = 0.0f;
        if constexpr (MODE == 4) {
          sc0 = i2p_decode_ue8m0((sc_w0 >> (sc_half_sh + lg * 8)) & 0xFFu);
          sc1 = i2p_decode_ue8m0((sc_w1 >> (sc_half_sh + lg * 8)) & 0xFFu);
        } else {
          sc0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc_w0 >> (lg * 16)), sb_is_bf16);
          sc1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc_w1 >> (lg * 16)), sb_is_bf16);
          if constexpr (MODE == 2) {
            bi0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(bi_w0 >> (lg * 16)), sb_is_bf16);
            bi1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(bi_w1 >> (lg * 16)), sb_is_bf16);
          }
        }
        const int x_col = (lg * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
          if (ms < n_slices) {
            const int rx = ms * 8 + g;
            const uint4 xv = sh.pipe.x[xst][rx][x_col];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, wb0[0], wb1[0], wb0[1], wb1[1], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(d0, d1, d2, d3, wb0[2], wb1[2], wb0[3], wb1[3], xv.z, xv.w);
            if constexpr (MODE == 2) {
              float my_s = i2p_sum_bf16x8(xv);
              my_s += __shfl_xor_sync(0xffffffffu, my_s, 1);
              my_s += __shfl_xor_sync(0xffffffffu, my_s, 2);
              const float xs0 = __shfl_sync(0xffffffffu, my_s, (2 * t) * 4);
              const float xs1 = __shfl_sync(0xffffffffu, my_s, (2 * t + 1) * 4);
              tot[ms][0] = fmaf(sc0, d0, fmaf(bi0, xs0, tot[ms][0]));
              tot[ms][1] = fmaf(sc0, d1, fmaf(bi0, xs1, tot[ms][1]));
              tot[ms][2] = fmaf(sc1, d2, fmaf(bi1, xs0, tot[ms][2]));
              tot[ms][3] = fmaf(sc1, d3, fmaf(bi1, xs1, tot[ms][3]));
            } else {
              tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
              tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
              tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
              tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
            }
          }
        }
      }
    }
  };

#pragma unroll 1
  for (int step = 0; step < 36; ++step) {
    const int cur_x = step & 1;
    const int nxt_x = cur_x ^ 1;
    const bool has_nxt = (step + 1 < 36);

    load_w(1, true, step);
    ptx_cp_commit();
    if (has_nxt) {
      load_x(nxt_x, step + 1);
      ptx_cp_commit();
    }

    compute_mat(0, cur_x, step, g_tot);

    if (has_nxt) ptx_cp_wait<1>();
    else ptx_cp_wait<0>();
    __syncthreads();

    if (has_nxt) {
      load_w(0, false, step + 1);
      ptx_cp_commit();
    }

    compute_mat(1, cur_x, step, u_tot);

    if (has_nxt) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }
  __syncthreads();

  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = i2p_situ_epilogue(g_tot[s0][0], u_tot[s0][0], outer_s);
      sh.s_out[warp][2 * t + 1][g]     = i2p_situ_epilogue(g_tot[s0][1], u_tot[s0][1], outer_s);
      sh.s_out[warp][2 * t][g + 8]     = i2p_situ_epilogue(g_tot[s0][2], u_tot[s0][2], outer_s);
      sh.s_out[warp][2 * t + 1][g + 8] = i2p_situ_epilogue(g_tot[s0][3], u_tot[s0][3], outer_s);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = i2p_situ_epilogue(g_tot[s1][0], u_tot[s1][0], outer_s);
        sh.s_out[warp][8 + 2 * t + 1][g]     = i2p_situ_epilogue(g_tot[s1][1], u_tot[s1][1], outer_s);
        sh.s_out[warp][8 + 2 * t][g + 8]     = i2p_situ_epilogue(g_tot[s1][2], u_tot[s1][2], outer_s);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = i2p_situ_epilogue(g_tot[s1][3], u_tot[s1][3], outer_s);
      }
      __syncwarp();
      const int r_in = lane >> 1;
      const int half = lane & 1;
      const int r_loc = pass * 16 + r_in;
      if (r_loc < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * I + w_col0) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncwarp();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 3B. Prefill Q5_K Gate + Up + SiTU(4, 25) BM=32, BN=64, BK=256 (UNITS = 9)
//     INT8 Tensor Core mma.m16n8k32.s8, coalesced uint4 BF16 mid output, 0 B spills!
//     Grid: dim3(18, max_tiles, 1), Block: dim3(32, 4).
// ---------------------------------------------------------------------------
template <bool INTERLEAVED>
__global__ __launch_bounds__(128, 2) void inkling2_moe_prefill_gate_up_situ_q5k_bm32(
    const unsigned int* __restrict__ gu_w,
    const unsigned char* __restrict__ gu_scales,
    const unsigned short* __restrict__ gu_biases,
    const float* __restrict__ gu_outer_scale,
    const signed char* __restrict__ xq,
    const float* __restrict__ x_scales,
    const short* __restrict__ x_qsums,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ mid) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;
  const int expert = tile_expert[tile_idx];
  const int begin = tile_begin[tile_idx];
  const int end = tile_end[tile_idx];
  const int cnt = end - begin;
  if (cnt <= 0) return;

  constexpr int I = 1152;
  constexpr int N2 = 2304;
  constexpr int UNITS = 9;
  constexpr int ROW_V4 = 90;
  const int base_row = blockIdx.x * 64;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct WeightStage {
    alignas(16) uint4 w[64][11];
    alignas(16) uint4 sc[64];
    alignas(16) unsigned int bi[64];
  };
  union SharedQ5k32 {
    struct {
      WeightStage wst[2];
      alignas(16) uint4 s_xq[32][16];
      alignas(16) uint4 s_xqs[32];
      alignas(16) float s_xsc[32];
      alignas(16) int s_tok[32];
    } pipe;
    alignas(16) nv_bfloat16 s_out[4][16][16];
  };
  __shared__ SharedQ5k32 sh;

  if (tid < 32) sh.pipe.s_tok[tid] = (tid < cnt) ? (sorted_pairs[begin + tid] >> 3) : -1;
  __syncthreads();

  const size_t exp_base = static_cast<size_t>(expert) * N2;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const uint4* sc_u4 = reinterpret_cast<const uint4*>(gu_scales);
  const unsigned int* bi_u32 = reinterpret_cast<const unsigned int*>(gu_biases);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const uint4* xqs_u4 = reinterpret_cast<const uint4*>(x_qsums);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;
  const float outer_s = gu_outer_scale ? gu_outer_scale[expert] : 1.0f;

  auto row_idx_of = [&](int r, bool is_up) -> size_t {
    return exp_base + (INTERLEAVED ? (2 * (base_row + r) + (is_up ? 1 : 0)) : ((is_up ? I : 0) + base_row + r));
  };

  auto load_w = [&](int st, bool is_up, int unit) {
#pragma unroll
    for (int iter = 0; iter < 5; ++iter) {
      const int idx = tid + iter * 128;
      const int r = idx / 10;
      const int c = idx - r * 10;
      const size_t ri = row_idx_of(r, is_up);
      ptx_cp_async16_cg(&sh.pipe.wst[st].w[r][c], w_u4 + ri * ROW_V4 + unit * 10 + c);
    }
    if (tid < 64) {
      const size_t sr = row_idx_of(tid, is_up);
      ptx_cp_async16_cg(&sh.pipe.wst[st].sc[tid], sc_u4 + sr * UNITS + unit);
    } else {
      const int r = tid - 64;
      const size_t sr = row_idx_of(r, is_up);
      sh.pipe.wst[st].bi[r] = bi_u32[sr * UNITS + unit];
    }
    ptx_cp_commit();
  };

  auto load_x_unit = [&](int unit) {
    const int total_u4 = load_x_rows * 16;
    for (int idx = tid; idx < total_u4; idx += 128) {
      const int r = idx >> 4;
      const int c = idx & 15;
      const int tok = sh.pipe.s_tok[r];
      uint4* dst = &sh.pipe.s_xq[r][c ^ (r & 7)];
      if (tok >= 0) ptx_cp_async16_ca(dst, xq_u4 + (static_cast<size_t>(tok) * UNITS + unit) * 16 + c);
      else *dst = make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < load_x_rows) {
      const int tok = sh.pipe.s_tok[tid];
      if (tok >= 0) {
        sh.pipe.s_xsc[tid] = x_scales[static_cast<size_t>(tok) * UNITS + unit];
        sh.pipe.s_xqs[tid] = xqs_u4[static_cast<size_t>(tok) * UNITS + unit];
      } else {
        sh.pipe.s_xsc[tid] = 0.0f;
        sh.pipe.s_xqs[tid] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    ptx_cp_commit();
  };

  load_w(0, false, 0);
  load_x_unit(0);
  ptx_cp_wait<0>();
  __syncthreads();

  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;
  float g_tot[4][4] = {{0.0f}};
  float u_tot[4][4] = {{0.0f}};

  auto compute_stage = [&](int st, float tot[4][4]) {
    const uint4 sc0 = sh.pipe.wst[st].sc[r0];
    const uint4 sc1 = sh.pipe.wst[st].sc[r1];
    int idot[4][4] = {{0}};
#pragma unroll 1
    for (int s = 0; s < 8; ++s) {
      unsigned int a0, a1, a2, a3;
      i2p_load_pair_q5k(reinterpret_cast<const unsigned int*>(sh.pipe.wst[st].w[r0]) + s * 5, t, a0, a2);
      i2p_load_pair_q5k(reinterpret_cast<const unsigned int*>(sh.pipe.wst[st].w[r1]) + s * 5, t, a1, a3);
      const unsigned int sw0 = (s < 2) ? sc0.x : (s < 4 ? sc0.y : (s < 6 ? sc0.z : sc0.w));
      const unsigned int sw1 = (s < 2) ? sc1.x : (s < 4 ? sc1.y : (s < 6 ? sc1.z : sc1.w));
      const int shft = (s & 1) * 16;
      const int ws0 = static_cast<int>((sw0 >> shft) & 0xffu);
      const int ws1 = static_cast<int>((sw1 >> shft) & 0xffu);
      const int col0 = (2 * s) ^ g;
      const int col1 = (2 * s + 1) ^ g;
#pragma unroll
      for (int ms = 0; ms < 4; ++ms) {
        if (ms < n_slices) {
          const int rx = ms * 8 + g;
          const unsigned int b0 = reinterpret_cast<const unsigned int*>(&sh.pipe.s_xq[rx][col0])[t];
          const unsigned int b1 = reinterpret_cast<const unsigned int*>(&sh.pipe.s_xq[rx][col1])[t];
          int c0, c1, c2, c3;
          ptx_mma_m16n8k32_s8_z(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
          idot[ms][0] += c0 * ws0;
          idot[ms][1] += c1 * ws0;
          idot[ms][2] += c2 * ws1;
          idot[ms][3] += c3 * ws1;
        }
      }
    }
    const unsigned int b0p = sh.pipe.wst[st].bi[r0];
    const unsigned int b1p = sh.pipe.wst[st].bi[r1];
    const float2 dm0 = __half22float2(*reinterpret_cast<const __half2*>(&b0p));
    const float2 dm1 = __half22float2(*reinterpret_cast<const __half2*>(&b1p));
#pragma unroll
    for (int ms = 0; ms < 4; ++ms) {
      if (ms < n_slices) {
        const int c0_loc = ms * 8 + 2 * t;
        const int c1_loc = c0_loc + 1;
        const float ad0 = sh.pipe.s_xsc[c0_loc];
        const float ad1 = sh.pipe.s_xsc[c1_loc];
        const uint4 qs0 = sh.pipe.s_xqs[c0_loc];
        const uint4 qs1 = sh.pipe.s_xqs[c1_loc];
        tot[ms][0] = fmaf(ad0, fmaf(dm0.x, float(idot[ms][0]), -dm0.y * float(i2p_min_dot8(sc0, qs0))), tot[ms][0]);
        tot[ms][1] = fmaf(ad1, fmaf(dm0.x, float(idot[ms][1]), -dm0.y * float(i2p_min_dot8(sc0, qs1))), tot[ms][1]);
        tot[ms][2] = fmaf(ad0, fmaf(dm1.x, float(idot[ms][2]), -dm1.y * float(i2p_min_dot8(sc1, qs0))), tot[ms][2]);
        tot[ms][3] = fmaf(ad1, fmaf(dm1.x, float(idot[ms][3]), -dm1.y * float(i2p_min_dot8(sc1, qs1))), tot[ms][3]);
      }
    }
  };

#pragma unroll 1
  for (int unit = 0; unit < UNITS; ++unit) {
    load_w(1, true, unit);
    compute_stage(0, g_tot);
    ptx_cp_wait<0>();
    __syncthreads();
    if (unit + 1 < UNITS) load_w(0, false, unit + 1);
    compute_stage(1, u_tot);
    __syncthreads();
    if (unit + 1 < UNITS) {
      load_x_unit(unit + 1);
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }

  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt > 16) ? 2 : 1;
#pragma unroll
  for (int pass = 0; pass < 2; ++pass) {
    if (pass < n_passes) {
      const int s0 = pass * 2;
      const int s1 = s0 + 1;
      sh.s_out[warp][2 * t][g]         = i2p_situ_epilogue(g_tot[s0][0], u_tot[s0][0], outer_s);
      sh.s_out[warp][2 * t + 1][g]     = i2p_situ_epilogue(g_tot[s0][1], u_tot[s0][1], outer_s);
      sh.s_out[warp][2 * t][g + 8]     = i2p_situ_epilogue(g_tot[s0][2], u_tot[s0][2], outer_s);
      sh.s_out[warp][2 * t + 1][g + 8] = i2p_situ_epilogue(g_tot[s0][3], u_tot[s0][3], outer_s);
      if (s1 < n_slices) {
        sh.s_out[warp][8 + 2 * t][g]         = i2p_situ_epilogue(g_tot[s1][0], u_tot[s1][0], outer_s);
        sh.s_out[warp][8 + 2 * t + 1][g]     = i2p_situ_epilogue(g_tot[s1][1], u_tot[s1][1], outer_s);
        sh.s_out[warp][8 + 2 * t][g + 8]     = i2p_situ_epilogue(g_tot[s1][2], u_tot[s1][2], outer_s);
        sh.s_out[warp][8 + 2 * t + 1][g + 8] = i2p_situ_epilogue(g_tot[s1][3], u_tot[s1][3], outer_s);
      }
      __syncwarp();
      const int r_in = lane >> 1;
      const int half = lane & 1;
      const int r_loc = pass * 16 + r_in;
      if (r_loc < cnt) {
        ptx_st_cs_u4(
            reinterpret_cast<uint4*>(mid + static_cast<size_t>(begin + r_loc) * I + w_col0) + half,
            reinterpret_cast<const uint4*>(sh.s_out[warp][r_in])[half]);
      }
      __syncwarp();
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 4. Prefill Down Projection BM=64, BN=128, BK=64 (NVFP4/SymQ8/AffineQ8/MXFP8)
//    K = 1152 (18 steps), N = 2304 (18 N-tiles), 8 warps (256 thr), 2-stage
//    cp.async + async MXFP8 scales + HW FP4/FP8 PTX decode + BF16 MMA, 0 spills!
//    Handles both BM=64 and BM=32 tiles (via dynamic n_slices / n_passes).
//    Grid: dim3(18, max_tiles, 1), Block: dim3(32, 8).
// ---------------------------------------------------------------------------
template <int MODE>
__global__ __launch_bounds__(256, MODE == 0 ? 3 : 2) void inkling2_moe_prefill_down_bm64(
    const unsigned int* __restrict__ dn_w,
    const void* __restrict__ dn_scales,
    const void* __restrict__ dn_biases,
    const nv_bfloat16* __restrict__ mid,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int sb_is_bf16) {
  const int tile_idx = blockIdx.y;
  if (tile_idx >= num_tiles[0]) return;
  const int expert = tile_expert[tile_idx];
  const int begin = tile_begin[tile_idx];
  const int end = tile_end[tile_idx];
  const int cnt = end - begin;
  if (cnt <= 0) return;

  constexpr int N = 2304;
  constexpr int BN = 128;
  constexpr int W_U4 = (MODE == 0) ? 2 : 4;
  constexpr int ROW_W_U4 = (MODE == 0) ? 36 : 72;
  constexpr int X_SWIZ_SHIFT = (MODE == 0) ? 1 : 2;
  constexpr int X_SWIZ_MASK = (MODE == 0) ? 3 : 1;
  const int base_row = blockIdx.x * BN;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct StageDn64 {
    alignas(16) uint4 x[64][8];
    alignas(16) uint4 w[BN][W_U4];
    alignas(16) unsigned int sc[BN];
    alignas(16) unsigned int bi[MODE == 2 ? BN : 1];
  };
  union SharedDn64 {
    StageDn64 st[2];
    alignas(16) nv_bfloat16 s_out[8][16][16];
  };
  __shared__ SharedDn64 sh;
#if !I2P_HAS_HW_FP4_CVT
  __shared__ unsigned int s_e2m1_lut[MODE == 0 ? 256 : 1];
  if constexpr (MODE == 0) {
    s_e2m1_lut[tid] = i2p_e2m1x2_to_bf16x2(static_cast<unsigned int>(tid));
  } else {
    (void)s_e2m1_lut;
  }
#endif

  const size_t exp_row0 = static_cast<size_t>(expert) * N + base_row;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(dn_w) + exp_row0 * ROW_W_U4;
  const uint4* mid_u4 = reinterpret_cast<const uint4*>(mid);
  const int n_slices = (cnt + 7) >> 3;
  const int load_x_rows = n_slices * 8;

  auto load_stage = [&](int s_idx, int step) {
    if constexpr (MODE == 0) {
      const int r = tid >> 1;
      const int c = tid & 1;
      ptx_cp_async16_cg(&sh.st[s_idx].w[r][c ^ ((r >> 2) & 1)],
                        w_u4 + static_cast<size_t>(r) * ROW_W_U4 + step * 2 + c);
      if (tid < BN) {
        ptx_cp_async4_ca(&sh.st[s_idx].sc[tid],
                         reinterpret_cast<const unsigned int*>(dn_scales) + (exp_row0 + tid) * 18 + step);
      }
    } else {
#pragma unroll
      for (int iter = 0; iter < 2; ++iter) {
        const int idx = tid + iter * 256;
        const int r = idx >> 2;
        const int c = idx & 3;
        ptx_cp_async16_cg(&sh.st[s_idx].w[r][c ^ (r & 3)],
                          w_u4 + static_cast<size_t>(r) * ROW_W_U4 + step * 4 + c);
      }
      if (tid < BN) {
        if constexpr (MODE == 4) {
          if ((step & 1) == 0) {
            ptx_cp_async4_ca(&sh.st[(step >> 1) & 1].sc[tid],
                             reinterpret_cast<const unsigned int*>(dn_scales) + (exp_row0 + tid) * 9 + (step >> 1));
          }
        } else {
          ptx_cp_async4_ca(&sh.st[s_idx].sc[tid],
                           reinterpret_cast<const unsigned int*>(dn_scales) + (exp_row0 + tid) * 18 + step);
        }
      } else if constexpr (MODE == 2) {
        const int r = tid - BN;
        ptx_cp_async4_ca(&sh.st[s_idx].bi[r],
                         reinterpret_cast<const unsigned int*>(dn_biases) + (exp_row0 + r) * 18 + step);
      }
    }
    const int total_x = load_x_rows * 8;
    for (int idx = tid; idx < total_x; idx += 256) {
      const int r = idx >> 3;
      const int c = idx & 7;
      uint4* dst = &sh.st[s_idx].x[r][c ^ ((r & X_SWIZ_MASK) << X_SWIZ_SHIFT)];
      if (r < cnt) ptx_cp_async16_ca(dst, mid_u4 + static_cast<size_t>(begin + r) * 144 + step * 8 + c);
      else *dst = make_uint4(0u, 0u, 0u, 0u);
    }
    ptx_cp_commit();
  };

  load_stage(0, 0);

  float tot[8][4];
#pragma unroll
  for (int ms = 0; ms < 8; ++ms) {
    tot[ms][0] = tot[ms][1] = tot[ms][2] = tot[ms][3] = 0.0f;
  }
  const int r0 = warp * 16 + g;
  const int r1 = r0 + 8;

#pragma unroll 1
  for (int step = 0; step < 18; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < 18) {
      load_stage(nxt, step + 1);
      ptx_cp_wait<1>();
    } else {
      ptx_cp_wait<0>();
    }
    __syncthreads();

    if constexpr (MODE == 0) {
      const unsigned int sc_w0 = sh.st[cur].sc[r0];
      const unsigned int sc_w1 = sh.st[cur].sc[r1];
      const int sw0 = (r0 >> 2) & 1;
      const int sw1 = (r1 >> 2) & 1;
#pragma unroll 1
      for (int lg2 = 0; lg2 < 2; ++lg2) {
        const float2 sf0 = i2p_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w0 >> (lg2 * 16)));
        const float2 sf1 = i2p_fast_e4m3x2_to_f2(static_cast<unsigned short>(sc_w1 >> (lg2 * 16)));
        const unsigned short* wp0 = reinterpret_cast<const unsigned short*>(&sh.st[cur].w[r0][lg2 ^ sw0]);
        const unsigned short* wp1 = reinterpret_cast<const unsigned short*>(&sh.st[cur].w[r1][lg2 ^ sw1]);
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
          const int lg = lg2 * 2 + sub;
          const unsigned short w0 = wp0[sub * 4 + t];
          const unsigned short w1 = wp1[sub * 4 + t];
#if I2P_HAS_HW_FP4_CVT
          const unsigned int a0 = i2p_fast_e2m1x2_to_bf16x2(w0 & 0xFFu);
          const unsigned int a2 = i2p_fast_e2m1x2_to_bf16x2(w0 >> 8);
          const unsigned int a1 = i2p_fast_e2m1x2_to_bf16x2(w1 & 0xFFu);
          const unsigned int a3 = i2p_fast_e2m1x2_to_bf16x2(w1 >> 8);
#else
          const unsigned int a0 = s_e2m1_lut[w0 & 0xFFu];
          const unsigned int a2 = s_e2m1_lut[w0 >> 8];
          const unsigned int a1 = s_e2m1_lut[w1 & 0xFFu];
          const unsigned int a3 = s_e2m1_lut[w1 >> 8];
#endif
          const float sc0 = (sub == 0) ? sf0.x : sf0.y;
          const float sc1 = (sub == 0) ? sf1.x : sf1.y;
          const int x_col = (lg * 2 + (t >> 1)) ^ ((g & 3) << 1);
          const int x_hf = t & 1;
#pragma unroll
          for (int ms = 0; ms < 8; ++ms) {
            if (ms < n_slices) {
              const int rx = ms * 8 + g;
              const uint2 xv = reinterpret_cast<const uint2*>(
                  &sh.st[cur].x[rx][x_col])[x_hf];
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
    } else {
      const int sc_st = (MODE == 4) ? ((step >> 1) & 1) : cur;
      const unsigned int sc_w0 = sh.st[sc_st].sc[r0];
      const unsigned int sc_w1 = sh.st[sc_st].sc[r1];
      [[maybe_unused]] const unsigned int bi_w0 = (MODE == 2) ? sh.st[cur].bi[r0] : 0u;
      [[maybe_unused]] const unsigned int bi_w1 = (MODE == 2) ? sh.st[cur].bi[r1] : 0u;
      [[maybe_unused]] const int sc_half_sh = (step & 1) * 16;
#pragma unroll
      for (int lg = 0; lg < 2; ++lg) {
        const int col_u4 = lg * 2 + (t >> 1);
        const int hf = t & 1;
        const uint2 w0 = reinterpret_cast<const uint2*>(
            &sh.st[cur].w[r0][col_u4 ^ (r0 & 3)])[hf];
        const uint2 w1 = reinterpret_cast<const uint2*>(
            &sh.st[cur].w[r1][col_u4 ^ (r1 & 3)])[hf];
        unsigned int wb0[4], wb1[4];
        i2p_unpack8_to_bf16x2<MODE>(w0, wb0);
        i2p_unpack8_to_bf16x2<MODE>(w1, wb1);

        float sc0, sc1;
        [[maybe_unused]] float bi0 = 0.0f;
        [[maybe_unused]] float bi1 = 0.0f;
        if constexpr (MODE == 4) {
          sc0 = i2p_decode_ue8m0((sc_w0 >> (sc_half_sh + lg * 8)) & 0xFFu);
          sc1 = i2p_decode_ue8m0((sc_w1 >> (sc_half_sh + lg * 8)) & 0xFFu);
        } else {
          sc0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc_w0 >> (lg * 16)), sb_is_bf16);
          sc1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc_w1 >> (lg * 16)), sb_is_bf16);
          if constexpr (MODE == 2) {
            bi0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(bi_w0 >> (lg * 16)), sb_is_bf16);
            bi1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(bi_w1 >> (lg * 16)), sb_is_bf16);
          }
        }
        const int x_col = (lg * 4 + t) ^ ((g & 1) << 2);
#pragma unroll
        for (int ms = 0; ms < 8; ++ms) {
          if (ms < n_slices) {
            const int rx = ms * 8 + g;
            const uint4 xv = sh.st[cur].x[rx][x_col];
            float d0, d1, d2, d3;
            ptx_mma_m16n8k16_bf16_z(d0, d1, d2, d3, wb0[0], wb1[0], wb0[1], wb1[1], xv.x, xv.y);
            ptx_mma_m16n8k16_bf16(d0, d1, d2, d3, wb0[2], wb1[2], wb0[3], wb1[3], xv.z, xv.w);
            if constexpr (MODE == 2) {
              float my_s = i2p_sum_bf16x8(xv);
              my_s += __shfl_xor_sync(0xffffffffu, my_s, 1);
              my_s += __shfl_xor_sync(0xffffffffu, my_s, 2);
              const float xs0 = __shfl_sync(0xffffffffu, my_s, (2 * t) * 4);
              const float xs1 = __shfl_sync(0xffffffffu, my_s, (2 * t + 1) * 4);
              tot[ms][0] = fmaf(sc0, d0, fmaf(bi0, xs0, tot[ms][0]));
              tot[ms][1] = fmaf(sc0, d1, fmaf(bi0, xs1, tot[ms][1]));
              tot[ms][2] = fmaf(sc1, d2, fmaf(bi1, xs0, tot[ms][2]));
              tot[ms][3] = fmaf(sc1, d3, fmaf(bi1, xs1, tot[ms][3]));
            } else {
              tot[ms][0] = fmaf(sc0, d0, tot[ms][0]);
              tot[ms][1] = fmaf(sc0, d1, tot[ms][1]);
              tot[ms][2] = fmaf(sc1, d2, tot[ms][2]);
              tot[ms][3] = fmaf(sc1, d3, tot[ms][3]);
            }
          }
        }
      }
    }
    __syncthreads();
  }

  const int w_col0 = base_row + warp * 16;
  const int n_passes = (cnt + 15) >> 4;
#pragma unroll
  for (int pass = 0; pass < 4; ++pass) {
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
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5A. Prefill Vectorized Unsort + Weighted Combine (288 threads = 2304 cols exact!)
//     Grid: dim3(1, M, 1), Block: 288.
// ---------------------------------------------------------------------------
template <bool EMIT_COPY>
__global__ __launch_bounds__(288, 2) void inkling2_moe_prefill_combine(
    const nv_bfloat16* __restrict__ down_out,
    const float* __restrict__ gamma,
    const int* __restrict__ inv_perm,
    nv_bfloat16* __restrict__ out_a,
    nv_bfloat16* __restrict__ out_b,
    int M) {
  const int tok = blockIdx.y;
  const int col8 = threadIdx.x;
  if (tok >= M || col8 >= 288) return;

  __shared__ int s_srow[8];
  __shared__ float s_sc[8];
  if (col8 < 8) {
    const int bp = tok * 8 + col8;
    s_srow[col8] = inv_perm[bp];
    s_sc[col8] = gamma[bp];
  }
  __syncthreads();

  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const uint4* dn_u4 = reinterpret_cast<const uint4*>(down_out);
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const float sc = s_sc[k];
    const uint4 raw = dn_u4[static_cast<size_t>(s_srow[k]) * 288 + col8];
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float2 f = __bfloat1622float2(p[j]);
      acc[2 * j] = fmaf(f.x, sc, acc[2 * j]);
      acc[2 * j + 1] = fmaf(f.y, sc, acc[2 * j + 1]);
    }
  }
  uint4 ov;
  __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
  for (int j = 0; j < 4; ++j) op[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
  reinterpret_cast<uint4*>(out_a)[static_cast<size_t>(tok) * 288 + col8] = ov;
  if constexpr (EMIT_COPY) {
    reinterpret_cast<uint4*>(out_b)[static_cast<size_t>(tok) * 288 + col8] = ov;
  }
}

// ---------------------------------------------------------------------------
// 5B. Prefill Static ShortConv(k=4, linear OR tree) + Optional Residual + Hist
//     Grid: dim3(18, min(M, 64), 1), Block: 128 (18 * 128 = 2304 exact!).
// ---------------------------------------------------------------------------
template <bool HAS_RESIDUAL, bool HAS_TAPS>
__global__ __launch_bounds__(128, 4) void inkling2_moe_prefill_sconv_res(
    const nv_bfloat16* __restrict__ moe_out,
    const float* __restrict__ post_conv_w,
    const nv_bfloat16* __restrict__ hist_in,
    const nv_bfloat16* __restrict__ residual,
    const int* __restrict__ conv_taps,
    nv_bfloat16* __restrict__ out_y,
    nv_bfloat16* __restrict__ out_hist,
    int M,
    int update_hist) {
  constexpr int D = 2304;
  constexpr float kScale = 0.44721359549995793f;
  const int col = blockIdx.x * 128 + threadIdx.x;
  if (col >= D) return;

  const float4 wf = reinterpret_cast<const float4*>(post_conv_w)[col];
  for (int t = blockIdx.y; t < M; t += gridDim.y) {
    float x3, x2, x1, x0;
    if constexpr (HAS_TAPS) {
      auto load_tap = [&](int idx) -> float {
        if (idx >= 0) {
          return (idx < M) ? __bfloat162float(moe_out[static_cast<size_t>(idx) * D + col]) : 0.0f;
        }
        const int hr = idx + 3;
        return (hr >= 0 && hr < 3) ? __bfloat162float(hist_in[static_cast<size_t>(hr) * D + col]) : 0.0f;
      };
      const int4 taps = reinterpret_cast<const int4*>(conv_taps)[t];
      x3 = load_tap(taps.x);
      x2 = load_tap(taps.y);
      x1 = load_tap(taps.z);
      x0 = load_tap(taps.w);
    } else {
      auto load_full = [&](int row) -> float {
        if (row < 3) return __bfloat162float(hist_in[static_cast<size_t>(row) * D + col]);
        return __bfloat162float(moe_out[static_cast<size_t>(row - 3) * D + col]);
      };
      x3 = load_full(t + 0);
      x2 = load_full(t + 1);
      x1 = load_full(t + 2);
      x0 = load_full(t + 3);
    }
    const float conv_acc = __fadd_rn(
        __fadd_rn(__fadd_rn(__fadd_rn(x0, __fmul_rn(wf.x, x3)), __fmul_rn(wf.y, x2)),
                  __fmul_rn(wf.z, x1)),
        __fmul_rn(wf.w, x0));
    const nv_bfloat16 conv_bf = __float2bfloat16_rn(__fmul_rn(conv_acc, kScale));
    const size_t off = static_cast<size_t>(t) * D + col;
    if constexpr (HAS_RESIDUAL) {
      out_y[off] = __float2bfloat16_rn(__bfloat162float(residual[off]) + __bfloat162float(conv_bf));
    } else {
      out_y[off] = conv_bf;
    }
  }

  if (out_hist != nullptr && blockIdx.y == 0) {
#pragma unroll
    for (int r = 0; r < 3; ++r) {
      const int src = (update_hist ? M : 0) + r;
      out_hist[static_cast<size_t>(r) * D + col] =
          (src < 3) ? hist_in[static_cast<size_t>(src) * D + col]
                    : moe_out[static_cast<size_t>(src - 3) * D + col];
    }
  }
}
)cuda"
R"cuda(
// ---------------------------------------------------------------------------
// 5C. Fused Vectorized Unsort + Weighted Combine + Static ShortConv(k=4, linear)
//     + Optional Residual + Optional Pre-Conv Emit + History Update
//     Reads down_out[inv_perm] directly into a 3-register BF16 sliding window
//     (0-ULP bit-exact with unfused combine + sconv_res, eliminates moe_out
//     DRAM round-trip!). Zero SMEM, zero __syncthreads() (warp shuffle for
//     inv_perm/gamma), 256B coalesced warp loads/stores (4 cols/thread uint2).
//     Grid: dim3(9, grid_y, 1), Block: dim3(64, 1, 1) (9 * 64 * 4 = 2304 exact!).
// ---------------------------------------------------------------------------
template <bool HAS_RESIDUAL, bool EMIT_PRE_CONV>
__global__ __launch_bounds__(64, 8) void inkling2_moe_prefill_combine_sconv_res(
    const nv_bfloat16* __restrict__ down_out,
    const float* __restrict__ gamma,
    const int* __restrict__ inv_perm,
    const float* __restrict__ post_conv_w,
    const nv_bfloat16* __restrict__ hist_in,
    const nv_bfloat16* __restrict__ residual,
    nv_bfloat16* __restrict__ out_y,
    nv_bfloat16* __restrict__ out_hist,
    nv_bfloat16* __restrict__ out_pre_conv,
    int M,
    int update_hist) {
  constexpr int D = 2304;
  constexpr int D_U2 = D / 4; // 576
  constexpr float kScale = 0.44721359549995793f;

  const int col4 = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
  if (col4 >= D_U2) return;
  const int col0 = col4 * 4;
  const int lane = static_cast<int>(threadIdx.x) & 31;

  const int gy = static_cast<int>(gridDim.y);
  const int chunk = (M + gy - 1) / gy;
  const int t_start = static_cast<int>(blockIdx.y) * chunk;
  const int t_end = min(M, t_start + chunk);
  if (t_start >= t_end) return;

  const uint2* dn_u2 = reinterpret_cast<const uint2*>(down_out);
  const float4* pw4 = reinterpret_cast<const float4*>(post_conv_w) + col0;
  const float4 wf0 = pw4[0];
  const float4 wf1 = pw4[1];
  const float4 wf2 = pw4[2];
  const float4 wf3 = pw4[3];

  auto load_hist_u2 = [&](int hrow) -> uint2 {
    const size_t base = static_cast<size_t>(hrow) * D + col0;
    uint2 u;
    nv_bfloat16* p = reinterpret_cast<nv_bfloat16*>(&u);
    p[0] = hist_in[base + 0];
    p[1] = hist_in[base + 1];
    p[2] = hist_in[base + 2];
    p[3] = hist_in[base + 3];
    return u;
  };

  auto combine_tok_u2 = [&](int tok) -> uint2 {
    int sr_lane = 0;
    float sc_lane = 0.0f;
    if (lane < 8) {
      const int bp = tok * 8 + lane;
      sr_lane = __ldg(inv_perm + bp);
      sc_lane = __ldg(gamma + bp);
    }
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int srow = __shfl_sync(0xffffffffu, sr_lane, k);
      const float sc = __shfl_sync(0xffffffffu, sc_lane, k);
      const uint2 raw = i2p_ld_cs_u2(dn_u2 + static_cast<size_t>(srow) * D_U2 + col4);
      const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
      const float2 f0 = __bfloat1622float2(p[0]);
      const float2 f1 = __bfloat1622float2(p[1]);
      a0 = fmaf(f0.x, sc, a0);
      a1 = fmaf(f0.y, sc, a1);
      a2 = fmaf(f1.x, sc, a2);
      a3 = fmaf(f1.y, sc, a3);
    }
    uint2 ov;
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
    op[0] = __floats2bfloat162_rn(a0, a1);
    op[1] = __floats2bfloat162_rn(a2, a3);
    return ov;
  };

  auto load_full_u2 = [&](int row) -> uint2 {
    if (row < 3) return load_hist_u2(row);
    return combine_tok_u2(row - 3);
  };

  auto conv1 = [](float x3, float x2, float x1, float x0, const float4& wf) -> nv_bfloat16 {
    const float conv_acc = __fadd_rn(
        __fadd_rn(__fadd_rn(__fadd_rn(x0, __fmul_rn(wf.x, x3)), __fmul_rn(wf.y, x2)),
                  __fmul_rn(wf.z, x1)),
        __fmul_rn(wf.w, x0));
    return __float2bfloat16_rn(__fmul_rn(conv_acc, kScale));
  };

  uint2 w3 = load_full_u2(t_start + 0);
  uint2 w2 = load_full_u2(t_start + 1);
  uint2 w1 = load_full_u2(t_start + 2);

  uint2* out_u2 = reinterpret_cast<uint2*>(out_y);
  [[maybe_unused]] uint2* pre_u2 = reinterpret_cast<uint2*>(out_pre_conv);
  [[maybe_unused]] const uint2* res_u2 = reinterpret_cast<const uint2*>(residual);

#pragma unroll 1
  for (int t = t_start; t < t_end; ++t) {
    const uint2 w0 = combine_tok_u2(t);
    const size_t off_u2 = static_cast<size_t>(t) * D_U2 + col4;
    if constexpr (EMIT_PRE_CONV) {
      pre_u2[off_u2] = w0;
    }

    const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&w3);
    const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&w2);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&w1);
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&w0);

    uint2 rv = make_uint2(0u, 0u);
    if constexpr (HAS_RESIDUAL) {
      rv = res_u2[off_u2];
    }
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);

    uint2 yv;
    __nv_bfloat162* yp = reinterpret_cast<__nv_bfloat162*>(&yv);
    {
      const float2 f3 = __bfloat1622float2(p3[0]);
      const float2 f2 = __bfloat1622float2(p2[0]);
      const float2 f1 = __bfloat1622float2(p1[0]);
      const float2 f0 = __bfloat1622float2(p0[0]);
      const nv_bfloat16 c0 = conv1(f3.x, f2.x, f1.x, f0.x, wf0);
      const nv_bfloat16 c1 = conv1(f3.y, f2.y, f1.y, f0.y, wf1);
      if constexpr (HAS_RESIDUAL) {
        const float2 ra = __bfloat1622float2(rp[0]);
        yp[0] = __floats2bfloat162_rn(ra.x + __bfloat162float(c0), ra.y + __bfloat162float(c1));
      } else {
        nv_bfloat16* y0 = reinterpret_cast<nv_bfloat16*>(&yp[0]);
        y0[0] = c0;
        y0[1] = c1;
      }
    }
    {
      const float2 f3 = __bfloat1622float2(p3[1]);
      const float2 f2 = __bfloat1622float2(p2[1]);
      const float2 f1 = __bfloat1622float2(p1[1]);
      const float2 f0 = __bfloat1622float2(p0[1]);
      const nv_bfloat16 c2 = conv1(f3.x, f2.x, f1.x, f0.x, wf2);
      const nv_bfloat16 c3 = conv1(f3.y, f2.y, f1.y, f0.y, wf3);
      if constexpr (HAS_RESIDUAL) {
        const float2 rb = __bfloat1622float2(rp[1]);
        yp[1] = __floats2bfloat162_rn(rb.x + __bfloat162float(c2), rb.y + __bfloat162float(c3));
      } else {
        nv_bfloat16* y1 = reinterpret_cast<nv_bfloat16*>(&yp[1]);
        y1[0] = c2;
        y1[1] = c3;
      }
    }
    out_u2[off_u2] = yv;

    w3 = w2;
    w2 = w1;
    w1 = w0;
  }

  if (out_hist != nullptr) {
    if (update_hist) {
      if (t_end == M) {
        uint2* h_u2 = reinterpret_cast<uint2*>(out_hist);
        h_u2[0 * D_U2 + col4] = w3;
        h_u2[1 * D_U2 + col4] = w2;
        h_u2[2 * D_U2 + col4] = w1;
      }
    } else if (blockIdx.y == 0) {
      uint2* h_u2 = reinterpret_cast<uint2*>(out_hist);
      h_u2[0 * D_U2 + col4] = load_hist_u2(0);
      h_u2[1 * D_U2 + col4] = load_hist_u2(1);
      h_u2[2 * D_U2 + col4] = load_hist_u2(2);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 6. Native Activation Quantizers (NVFP4, INT8 g=32, FP8 E4M3 g=32)
//    Support K = 2304 (x) and K = 1152 (mixed-quant mid).
// ============================================================================

// 6A. BF16 [M, K] -> NVFP4 xq [M, K/8] u32 + xs [M, K/16] u8 + x_inv_g [M] f32
//     Per-row safe dynamic global scale g_row guarantees 0 E4M3 scale overflow/underflow.
//     Grid: dim3(M, 1, 1), Block: dim3(160, 1, 1) (K/16 <= 144 blocks/row).
extern "C" __global__ __launch_bounds__(160, 4) void ink2_quant_bf16_to_nvfp4_cuda(
    const nv_bfloat16* __restrict__ x,
    unsigned int* __restrict__ xq,
    unsigned char* __restrict__ xs,
    float* __restrict__ x_inv_g,
    int M,
    int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= M) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int num_blk = K >> 4; // 144 for K=2304, 72 for K=1152

  __shared__ float s_wmax[5];

  float v[16];
  float b_amax = 0.0f;
  if (tid < num_blk) {
    const uint4* xp = reinterpret_cast<const uint4*>(x) +
        (static_cast<size_t>(row) * num_blk + tid) * 2;
    const uint4 r0 = xp[0];
    const uint4 r1 = xp[1];
    const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&r0);
    const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&r1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f0 = __bfloat1622float2(p0[i]);
      const float2 f1 = __bfloat1622float2(p1[i]);
      v[2 * i]      = f0.x;
      v[2 * i + 1]  = f0.y;
      v[8 + 2 * i]     = f1.x;
      v[8 + 2 * i + 1] = f1.y;
      b_amax = fmaxf(b_amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
    }
  }

  float wmax = b_amax;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));
  }
  if (lane == 0) s_wmax[warp] = wmax;
  __syncthreads();

  const float row_amax = fmaxf(fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3])), s_wmax[4]);
  const bool valid = (row_amax > 0.0f) && isfinite(row_amax);
  const float g_row = valid ? (2688.0f / row_amax) : 1.0f;
  const float inv_g = valid ? (row_amax * (1.0f / 2688.0f)) : 0.0f;
  if (tid == 0) x_inv_g[row] = inv_g;

  if (tid < num_blk) {
    const unsigned int sf8 = valid ? i2p_f32_to_ue4m3_rn(g_row * b_amax * (1.0f / 6.0f)) : 0u;
    const float sf = i2p_ue4m3_to_f32(sf8);
    const float mul = (sf > 0.0f) ? __fdiv_rn(g_row, sf) : 0.0f;
    const unsigned short h0 = i2p_pack_f32x4_to_e2m1x4(v[0] * mul, v[1] * mul, v[2] * mul, v[3] * mul);
    const unsigned short h1 = i2p_pack_f32x4_to_e2m1x4(v[4] * mul, v[5] * mul, v[6] * mul, v[7] * mul);
    const unsigned short h2 = i2p_pack_f32x4_to_e2m1x4(v[8] * mul, v[9] * mul, v[10] * mul, v[11] * mul);
    const unsigned short h3 = i2p_pack_f32x4_to_e2m1x4(v[12] * mul, v[13] * mul, v[14] * mul, v[15] * mul);
    const size_t idx = static_cast<size_t>(row) * num_blk + tid;
    reinterpret_cast<uint2*>(xq)[idx] = make_uint2(
        static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16),
        static_cast<unsigned int>(h2) | (static_cast<unsigned int>(h3) << 16));
    xs[idx] = static_cast<unsigned char>(sf8);
  }
}

// 6B. BF16 [M, K] -> Per-32 INT8 xq [M, K] s8 + x_sc [M, K/32] f32 + optional x_sum [M, K/32] f32
//     Zero-SMEM quad-shuffle (4 threads = 1 group of 32 elements, 64 groups/CTA).
//     Grid: dim3((M * (K / 32) + 63) / 64, 1, 1), Block: dim3(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void ink2_quant_bf16_to_i8_g32_cuda(
    const nv_bfloat16* __restrict__ x,
    signed char* __restrict__ xq,
    float* __restrict__ x_sc,
    float* __restrict__ x_sum,
    int M,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int grp = static_cast<int>(blockIdx.x) * 64 + (tid >> 2);
  const int t = tid & 3;
  const int total_grp = M * (K >> 5);
  if (grp >= total_grp) return;

  const uint4 raw = reinterpret_cast<const uint4*>(x)[static_cast<size_t>(grp) * 4 + t];
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float am = 0.0f, sm = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p[i]);
    v[2 * i]     = f.x;
    v[2 * i + 1] = f.y;
    am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
    sm += f.x + f.y;
  }
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  if (x_sum != nullptr) {
    sm += __shfl_xor_sync(0xffffffffu, sm, 1);
    sm += __shfl_xor_sync(0xffffffffu, sm, 2);
  }
  const bool valid = (am > 0.0f) && isfinite(am);
  const float inv = valid ? (127.0f / am) : 0.0f;
  unsigned int w0 = 0u, w1 = 0u;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int q0 = valid ? __float2int_rn(v[i] * inv) : 0;
    int q1 = valid ? __float2int_rn(v[4 + i] * inv) : 0;
    q0 = max(-127, min(127, q0));
    q1 = max(-127, min(127, q1));
    w0 |= (static_cast<unsigned int>(q0) & 0xFFu) << (i * 8);
    w1 |= (static_cast<unsigned int>(q1) & 0xFFu) << (i * 8);
  }
  reinterpret_cast<uint2*>(xq)[static_cast<size_t>(grp) * 4 + t] = make_uint2(w0, w1);
  if (t == 0) {
    x_sc[grp] = valid ? (am * (1.0f / 127.0f)) : 0.0f;
    if (x_sum != nullptr) x_sum[grp] = valid ? sm : 0.0f;
  }
}

// 6C. BF16 [M, K] -> Per-32 FP8 E4M3FN xq [M, K] u8 + x_sc [M, K/32] f32
//     Zero-SMEM quad-shuffle (4 threads = 1 group of 32 elements, 64 groups/CTA).
//     Grid: dim3((M * (K / 32) + 63) / 64, 1, 1), Block: dim3(256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 4) void ink2_quant_bf16_to_fp8_g32_cuda(
    const nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ xq,
    float* __restrict__ x_sc,
    int M,
    int K) {
  const int tid = static_cast<int>(threadIdx.x);
  const int grp = static_cast<int>(blockIdx.x) * 64 + (tid >> 2);
  const int t = tid & 3;
  const int total_grp = M * (K >> 5);
  if (grp >= total_grp) return;

  const uint4 raw = reinterpret_cast<const uint4*>(x)[static_cast<size_t>(grp) * 4 + t];
  const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
  float v[8];
  float am = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(p[i]);
    v[2 * i]     = f.x;
    v[2 * i + 1] = f.y;
    am = fmaxf(am, fmaxf(fabsf(f.x), fabsf(f.y)));
  }
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
  am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
  const bool valid = (am > 0.0f) && isfinite(am);
  const float inv = valid ? (448.0f / am) : 0.0f;
  const unsigned short h0 = i2p_pack_f32x2_to_e4m3x2(v[0] * inv, v[1] * inv);
  const unsigned short h1 = i2p_pack_f32x2_to_e4m3x2(v[2] * inv, v[3] * inv);
  const unsigned short h2 = i2p_pack_f32x2_to_e4m3x2(v[4] * inv, v[5] * inv);
  const unsigned short h3 = i2p_pack_f32x2_to_e4m3x2(v[6] * inv, v[7] * inv);
  reinterpret_cast<uint2*>(xq)[static_cast<size_t>(grp) * 4 + t] = make_uint2(
      static_cast<unsigned int>(h0) | (static_cast<unsigned int>(h1) << 16),
      static_cast<unsigned int>(h2) | (static_cast<unsigned int>(h3) << 16));
  if (t == 0) {
    x_sc[grp] = valid ? (am * (1.0f / 448.0f)) : 0.0f;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 7A. Blackwell Native sm_120a/sm_121a FP4xFP4 Persistent Gate+Up + Fused SiTU
//     Direct row-major NVFP4 weights (ZERO repacking!), 4-stage 1-barrier
//     cp.async.cg/ca pipeline, persistent N-block-major CTA loop (all tiles of
//     an expert share the same gu_w slice in L2!) with next-unit staging
//     overlapped under epilogue, coalesced SMEM uint4/u32 mid stores.
//     Hot:  BM=128, PN_OUT=64 (128 B-rows), 8 warps (256 thr), 41.5 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  PN_OUT=64 (128 B-rows), 4 warps (128 thr), 23.9 KB SMEM (4 CTAs/SM).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int BM, bool INTERLEAVED, bool IS_COLD, bool FUSE_NVFP4_OUT>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_fp4_gate_up_situ_cuda(
    const unsigned int* __restrict__ gu_w,
    const unsigned char* __restrict__ gu_scales,
    const float* __restrict__ gu_outer_scale,
    const unsigned int* __restrict__ xq,
    const unsigned char* __restrict__ xs,
    const float* __restrict__ x_inv_g,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    unsigned int* __restrict__ mid_q,
    unsigned char* __restrict__ mid_s,
    nv_bfloat16* __restrict__ mid_bf16) {
#if I2P_HAS_SM120_FP4_MMA
  constexpr int I = 1152;
  constexpr int N2 = 2304;
  constexpr int N_BLOCKS = 18; // 1152 / 64
  constexpr int K_STEPS = 36;  // 2304 / 64
  constexpr int PSTAGES = 4;
  constexpr int N_WARPS = (BM == 128) ? 8 : 4;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;

  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int tile_cnt = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  const int total_units = tile_cnt * N_BLOCKS;
  if (tile_cnt <= 0 || static_cast<int>(blockIdx.x) >= total_units) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0; // 0..1 for 128, 0 for 32
  const int wn = warp & 3;                      // 0..3 (16 gate + 16 up cols/warp)
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp4GuStage {
    alignas(16) uint4 a[BM][2];
    alignas(16) uint4 b[128][2]; // 0..63 = gate, 64..127 = up
    alignas(16) unsigned int sa[BM];
    alignas(16) unsigned int sb[128]; // 0..63 = gate, 64..127 = up
  };
  union Fp4GuEpi {
    struct {
      alignas(16) uint2 codes[BM][4];
      alignas(16) unsigned char scales[BM][4];
    } fp4;
    alignas(16) nv_bfloat16 bf16[N_WARPS][8][16];
  };
  __shared__ alignas(128) Fp4GuStage st[PSTAGES];
  __shared__ alignas(16) Fp4GuEpi epi;
  __shared__ float s_inv_g[2][BM];

  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(gu_scales);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const unsigned int* xs_u32 = reinterpret_cast<const unsigned int*>(xs);

  const int arow = tid >> 1;
  const int ahalf = tid & 1;
  const int acs = ahalf ^ ((arow >> 2) & 1);
  const int br = tid >> 1;
  const int bc = tid & 1;
  const int bcs = bc ^ ((br >> 2) & 1);

  int u_nblock = 0, u_begin = 0, u_cnt = 0;
  float u_outer_s = 1.0f;
  bool a_valid = false;
  const uint4* a_src = xq_u4;
  const unsigned int* sa_src = xs_u32;
  const uint4* b_src = w_u4;
  const uint4* bu_src = w_u4;
  const unsigned int* sb_src = ws_u32;

  auto load_stage = [&](int s_idx, int step) {
    Fp4GuStage& p = st[s_idx];
    if constexpr (BM == 128) {
      i2p_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
      if (!ahalf) i2p_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      if (tid < 128) ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    } else {
      if (tid < 64) {
        i2p_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
        if (!ahalf) i2p_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      }
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      ptx_cp_async16_cg(&p.b[br + 64][bcs], bu_src + step * 2);
      ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    }
  };

  auto stage_unit = [&](int unit, int buf) {
    const int n_block = unit / tile_cnt;
    const int local_tile = unit - n_block * tile_cnt;
    const int tile_idx = base_tile + local_tile;
    const int expert = __ldg(tile_expert + tile_idx);
    u_nblock = n_block;
    u_begin = __ldg(tile_begin + tile_idx);
    u_cnt = __ldg(tile_end + tile_idx) - u_begin;
    u_outer_s = gu_outer_scale ? __ldg(gu_outer_scale + expert) : 1.0f;
    const int col0 = n_block * 64;

    if (BM == 128 || tid < 64) {
      a_valid = (arow < u_cnt);
      const int tok = a_valid ? (__ldg(sorted_pairs + u_begin + arow) >> 3) : 0;
      a_src = xq_u4 + static_cast<size_t>(tok) * 72 + ahalf;
      sa_src = xs_u32 + static_cast<size_t>(tok) * 36;
      if (!ahalf) s_inv_g[buf][arow] = a_valid ? __ldg(x_inv_g + tok) : 0.0f;
    }

    const size_t exp_base = static_cast<size_t>(expert) * N2;
    auto row_idx_of = [&](int r, bool is_up) -> size_t {
      return exp_base + (INTERLEAVED ? (2 * (col0 + r) + (is_up ? 1 : 0))
                                     : ((is_up ? I : 0) + col0 + r));
    };
    if constexpr (BM == 128) {
      b_src = w_u4 + row_idx_of(br & 63, br >= 64) * 72 + bc;
      if (tid < 128) sb_src = ws_u32 + row_idx_of(tid & 63, tid >= 64) * 36;
    } else {
      b_src = w_u4 + row_idx_of(br, false) * 72 + bc;
      bu_src = w_u4 + row_idx_of(br, true) * 72 + bc;
      sb_src = ws_u32 + row_idx_of(tid & 63, tid >= 64) * 36;
    }

#pragma unroll
    for (int s = 0; s < PSTAGES - 1; ++s) {
      load_stage(s, s);
      ptx_cp_commit();
    }
  };
)cuda"
R"cuda(
  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_g = wn * 16 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_row_u = lb_row_g + 64;
  const int lb_cb = ((lane >> 3) & 1) ^ ((lb_row_g >> 2) & 1);
  const int c_sc = wn * 16 + g;

  stage_unit(static_cast<int>(blockIdx.x), 0);

  for (int unit = static_cast<int>(blockIdx.x), cur_buf = 0;
       unit < total_units;
       unit += static_cast<int>(gridDim.x), cur_buf ^= 1) {
    const int n_block = u_nblock;
    const int begin = u_begin;
    const int cnt = u_cnt;
    const float outer_s = u_outer_s;
    const int col0 = n_block * 64;

    float acc_g[M_ITERS][2][4];
    float acc_u[M_ITERS][2][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        acc_g[mi][j][0] = acc_g[mi][j][1] = acc_g[mi][j][2] = acc_g[mi][j][3] = 0.0f;
        acc_u[mi][j][0] = acc_u[mi][j][1] = acc_u[mi][j][2] = acc_u[mi][j][3] = 0.0f;
      }
    }

#pragma unroll 1
    for (int step = 0; step < K_STEPS; ++step) {
      ptx_cp_wait<PSTAGES - 2>();
      __syncthreads();
      if (step + PSTAGES - 1 < K_STEPS) {
        load_stage((step + PSTAGES - 1) % PSTAGES, step + PSTAGES - 1);
      }
      ptx_cp_commit();

      const Fp4GuStage& p = st[step % PSTAGES];
      unsigned int bg0, bg1, bg2, bg3, bu0, bu1, bu2, bu3;
      ptx_ldmatrix_x4(bg0, bg1, bg2, bg3, &p.b[lb_row_g][lb_cb]);
      ptx_ldmatrix_x4(bu0, bu1, bu2, bu3, &p.b[lb_row_u][lb_cb]);
      const unsigned int sbg0 = p.sb[c_sc];
      const unsigned int sbg1 = p.sb[c_sc + 8];
      const unsigned int sbu0 = p.sb[64 + c_sc];
      const unsigned int sbu1 = p.sb[64 + c_sc + 8];

#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
        const int ra = r0 + la_row_off;
        unsigned int a[4];
        ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_chk ^ ((ra >> 2) & 1)]);
        const unsigned int sa = p.sa[r0 + g + (t & 1) * 8];
        i2p_mma_fp4(acc_g[mi][0], a, bg0, bg1, sa, sbg0);
        i2p_mma_fp4(acc_g[mi][1], a, bg2, bg3, sa, sbg1);
        i2p_mma_fp4(acc_u[mi][0], a, bu0, bu1, sa, sbu0);
        i2p_mma_fp4(acc_u[mi][1], a, bu2, bu3, sa, sbu1);
      }
    }

    ptx_cp_wait<0>();
    __syncthreads();
    const int nxt_unit = unit + static_cast<int>(gridDim.x);
    if (nxt_unit < total_units) stage_unit(nxt_unit, cur_buf ^ 1);

    // Fused SiTU(4, 25) epilogue -> coalesced SMEM uint4/u32 NVFP4 OR uint4 BF16
    if constexpr (FUSE_NVFP4_OUT) {
#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r_loc = r0 + g + h * 8;
          const float sc_row = (r_loc < cnt) ? (outer_s * s_inv_g[cur_buf][r_loc]) : 0.0f;
          const int d0 = h * 2;
          const int d1 = d0 + 1;
          const float v0 = i2p_situ_f32(acc_g[mi][0][d0] * sc_row, acc_u[mi][0][d0] * sc_row);
          const float v1 = i2p_situ_f32(acc_g[mi][0][d1] * sc_row, acc_u[mi][0][d1] * sc_row);
          const float v2 = i2p_situ_f32(acc_g[mi][1][d0] * sc_row, acc_u[mi][1][d0] * sc_row);
          const float v3 = i2p_situ_f32(acc_g[mi][1][d1] * sc_row, acc_u[mi][1][d1] * sc_row);
          float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          const unsigned int sf8 = i2p_f32_to_ue4m3_rn(am * (1.0f / 6.0f));
          const float sf = i2p_ue4m3_to_f32(sf8);
          const float inv_sf = (sf > 0.0f) ? __fdiv_rn(1.0f, sf) : 0.0f;
          const unsigned short pk = i2p_pack_f32x4_to_e2m1x4(
              v0 * inv_sf, v1 * inv_sf, v2 * inv_sf, v3 * inv_sf);
          unsigned int lo = static_cast<unsigned int>(pk & 0xFFu) << (8 * t);
          unsigned int hi = static_cast<unsigned int>((pk >> 8) & 0xFFu) << (8 * t);
          lo |= __shfl_xor_sync(0xffffffffu, lo, 1);
          lo |= __shfl_xor_sync(0xffffffffu, lo, 2);
          hi |= __shfl_xor_sync(0xffffffffu, hi, 1);
          hi |= __shfl_xor_sync(0xffffffffu, hi, 2);
          if (t == 0 && r_loc < cnt) {
            epi.fp4.codes[r_loc][wn] = make_uint2(lo, hi);
            epi.fp4.scales[r_loc][wn] = static_cast<unsigned char>(sf8);
          }
        }
      }
      __syncthreads();
      if (BM == 128 || tid < 64) {
        const int r = tid >> 1;
        const int part = tid & 1;
        if (r < cnt) {
          ptx_st_cs_u4(
              reinterpret_cast<uint4*>(mid_q) + static_cast<size_t>(begin + r) * 36 + n_block * 2 + part,
              reinterpret_cast<const uint4*>(epi.fp4.codes[r])[part]);
          if (part == 0) {
            reinterpret_cast<unsigned int*>(mid_s)[static_cast<size_t>(begin + r) * 18 + n_block] =
                *reinterpret_cast<const unsigned int*>(epi.fp4.scales[r]);
          }
        }
      }
    } else {
      const int w_col0 = col0 + wn * 16;
#pragma unroll
      for (int mi = 0; mi < M_ITERS; ++mi) {
        const int r0 = wm * 64 + mi * 16;
        if (r0 >= cnt) break;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          const int r_loc = r0 + g + h * 8;
          const float sc_row = (r_loc < cnt) ? (outer_s * s_inv_g[cur_buf][r_loc]) : 0.0f;
          const int d0 = h * 2;
          const int d1 = d0 + 1;
          const float v0 = i2p_situ_f32(acc_g[mi][0][d0] * sc_row, acc_u[mi][0][d0] * sc_row);
          const float v1 = i2p_situ_f32(acc_g[mi][0][d1] * sc_row, acc_u[mi][0][d1] * sc_row);
          const float v2 = i2p_situ_f32(acc_g[mi][1][d0] * sc_row, acc_u[mi][1][d0] * sc_row);
          const float v3 = i2p_situ_f32(acc_g[mi][1][d1] * sc_row, acc_u[mi][1][d1] * sc_row);
          *reinterpret_cast<__nv_bfloat162*>(&epi.bf16[warp][g][t * 2]) = __floats2bfloat162_rn(v0, v1);
          *reinterpret_cast<__nv_bfloat162*>(&epi.bf16[warp][g][8 + t * 2]) = __floats2bfloat162_rn(v2, v3);
          __syncwarp();
          if (lane < 16) {
            const int r_in = lane >> 1;
            const int part = lane & 1;
            const int r_w = r0 + h * 8 + r_in;
            if (r_w < cnt) {
              ptx_st_cs_u4(
                  reinterpret_cast<uint4*>(mid_bf16 + static_cast<size_t>(begin + r_w) * I + w_col0) + part,
                  reinterpret_cast<const uint4*>(epi.bf16[warp][r_in])[part]);
            }
          }
          __syncwarp();
        }
      }
    }
  }
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 7B. Blackwell Native sm_120a/sm_121a FP4xFP4 2D-Grid Down Projection
//     Reads mid_q[P, 144] u32 + mid_s[P, 72] u8 directly (optional mid_inv_g
//     folded into per-row scale when mid came from BF16 quantizer).
//     Non-persistent 2D grid dim3(18, max_tiles) keeps all 18 N-blocks of a
//     tile co-resident in L2 for 18x mid_q reuse!
//     4-stage 1-barrier cp.async.cg/ca + SMEM-unioned coalesced 16B st.cs.v4
//     BF16 writes to down_out[sorted_idx, 2304].
//     Hot:  BM=128, PN=128, 8 warps (256 thr), 36.0 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  PN=128, 4 warps (128 thr), 22.5 KB SMEM (4 CTAs/SM).
//     Grid: dim3(18, max_tiles, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_fp4_down_cuda(
    const unsigned int* __restrict__ dn_w,
    const unsigned char* __restrict__ dn_scales,
    const unsigned int* __restrict__ mid_q,
    const unsigned char* __restrict__ mid_s,
    const float* __restrict__ mid_inv_g,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out) {
#if I2P_HAS_SM120_FP4_MMA
  constexpr int N = 2304;
  constexpr int K_STEPS = 18;  // 1152 / 64
  constexpr int PSTAGES = 4;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;
  constexpr int BLOCK_SZ = (BM == 128) ? 256 : 128;

  const int n_block = static_cast<int>(blockIdx.x);
  const int local_tile = static_cast<int>(blockIdx.y);
  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int n_tiles = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  if (local_tile >= n_tiles) return;

  const int tile_idx = base_tile + local_tile;
  const int expert = __ldg(tile_expert + tile_idx);
  const int begin = __ldg(tile_begin + tile_idx);
  const int cnt = __ldg(tile_end + tile_idx) - begin;
  if (cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0; // 0..1 for 128, 0 for 32
  const int wn = warp & 3;                      // 0..3 (32 cols/warp)
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp4DnStage {
    alignas(16) uint4 a[BM][2];
    alignas(16) uint4 b[128][2];
    alignas(16) unsigned int sa[BM];
    alignas(16) unsigned int sb[128];
  };
  union Fp4DnShared {
    Fp4DnStage st[PSTAGES];
    alignas(16) uint4 s_out[BM][16];
  };
  __shared__ alignas(128) Fp4DnShared sh;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(dn_w);
  const unsigned int* ws_u32 = reinterpret_cast<const unsigned int*>(dn_scales);
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const unsigned int* ms_u32 = reinterpret_cast<const unsigned int*>(mid_s);

  const int arow = tid >> 1;
  const int ahalf = tid & 1;
  const int acs = ahalf ^ ((arow >> 2) & 1);
  const int br = tid >> 1;
  const int bc = tid & 1;
  const int bcs = bc ^ ((br >> 2) & 1);

  const int col0 = n_block * 128;
  bool a_valid = false;
  const uint4* a_src = mq_u4;
  const unsigned int* sa_src = ms_u32;
  if (BM == 128 || tid < 64) {
    a_valid = (arow < cnt);
    const size_t srow = a_valid ? static_cast<size_t>(begin + arow) : 0u;
    a_src = mq_u4 + srow * 36 + ahalf;
    sa_src = ms_u32 + srow * 18;
  }

  const size_t exp_base = static_cast<size_t>(expert) * N + col0;
  const uint4* b_src = w_u4 + (exp_base + br) * 36 + bc;
  [[maybe_unused]] const uint4* b1_src = (BM == 32) ? (w_u4 + (exp_base + br + 64) * 36 + bc) : w_u4;
  const unsigned int* sb_src = (BM == 32 || tid < 128) ? (ws_u32 + (exp_base + tid) * 18) : ws_u32;

  auto load_stage = [&](int s_idx, int step) {
    Fp4DnStage& p = sh.st[s_idx];
    if constexpr (BM == 128) {
      i2p_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
      if (!ahalf) i2p_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      if (tid < 128) ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    } else {
      if (tid < 64) {
        i2p_cp_async16_ca_zfill(&p.a[arow][acs], a_src + step * 2, a_valid);
        if (!ahalf) i2p_cp_async4_ca_zfill(&p.sa[arow], sa_src + step, a_valid);
      }
      ptx_cp_async16_cg(&p.b[br][bcs], b_src + step * 2);
      ptx_cp_async16_cg(&p.b[br + 64][bcs], b1_src + step * 2);
      ptx_cp_async4_ca(&p.sb[tid], sb_src + step);
    }
  };

#pragma unroll
  for (int s = 0; s < PSTAGES - 1; ++s) {
    load_stage(s, s);
    ptx_cp_commit();
  }

  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_chk = (lane >> 3) & 1;
  const int lb_cb0 = lb_chk ^ ((lb_row_base >> 2) & 1);
  const int c_sc0 = wn * 32 + g;

  float acc[M_ITERS][4][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
    }
  }

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    ptx_cp_wait<PSTAGES - 2>();
    __syncthreads();
    if (step + PSTAGES - 1 < K_STEPS) {
      load_stage((step + PSTAGES - 1) % PSTAGES, step + PSTAGES - 1);
    }
    ptx_cp_commit();

    const Fp4DnStage& p = sh.st[step % PSTAGES];
    unsigned int b0, b1, b2, b3, b4, b5, b6, b7;
    ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[lb_row_base][lb_cb0]);
    ptx_ldmatrix_x4(b4, b5, b6, b7, &p.b[lb_row_base + 16][lb_cb0]);
    const unsigned int sb0 = p.sb[c_sc0];
    const unsigned int sb1 = p.sb[c_sc0 + 8];
    const unsigned int sb2 = p.sb[c_sc0 + 16];
    const unsigned int sb3 = p.sb[c_sc0 + 24];

#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * 64 + mi * 16;
      if (r0 >= cnt) break;
      const int ra = r0 + la_row_off;
      unsigned int a[4];
      ptx_ldmatrix_x4(a[0], a[1], a[2], a[3], &p.a[ra][la_chk ^ ((ra >> 2) & 1)]);
      const unsigned int sa = p.sa[r0 + g + (t & 1) * 8];
      i2p_mma_fp4(acc[mi][0], a, b0, b1, sa, sb0);
      i2p_mma_fp4(acc[mi][1], a, b2, b3, sa, sb1);
      i2p_mma_fp4(acc[mi][2], a, b4, b5, sa, sb2);
      i2p_mma_fp4(acc[mi][3], a, b6, b7, sa, sb3);
    }
  }

  ptx_cp_wait<0>();
  __syncthreads();

  // SMEM-staged bank-conflict-free BF16 transpose -> coalesced 16B st.cs.v4 to down_out
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = wm * 64 + mi * 16;
    if (r0 >= cnt) break;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = r0 + g + h * 8;
      if (r < cnt) {
        const float sc = mid_inv_g ? __ldg(mid_inv_g + begin + r) : 1.0f;
        const int d0 = h * 2;
        const int d1 = d0 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c_u4 = (wn * 4 + j) ^ (r & 7);
          reinterpret_cast<__nv_bfloat162*>(&sh.s_out[r][c_u4])[t] =
              __floats2bfloat162_rn(acc[mi][j][d0] * sc, acc[mi][j][d1] * sc);
        }
      }
    }
  }
  __syncthreads();

  const int total_u4 = cnt * 16;
  uint4* dn_u4 = reinterpret_cast<uint4*>(down_out) +
      static_cast<size_t>(begin) * 288 + n_block * 16;
  for (int idx = tid; idx < total_u4; idx += BLOCK_SZ) {
    const int r = idx >> 4;
    const int c = idx & 15;
    ptx_st_cs_u4(dn_u4 + static_cast<size_t>(r) * 288 + c,
                 sh.s_out[r][c ^ (r & 7)]);
  }
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 8A. INT8-TC (m16n8k32.s8) Persistent Gate+Up + Fused SiTU(4,25) (SymQ8/AffineQ8)
//     MODE=1 (SymQ8, g=32), MODE=2 (AffineQ8, g=32).
//     FUSE_OUT_MODE: 0=BF16 mid, 1=per-32 INT8 mid_q + mid_sc (+ optional mid_sum).
//     Hot:  BM=128, 8 warps (256 thr, 4x2 warp layout), 36-40 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  4 warps (128 thr, 2x2 warp layout), 22.5-25 KB SMEM (4 CTAs/SM).
//     Persistent N-block-major CTA loop + 2-stage 1-barrier cp.async + next-unit overlap!
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int MODE, int BM, bool INTERLEAVED, bool IS_COLD, int FUSE_OUT_MODE>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_i8_gate_up_situ_cuda(
    const unsigned int* __restrict__ gu_w,
    const unsigned short* __restrict__ gu_scales,
    const unsigned short* __restrict__ gu_biases,
    const float* __restrict__ gu_outer_scale,
    const signed char* __restrict__ xq,
    const float* __restrict__ x_sc,
    const float* __restrict__ x_sum,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    signed char* __restrict__ mid_q,
    float* __restrict__ mid_sc,
    float* __restrict__ mid_sum,
    nv_bfloat16* __restrict__ mid_bf16,
    int sb_bf16) {
  constexpr int I = 1152;
  constexpr int N2 = 2304;
  constexpr int N_BLOCKS = 18; // 1152 / 64
  constexpr int K_STEPS = 36;  // 2304 / 64
  constexpr int M_ITERS = (BM == 128) ? 2 : 1;
  constexpr int ROWS_PER_WM = (BM == 128) ? 32 : 16;

  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int tile_cnt = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  const int total_units = tile_cnt * N_BLOCKS;
  if (tile_cnt <= 0 || static_cast<int>(blockIdx.x) >= total_units) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1; // 0..3 for 128, 0..1 for 32
  const int wn = warp & 1;  // 0..1 (32 gate + 32 up cols = 1 group of 32!)
  const int g = lane >> 2;
  const int t = lane & 3;

  struct I8GuStage {
    alignas(16) uint4 a[BM][4];
    alignas(16) uint4 b[128][4]; // 0..63 = gate, 64..127 = up
    alignas(8) float sa[BM][2];
    alignas(8) float sb[128][2];
    alignas(8) float suma[MODE == 2 ? BM : 1][2];
    alignas(8) float biasb[MODE == 2 ? 128 : 1][2];
  };
  __shared__ alignas(128) I8GuStage st[2];
  __shared__ int s_meta[2][8]; // [buf]: {begin, cnt, col0, __float_as_int(outer_s), unit, ...} (pow2 stride)
  __shared__ int s_loop[4];    // {base_tile, total_units, tile_cnt, 0}
  if (tid == 0) {
    s_loop[0] = base_tile;
    s_loop[1] = total_units;
    s_loop[2] = tile_cnt;
    s_meta[0][4] = static_cast<int>(blockIdx.x);
  }
  __syncthreads();

  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const float2* xsc_f2 = reinterpret_cast<const float2*>(x_sc);
  const float2* xsm_f2 = reinterpret_cast<const float2*>(x_sum);
  const unsigned int* wsc_u32 = reinterpret_cast<const unsigned int*>(gu_scales);
  const unsigned int* wbi_u32 = reinterpret_cast<const unsigned int*>(gu_biases);

  auto swiz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  bool a_valid = false;
  bool sa_valid = false;
  const uint4* a_src = xq_u4;
  const uint4* b_src = w_u4;
  const uint4* bu_src = w_u4;
  const void* sc_src = nullptr;
  const void* aux_src = nullptr;
  const unsigned int* wsc_cold_src = wsc_u32;
  const unsigned int* wbi_cold_src = wbi_u32;

  auto load_stage = [&](int s_idx, int step) {
    I8GuStage& p = st[s_idx];
    const int lt = static_cast<int>(threadIdx.x);
    if constexpr (BM == 128) {
      const int r = lt >> 1;
      const int c0 = (lt & 1) * 2;
      const int cs0 = swiz(r, c0);
      const int cs1 = swiz(r, c0 + 1);
      i2p_cp_async16_ca_zfill(&p.a[r][cs0], a_src + step * 4, a_valid);
      i2p_cp_async16_ca_zfill(&p.a[r][cs1], a_src + step * 4 + 1, a_valid);
      ptx_cp_async16_cg(&p.b[r][cs0], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[r][cs1], b_src + step * 4 + 1);
      ptx_cp_commit();
      if (!(lt & 1)) {
        if (a_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[r][0] = sc.x;
          p.sa[r][1] = sc.y;
          if constexpr (MODE == 2) {
            const float2 sm = __ldg(static_cast<const float2*>(aux_src) + step);
            p.suma[r][0] = sm.x;
            p.suma[r][1] = sm.y;
          }
        } else {
          p.sa[r][0] = p.sa[r][1] = 0.0f;
          if constexpr (MODE == 2) p.suma[r][0] = p.suma[r][1] = 0.0f;
        }
      } else {
        const unsigned int sc2 = __ldg(static_cast<const unsigned int*>(sc_src) + step);
        const float s0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2), sb_bf16);
        const float s1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2 >> 16), sb_bf16);
        p.sb[r][0] = s0;
        p.sb[r][1] = s1;
        if constexpr (MODE == 2) {
          const unsigned int bi2 = __ldg(static_cast<const unsigned int*>(aux_src) + step);
          p.biasb[r][0] = fmaf(128.0f, s0, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2), sb_bf16));
          p.biasb[r][1] = fmaf(128.0f, s1, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2 >> 16), sb_bf16));
        }
      }
    } else {
      const int ar = lt >> 2;
      const int ac = lt & 3;
      const int br = lt >> 1;
      const int bc0 = (lt & 1) * 2;
      i2p_cp_async16_ca_zfill(&p.a[ar][swiz(ar, ac)], a_src + step * 4, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0)], bu_src + step * 4);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0 + 1)], bu_src + step * 4 + 1);
      ptx_cp_commit();
      if (lt < 32) {
        if (sa_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[lt][0] = sc.x;
          p.sa[lt][1] = sc.y;
          if constexpr (MODE == 2) {
            const float2 sm = __ldg(static_cast<const float2*>(aux_src) + step);
            p.suma[lt][0] = sm.x;
            p.suma[lt][1] = sm.y;
          }
        } else {
          p.sa[lt][0] = p.sa[lt][1] = 0.0f;
          if constexpr (MODE == 2) p.suma[lt][0] = p.suma[lt][1] = 0.0f;
        }
      }
      {
        const unsigned int sc2 = __ldg(wsc_cold_src + step);
        const float s0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2), sb_bf16);
        const float s1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2 >> 16), sb_bf16);
        p.sb[lt][0] = s0;
        p.sb[lt][1] = s1;
        if constexpr (MODE == 2) {
          const unsigned int bi2 = __ldg(wbi_cold_src + step);
          p.biasb[lt][0] = fmaf(128.0f, s0, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2), sb_bf16));
          p.biasb[lt][1] = fmaf(128.0f, s1, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2 >> 16), sb_bf16));
        }
      }
    }
  };

  auto stage_unit = [&](int unit, int buf) {
    const int lt = static_cast<int>(threadIdx.x);
    const int n_tiles = s_loop[2];
    const int n_block = unit / n_tiles;
    const int local_tile = unit - n_block * n_tiles;
    const int tile_idx = s_loop[0] + local_tile;
    const int expert = __ldg(tile_expert + tile_idx);
    const int begin = __ldg(tile_begin + tile_idx);
    const int cnt = __ldg(tile_end + tile_idx) - begin;
    const int col0 = n_block * 64;
    if (lt == 0) {
      const float os = gu_outer_scale ? __ldg(gu_outer_scale + expert) : 1.0f;
      s_meta[buf][0] = begin;
      s_meta[buf][1] = cnt;
      s_meta[buf][2] = col0;
      s_meta[buf][3] = __float_as_int(os);
    }

    const int ar = (BM == 128) ? (lt >> 1) : (lt >> 2);
    const int ac0 = (BM == 128) ? ((lt & 1) * 2) : (lt & 3);
    a_valid = (ar < cnt);
    const int tok = a_valid ? (__ldg(sorted_pairs + begin + ar) >> 3) : 0;
    a_src = xq_u4 + static_cast<size_t>(tok) * 144 + ac0;
    if constexpr (BM == 128) {
      if (!(lt & 1)) {
        sc_src = xsc_f2 + static_cast<size_t>(tok) * 36;
        if constexpr (MODE == 2) aux_src = xsm_f2 + static_cast<size_t>(tok) * 36;
      }
    } else if (lt < 32) {
      sa_valid = (lt < cnt);
      const int tok_s = sa_valid ? (__ldg(sorted_pairs + begin + lt) >> 3) : 0;
      sc_src = xsc_f2 + static_cast<size_t>(tok_s) * 36;
      if constexpr (MODE == 2) aux_src = xsm_f2 + static_cast<size_t>(tok_s) * 36;
    }

    const size_t exp_base = static_cast<size_t>(expert) * N2;
    auto row_idx_of = [&](int r, bool is_up) -> size_t {
      return exp_base + (INTERLEAVED ? (2 * (col0 + r) + (is_up ? 1 : 0))
                                     : ((is_up ? I : 0) + col0 + r));
    };
    const int br = lt >> 1;
    const int bc0 = (lt & 1) * 2;
    if constexpr (BM == 128) {
      const size_t rb_idx = row_idx_of(br & 63, br >= 64);
      b_src = w_u4 + rb_idx * 144 + bc0;
      if (lt & 1) {
        sc_src = wsc_u32 + rb_idx * 36;
        if constexpr (MODE == 2) aux_src = wbi_u32 + rb_idx * 36;
      }
    } else {
      b_src = w_u4 + row_idx_of(br, false) * 144 + bc0;
      bu_src = w_u4 + row_idx_of(br, true) * 144 + bc0;
      const size_t rs_idx = row_idx_of(lt & 63, lt >= 64);
      wsc_cold_src = wsc_u32 + rs_idx * 36;
      if constexpr (MODE == 2) wbi_cold_src = wbi_u32 + rs_idx * 36;
    }
    load_stage(0, 0);
  };
)cuda"
R"cuda(
  stage_unit(s_meta[0][4], 0);

  for (int cur_buf = 0; ; cur_buf ^= 1) {
    ptx_cp_wait<0>();
    __syncthreads();

    float acc_g[M_ITERS][4][4];
    float acc_u[M_ITERS][4][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc_g[mi][j][0] = acc_g[mi][j][1] = acc_g[mi][j][2] = acc_g[mi][j][3] = 0.0f;
        acc_u[mi][j][0] = acc_u[mi][j][1] = acc_u[mi][j][2] = acc_u[mi][j][3] = 0.0f;
      }
    }

#pragma unroll 1
    for (int step = 0; step < K_STEPS; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < K_STEPS) load_stage(nxt, step + 1);
      const I8GuStage& p = st[cur];
      const int cnt_k = s_meta[cur_buf][1];
      const int la_row_off = (lane & 15);
      const int la_chk = lane >> 4;
      const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
      const int lb_chk = (lane >> 3) & 1;

#pragma unroll 1
      for (int ks = 0; ks < 2; ++ks) {
        const int ku = ks * 2;
        if (wm * ROWS_PER_WM < cnt_k) {
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int rb = lb_row_base + j2 * 16;
            const int cb = swiz(rb, ku + lb_chk);
            const int c0 = wn * 32 + j2 * 16 + t * 2;
            const int c1 = c0 + 8;

            unsigned int b0, b1, b2, b3;
            ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[rb][cb]);
            b0 ^= 0x80808080u; b1 ^= 0x80808080u; b2 ^= 0x80808080u; b3 ^= 0x80808080u;
            const float sg0 = p.sb[c0][ks], sg1 = p.sb[c0 + 1][ks];
            const float sg2 = p.sb[c1][ks], sg3 = p.sb[c1 + 1][ks];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              const int r0 = wm * ROWS_PER_WM + mi * 16;
              if (mi > 0 && r0 >= cnt_k) break;
              const int ra = r0 + la_row_off;
              unsigned int a0, a1, a2, a3;
              ptx_ldmatrix_x4(a0, a1, a2, a3, &p.a[ra][swiz(ra, ku + la_chk)]);
              const float sa0 = p.sa[r0 + g][ks];
              const float sa1 = p.sa[r0 + g + 8][ks];
              int d0, d1, d2, d3;
              i2p_mma_s8_z(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
              acc_g[mi][j2 * 2][0] = fmaf(float(d0), sa0 * sg0, acc_g[mi][j2 * 2][0]);
              acc_g[mi][j2 * 2][1] = fmaf(float(d1), sa0 * sg1, acc_g[mi][j2 * 2][1]);
              acc_g[mi][j2 * 2][2] = fmaf(float(d2), sa1 * sg0, acc_g[mi][j2 * 2][2]);
              acc_g[mi][j2 * 2][3] = fmaf(float(d3), sa1 * sg1, acc_g[mi][j2 * 2][3]);
              i2p_mma_s8_z(a0, a1, a2, a3, b2, b3, d0, d1, d2, d3);
              acc_g[mi][j2 * 2 + 1][0] = fmaf(float(d0), sa0 * sg2, acc_g[mi][j2 * 2 + 1][0]);
              acc_g[mi][j2 * 2 + 1][1] = fmaf(float(d1), sa0 * sg3, acc_g[mi][j2 * 2 + 1][1]);
              acc_g[mi][j2 * 2 + 1][2] = fmaf(float(d2), sa1 * sg2, acc_g[mi][j2 * 2 + 1][2]);
              acc_g[mi][j2 * 2 + 1][3] = fmaf(float(d3), sa1 * sg3, acc_g[mi][j2 * 2 + 1][3]);
              if constexpr (MODE == 2) {
                const float sm0 = p.suma[r0 + g][ks];
                const float sm1 = p.suma[r0 + g + 8][ks];
                acc_g[mi][j2 * 2][0] = fmaf(sm0, p.biasb[c0][ks], acc_g[mi][j2 * 2][0]);
                acc_g[mi][j2 * 2][1] = fmaf(sm0, p.biasb[c0 + 1][ks], acc_g[mi][j2 * 2][1]);
                acc_g[mi][j2 * 2][2] = fmaf(sm1, p.biasb[c0][ks], acc_g[mi][j2 * 2][2]);
                acc_g[mi][j2 * 2][3] = fmaf(sm1, p.biasb[c0 + 1][ks], acc_g[mi][j2 * 2][3]);
                acc_g[mi][j2 * 2 + 1][0] = fmaf(sm0, p.biasb[c1][ks], acc_g[mi][j2 * 2 + 1][0]);
                acc_g[mi][j2 * 2 + 1][1] = fmaf(sm0, p.biasb[c1 + 1][ks], acc_g[mi][j2 * 2 + 1][1]);
                acc_g[mi][j2 * 2 + 1][2] = fmaf(sm1, p.biasb[c1][ks], acc_g[mi][j2 * 2 + 1][2]);
                acc_g[mi][j2 * 2 + 1][3] = fmaf(sm1, p.biasb[c1 + 1][ks], acc_g[mi][j2 * 2 + 1][3]);
              }
            }

            ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[64 + rb][cb]);
            b0 ^= 0x80808080u; b1 ^= 0x80808080u; b2 ^= 0x80808080u; b3 ^= 0x80808080u;
            const float su0 = p.sb[64 + c0][ks], su1 = p.sb[64 + c0 + 1][ks];
            const float su2 = p.sb[64 + c1][ks], su3 = p.sb[64 + c1 + 1][ks];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              const int r0 = wm * ROWS_PER_WM + mi * 16;
              if (mi > 0 && r0 >= cnt_k) break;
              const int ra = r0 + la_row_off;
              unsigned int a0, a1, a2, a3;
              ptx_ldmatrix_x4(a0, a1, a2, a3, &p.a[ra][swiz(ra, ku + la_chk)]);
              const float sa0 = p.sa[r0 + g][ks];
              const float sa1 = p.sa[r0 + g + 8][ks];
              int d0, d1, d2, d3;
              i2p_mma_s8_z(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
              acc_u[mi][j2 * 2][0] = fmaf(float(d0), sa0 * su0, acc_u[mi][j2 * 2][0]);
              acc_u[mi][j2 * 2][1] = fmaf(float(d1), sa0 * su1, acc_u[mi][j2 * 2][1]);
              acc_u[mi][j2 * 2][2] = fmaf(float(d2), sa1 * su0, acc_u[mi][j2 * 2][2]);
              acc_u[mi][j2 * 2][3] = fmaf(float(d3), sa1 * su1, acc_u[mi][j2 * 2][3]);
              i2p_mma_s8_z(a0, a1, a2, a3, b2, b3, d0, d1, d2, d3);
              acc_u[mi][j2 * 2 + 1][0] = fmaf(float(d0), sa0 * su2, acc_u[mi][j2 * 2 + 1][0]);
              acc_u[mi][j2 * 2 + 1][1] = fmaf(float(d1), sa0 * su3, acc_u[mi][j2 * 2 + 1][1]);
              acc_u[mi][j2 * 2 + 1][2] = fmaf(float(d2), sa1 * su2, acc_u[mi][j2 * 2 + 1][2]);
              acc_u[mi][j2 * 2 + 1][3] = fmaf(float(d3), sa1 * su3, acc_u[mi][j2 * 2 + 1][3]);
              if constexpr (MODE == 2) {
                const float sm0 = p.suma[r0 + g][ks];
                const float sm1 = p.suma[r0 + g + 8][ks];
                acc_u[mi][j2 * 2][0] = fmaf(sm0, p.biasb[64 + c0][ks], acc_u[mi][j2 * 2][0]);
                acc_u[mi][j2 * 2][1] = fmaf(sm0, p.biasb[64 + c0 + 1][ks], acc_u[mi][j2 * 2][1]);
                acc_u[mi][j2 * 2][2] = fmaf(sm1, p.biasb[64 + c0][ks], acc_u[mi][j2 * 2][2]);
                acc_u[mi][j2 * 2][3] = fmaf(sm1, p.biasb[64 + c0 + 1][ks], acc_u[mi][j2 * 2][3]);
                acc_u[mi][j2 * 2 + 1][0] = fmaf(sm0, p.biasb[64 + c1][ks], acc_u[mi][j2 * 2 + 1][0]);
                acc_u[mi][j2 * 2 + 1][1] = fmaf(sm0, p.biasb[64 + c1 + 1][ks], acc_u[mi][j2 * 2 + 1][1]);
                acc_u[mi][j2 * 2 + 1][2] = fmaf(sm1, p.biasb[64 + c1][ks], acc_u[mi][j2 * 2 + 1][2]);
                acc_u[mi][j2 * 2 + 1][3] = fmaf(sm1, p.biasb[64 + c1 + 1][ks], acc_u[mi][j2 * 2 + 1][3]);
              }
            }
          }
        }
      }
      if (step + 1 < K_STEPS) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }

    __syncthreads();
    const int nxt_unit = s_meta[cur_buf][4] + static_cast<int>(gridDim.x);
    if (tid == 0) s_meta[cur_buf ^ 1][4] = nxt_unit;
    if (nxt_unit < s_loop[1]) stage_unit(nxt_unit, cur_buf ^ 1);

    const int begin = s_meta[cur_buf][0];
    const int cnt = s_meta[cur_buf][1];
    const int col0 = s_meta[cur_buf][2];
    const float outer_s = __int_as_float(s_meta[cur_buf][3]);
    const unsigned int bl = static_cast<unsigned int>(lane & ~3);

    // Fused SiTU(4,25) epilogue -> per-32 INT8 (FUSE_OUT_MODE=1) OR BF16 (0)
    const int grp_col = (col0 + wn * 32) >> 5;
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * ROWS_PER_WM + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int r_half = 0; r_half < 2; ++r_half) {
        const int r_loc = r0 + g + r_half * 8;
        const int d_lo = r_half * 2;
        const int d_hi = d_lo + 1;
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[2 * j]     = i2p_situ_f32(acc_g[mi][j][d_lo] * outer_s, acc_u[mi][j][d_lo] * outer_s);
          v[2 * j + 1] = i2p_situ_f32(acc_g[mi][j][d_hi] * outer_s, acc_u[mi][j][d_hi] * outer_s);
        }
        if constexpr (FUSE_OUT_MODE == 1) {
          float am = 0.0f, sm = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) { am = fmaxf(am, fabsf(v[i])); sm += v[i]; }
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          if (mid_sum != nullptr) {
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
          }
          const bool valid = (am > 0.0f) && isfinite(am);
          const float inv = valid ? (127.0f / am) : 0.0f;
          auto pack_pair = [&](float x0, float x1) -> unsigned int {
            const int q0 = max(-127, min(127, valid ? __float2int_rn(x0 * inv) : 0));
            const int q1 = max(-127, min(127, valid ? __float2int_rn(x1 * inv) : 0));
            return (static_cast<unsigned int>(q0) & 0xFFu) | ((static_cast<unsigned int>(q1) & 0xFFu) << 8);
          };
          const size_t dst_grp = static_cast<size_t>(begin + r_loc) * 36 + grp_col;
          const unsigned int u0 = pack_pair(v[0], v[1]) | (pack_pair(v[2], v[3]) << 16);
          const unsigned int a0 = __shfl_sync(0xffffffffu, u0, bl + 0);
          const unsigned int a1 = __shfl_sync(0xffffffffu, u0, bl + 1);
          const unsigned int a2 = __shfl_sync(0xffffffffu, u0, bl + 2);
          const unsigned int a3 = __shfl_sync(0xffffffffu, u0, bl + 3);
          if (r_loc < cnt && t == 0) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(mid_q) + dst_grp * 2 + 0,
                make_uint4(
                    (a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16),
                    (a2 & 0xFFFFu) | ((a3 & 0xFFFFu) << 16),
                    (a0 >> 16) | (a1 & 0xFFFF0000u),
                    (a2 >> 16) | (a3 & 0xFFFF0000u)));
            mid_sc[dst_grp] = valid ? (am * (1.0f / 127.0f)) : 0.0f;
            if (mid_sum != nullptr) mid_sum[dst_grp] = valid ? sm : 0.0f;
          }
          const unsigned int u1 = pack_pair(v[4], v[5]) | (pack_pair(v[6], v[7]) << 16);
          const unsigned int b0 = __shfl_sync(0xffffffffu, u1, bl + 0);
          const unsigned int b1 = __shfl_sync(0xffffffffu, u1, bl + 1);
          const unsigned int b2 = __shfl_sync(0xffffffffu, u1, bl + 2);
          const unsigned int b3 = __shfl_sync(0xffffffffu, u1, bl + 3);
          if (r_loc < cnt && t == 1) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(mid_q) + dst_grp * 2 + 1,
                make_uint4(
                    (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16),
                    (b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16),
                    (b0 >> 16) | (b1 & 0xFFFF0000u),
                    (b2 >> 16) | (b3 & 0xFFFF0000u)));
          }
        } else {
          if (r_loc < cnt) {
            nv_bfloat16* rp = mid_bf16 + static_cast<size_t>(begin + r_loc) * I + col0 + wn * 32 + t * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              *reinterpret_cast<__nv_bfloat162*>(rp + j * 8) = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            }
          }
        }
      }
    }
    if (s_meta[cur_buf][4] + static_cast<int>(gridDim.x) >= s_loop[1]) break;
  }
}
)cuda"
R"cuda(
// ============================================================================
// 8B. INT8-TC (m16n8k32.s8) 2D-Grid Down Projection (SymQ8/AffineQ8)
//     MODE=1 (SymQ8), MODE=2 (AffineQ8).
//     Non-persistent 2D grid dim3(18, max_tiles) keeps all 18 N-blocks of a
//     tile co-resident in L2 for 18x mid_q reuse!
//     2-stage 1-barrier cp.async.cg/ca + SMEM-unioned coalesced 16B st.cs.v4
//     BF16 writes to down_out[sorted_idx, 2304].
//     Hot:  BM=128, BN=128, 8 warps (256 thr), 36-40 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  BN=128, 4 warps (128 thr), 22.5-25 KB SMEM (4 CTAs/SM).
//     Grid: dim3(18, max_tiles, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int MODE, int BM, bool IS_COLD>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_i8_down_cuda(
    const unsigned int* __restrict__ dn_w,
    const unsigned short* __restrict__ dn_scales,
    const unsigned short* __restrict__ dn_biases,
    const signed char* __restrict__ mid_q,
    const float* __restrict__ mid_sc,
    const float* __restrict__ mid_sum,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out,
    int sb_bf16) {
  constexpr int N = 2304;
  constexpr int K_STEPS = 18;  // 1152 / 64
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;
  constexpr int BLOCK_SZ = (BM == 128) ? 256 : 128;

  const int n_block = static_cast<int>(blockIdx.x);
  const int local_tile = static_cast<int>(blockIdx.y);
  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int n_tiles = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  if (local_tile >= n_tiles) return;

  const int tile_idx = base_tile + local_tile;
  const int expert = __ldg(tile_expert + tile_idx);
  const int begin = __ldg(tile_begin + tile_idx);
  const int cnt = __ldg(tile_end + tile_idx) - begin;
  if (cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct I8DnStage {
    alignas(16) uint4 a[BM][4];
    alignas(16) uint4 b[128][4];
    alignas(8) float sa[BM][2];
    alignas(8) float sb[128][2];
    alignas(8) float suma[MODE == 2 ? BM : 1][2];
    alignas(8) float biasb[MODE == 2 ? 128 : 1][2];
  };
  union I8DnShared {
    I8DnStage st[2];
    alignas(16) uint4 s_out[BM][16];
  };
  __shared__ alignas(128) I8DnShared sh;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(dn_w);
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const float2* msc_f2 = reinterpret_cast<const float2*>(mid_sc);
  const float2* msm_f2 = reinterpret_cast<const float2*>(mid_sum);
  const unsigned int* wsc_u32 = reinterpret_cast<const unsigned int*>(dn_scales);
  const unsigned int* wbi_u32 = reinterpret_cast<const unsigned int*>(dn_biases);

  auto swiz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  const int arow = (BM == 128) ? (tid >> 1) : (tid >> 2);
  const int ac0 = (BM == 128) ? ((tid & 1) * 2) : (tid & 3);
  const int br = tid >> 1;
  const int bc0 = (tid & 1) * 2;
  const int col0 = n_block * 128;

  const bool a_valid = (arow < cnt);
  const size_t srow = a_valid ? static_cast<size_t>(begin + arow) : 0u;
  const uint4* a_src = mq_u4 + srow * 72 + ac0;
  const size_t exp_base = static_cast<size_t>(expert) * N + col0;
  const uint4* b_src = w_u4 + (exp_base + br) * 72 + bc0;
  [[maybe_unused]] const uint4* b1_src = (BM == 32) ? (w_u4 + (exp_base + br + 64) * 72 + bc0) : w_u4;

  [[maybe_unused]] bool sa_valid = false;
  const void* sc_src = nullptr;
  const void* aux_src = nullptr;
  [[maybe_unused]] const unsigned int* wsc_cold_src = wsc_u32;
  [[maybe_unused]] const unsigned int* wbi_cold_src = wbi_u32;
  if constexpr (BM == 128) {
    if (!(tid & 1)) {
      sc_src = msc_f2 + srow * 18;
      if constexpr (MODE == 2) aux_src = msm_f2 + srow * 18;
    } else {
      sc_src = wsc_u32 + (exp_base + br) * 18;
      if constexpr (MODE == 2) aux_src = wbi_u32 + (exp_base + br) * 18;
    }
  } else {
    if (tid < 32) {
      sa_valid = (tid < cnt);
      const size_t sr = sa_valid ? static_cast<size_t>(begin + tid) : 0u;
      sc_src = msc_f2 + sr * 18;
      if constexpr (MODE == 2) aux_src = msm_f2 + sr * 18;
    }
    wsc_cold_src = wsc_u32 + (exp_base + tid) * 18;
    if constexpr (MODE == 2) wbi_cold_src = wbi_u32 + (exp_base + tid) * 18;
  }

  auto load_stage = [&](int s_idx, int step) {
    I8DnStage& p = sh.st[s_idx];
    if constexpr (BM == 128) {
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0)], a_src + step * 4, a_valid);
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0 + 1)], a_src + step * 4 + 1, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_commit();
      if (!(tid & 1)) {
        if (a_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[arow][0] = sc.x;
          p.sa[arow][1] = sc.y;
          if constexpr (MODE == 2) {
            const float2 sm = __ldg(static_cast<const float2*>(aux_src) + step);
            p.suma[arow][0] = sm.x;
            p.suma[arow][1] = sm.y;
          }
        } else {
          p.sa[arow][0] = p.sa[arow][1] = 0.0f;
          if constexpr (MODE == 2) p.suma[arow][0] = p.suma[arow][1] = 0.0f;
        }
      } else {
        const unsigned int sc2 = __ldg(static_cast<const unsigned int*>(sc_src) + step);
        const float s0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2), sb_bf16);
        const float s1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2 >> 16), sb_bf16);
        p.sb[br][0] = s0;
        p.sb[br][1] = s1;
        if constexpr (MODE == 2) {
          const unsigned int bi2 = __ldg(static_cast<const unsigned int*>(aux_src) + step);
          p.biasb[br][0] = fmaf(128.0f, s0, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2), sb_bf16));
          p.biasb[br][1] = fmaf(128.0f, s1, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2 >> 16), sb_bf16));
        }
      }
    } else {
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0)], a_src + step * 4, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0)], b1_src + step * 4);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0 + 1)], b1_src + step * 4 + 1);
      ptx_cp_commit();
      if (tid < 32) {
        if (sa_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[tid][0] = sc.x;
          p.sa[tid][1] = sc.y;
          if constexpr (MODE == 2) {
            const float2 sm = __ldg(static_cast<const float2*>(aux_src) + step);
            p.suma[tid][0] = sm.x;
            p.suma[tid][1] = sm.y;
          }
        } else {
          p.sa[tid][0] = p.sa[tid][1] = 0.0f;
          if constexpr (MODE == 2) p.suma[tid][0] = p.suma[tid][1] = 0.0f;
        }
      }
      {
        const unsigned int sc2 = __ldg(wsc_cold_src + step);
        const float s0 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2), sb_bf16);
        const float s1 = i2p_read_f16_or_bf16(static_cast<unsigned short>(sc2 >> 16), sb_bf16);
        p.sb[tid][0] = s0;
        p.sb[tid][1] = s1;
        if constexpr (MODE == 2) {
          const unsigned int bi2 = __ldg(wbi_cold_src + step);
          p.biasb[tid][0] = fmaf(128.0f, s0, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2), sb_bf16));
          p.biasb[tid][1] = fmaf(128.0f, s1, i2p_read_f16_or_bf16(static_cast<unsigned short>(bi2 >> 16), sb_bf16));
        }
      }
    }
  };
)cuda"
R"cuda(
  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_chk = (lane >> 3) & 1;

  load_stage(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();

  float acc[M_ITERS][4][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) load_stage(nxt, step + 1);
    const I8DnStage& p = sh.st[cur];

#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ku = ks * 2;
      if (wm * 64 < cnt) {
#pragma unroll
        for (int j2 = 0; j2 < 2; ++j2) {
          const int rb = lb_row_base + j2 * 16;
          const int cb = swiz(rb, ku + lb_chk);
          const int c0 = wn * 32 + j2 * 16 + t * 2;
          const int c1 = c0 + 8;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[rb][cb]);
          b0 ^= 0x80808080u; b1 ^= 0x80808080u; b2 ^= 0x80808080u; b3 ^= 0x80808080u;
          const float sb0 = p.sb[c0][ks], sb1 = p.sb[c0 + 1][ks];
          const float sb2 = p.sb[c1][ks], sb3 = p.sb[c1 + 1][ks];
#pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = wm * 64 + mi * 16;
            if (r0 >= cnt) break;
            const int ra = r0 + la_row_off;
            unsigned int a0, a1, a2, a3;
            ptx_ldmatrix_x4(a0, a1, a2, a3, &p.a[ra][swiz(ra, ku + la_chk)]);
            const float sa0 = p.sa[r0 + g][ks];
            const float sa1 = p.sa[r0 + g + 8][ks];
            int d0, d1, d2, d3;
            i2p_mma_s8_z(a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
            acc[mi][j2 * 2][0] = fmaf(float(d0), sa0 * sb0, acc[mi][j2 * 2][0]);
            acc[mi][j2 * 2][1] = fmaf(float(d1), sa0 * sb1, acc[mi][j2 * 2][1]);
            acc[mi][j2 * 2][2] = fmaf(float(d2), sa1 * sb0, acc[mi][j2 * 2][2]);
            acc[mi][j2 * 2][3] = fmaf(float(d3), sa1 * sb1, acc[mi][j2 * 2][3]);
            i2p_mma_s8_z(a0, a1, a2, a3, b2, b3, d0, d1, d2, d3);
            acc[mi][j2 * 2 + 1][0] = fmaf(float(d0), sa0 * sb2, acc[mi][j2 * 2 + 1][0]);
            acc[mi][j2 * 2 + 1][1] = fmaf(float(d1), sa0 * sb3, acc[mi][j2 * 2 + 1][1]);
            acc[mi][j2 * 2 + 1][2] = fmaf(float(d2), sa1 * sb2, acc[mi][j2 * 2 + 1][2]);
            acc[mi][j2 * 2 + 1][3] = fmaf(float(d3), sa1 * sb3, acc[mi][j2 * 2 + 1][3]);
            if constexpr (MODE == 2) {
              const float sm0 = p.suma[r0 + g][ks];
              const float sm1 = p.suma[r0 + g + 8][ks];
              acc[mi][j2 * 2][0] = fmaf(sm0, p.biasb[c0][ks], acc[mi][j2 * 2][0]);
              acc[mi][j2 * 2][1] = fmaf(sm0, p.biasb[c0 + 1][ks], acc[mi][j2 * 2][1]);
              acc[mi][j2 * 2][2] = fmaf(sm1, p.biasb[c0][ks], acc[mi][j2 * 2][2]);
              acc[mi][j2 * 2][3] = fmaf(sm1, p.biasb[c0 + 1][ks], acc[mi][j2 * 2][3]);
              acc[mi][j2 * 2 + 1][0] = fmaf(sm0, p.biasb[c1][ks], acc[mi][j2 * 2 + 1][0]);
              acc[mi][j2 * 2 + 1][1] = fmaf(sm0, p.biasb[c1 + 1][ks], acc[mi][j2 * 2 + 1][1]);
              acc[mi][j2 * 2 + 1][2] = fmaf(sm1, p.biasb[c1][ks], acc[mi][j2 * 2 + 1][2]);
              acc[mi][j2 * 2 + 1][3] = fmaf(sm1, p.biasb[c1 + 1][ks], acc[mi][j2 * 2 + 1][3]);
            }
          }
        }
      }
    }
    if (step + 1 < K_STEPS) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = wm * 64 + mi * 16;
    if (r0 >= cnt) break;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = r0 + g + h * 8;
      if (r < cnt) {
        const int d0 = h * 2;
        const int d1 = d0 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c_u4 = (wn * 4 + j) ^ (r & 7);
          reinterpret_cast<__nv_bfloat162*>(&sh.s_out[r][c_u4])[t] =
              __floats2bfloat162_rn(acc[mi][j][d0], acc[mi][j][d1]);
        }
      }
    }
  }
  __syncthreads();

  const int total_u4 = cnt * 16;
  uint4* dn_u4 = reinterpret_cast<uint4*>(down_out) +
      static_cast<size_t>(begin) * 288 + n_block * 16;
  for (int idx = tid; idx < total_u4; idx += BLOCK_SZ) {
    const int r = idx >> 4;
    const int c = idx & 15;
    ptx_st_cs_u4(dn_u4 + static_cast<size_t>(r) * 288 + c,
                 sh.s_out[r][c ^ (r & 7)]);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 9A. FP8-TC (m16n8k32.e4m3) Persistent N-block-major Gate+Up + Fused SiTU(4,25)
//     FUSE_OUT_MODE: 0=BF16 mid, 2=per-32 FP8 E4M3 mid_q + mid_sc.
//     Hot:  BM=128, 8 warps (256 thr, 4x2 warp layout), 36.0 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  4 warps (128 thr, 2x2 warp layout), 22.5 KB SMEM (4 CTAs/SM).
//     Grid: dim3(persistent_ctas, 1, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int BM, bool INTERLEAVED, bool IS_COLD, int FUSE_OUT_MODE>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_fp8_gate_up_situ_cuda(
    const unsigned int* __restrict__ gu_w,
    const unsigned char* __restrict__ gu_scales,
    const float* __restrict__ gu_outer_scale,
    const unsigned char* __restrict__ xq,
    const float* __restrict__ x_sc,
    const int* __restrict__ sorted_pairs,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    unsigned char* __restrict__ mid_q,
    float* __restrict__ mid_sc,
    nv_bfloat16* __restrict__ mid_bf16) {
#if I2P_HAS_FP8_MMA
  constexpr int I = 1152;
  constexpr int N2 = 2304;
  constexpr int N_BLOCKS = 18;
  constexpr int K_STEPS = 36;
  constexpr int M_ITERS = (BM == 128) ? 2 : 1;
  constexpr int ROWS_PER_WM = (BM == 128) ? 32 : 16;

  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int tile_cnt = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  const int total_units = tile_cnt * N_BLOCKS;
  if (tile_cnt <= 0 || static_cast<int>(blockIdx.x) >= total_units) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp8GuStage {
    alignas(16) uint4 a[BM][4];
    alignas(16) uint4 b[128][4]; // 0..63 = gate, 64..127 = up
    alignas(8) float sa[BM][2];
    alignas(8) float sb[128][2];
  };
  __shared__ alignas(128) Fp8GuStage st[2];
  __shared__ int s_meta[2][8]; // [buf]: {begin, cnt, col0, __float_as_int(outer_s), unit, ...} (pow2 stride)
  __shared__ int s_loop[4];    // {base_tile, total_units, tile_cnt, 0}
  if (tid == 0) {
    s_loop[0] = base_tile;
    s_loop[1] = total_units;
    s_loop[2] = tile_cnt;
    s_meta[0][4] = static_cast<int>(blockIdx.x);
  }
  __syncthreads();

  const uint4* w_u4 = reinterpret_cast<const uint4*>(gu_w);
  const uint4* xq_u4 = reinterpret_cast<const uint4*>(xq);
  const float2* xsc_f2 = reinterpret_cast<const float2*>(x_sc);
  const unsigned short* wsc_u16 = reinterpret_cast<const unsigned short*>(gu_scales);

  auto swiz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  bool a_valid = false;
  bool sa_valid = false;
  const uint4* a_src = xq_u4;
  const uint4* b_src = w_u4;
  const uint4* bu_src = w_u4;
  const void* sc_src = nullptr;
  const unsigned short* wsc_cold_src = wsc_u16;

  auto load_stage = [&](int s_idx, int step) {
    Fp8GuStage& p = st[s_idx];
    const int lt = static_cast<int>(threadIdx.x);
    if constexpr (BM == 128) {
      const int r = lt >> 1;
      const int c0 = (lt & 1) * 2;
      i2p_cp_async16_ca_zfill(&p.a[r][swiz(r, c0)], a_src + step * 4, a_valid);
      i2p_cp_async16_ca_zfill(&p.a[r][swiz(r, c0 + 1)], a_src + step * 4 + 1, a_valid);
      ptx_cp_async16_cg(&p.b[r][swiz(r, c0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[r][swiz(r, c0 + 1)], b_src + step * 4 + 1);
      ptx_cp_commit();
      if (!(lt & 1)) {
        if (a_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[r][0] = sc.x;
          p.sa[r][1] = sc.y;
        } else {
          p.sa[r][0] = p.sa[r][1] = 0.0f;
        }
      } else {
        const unsigned short sc2 = __ldg(static_cast<const unsigned short*>(sc_src) + step);
        p.sb[r][0] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 & 0xFFu));
        p.sb[r][1] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 >> 8));
      }
    } else {
      const int ar = lt >> 2;
      const int ac = lt & 3;
      const int br = lt >> 1;
      const int bc0 = (lt & 1) * 2;
      i2p_cp_async16_ca_zfill(&p.a[ar][swiz(ar, ac)], a_src + step * 4, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0)], bu_src + step * 4);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0 + 1)], bu_src + step * 4 + 1);
      ptx_cp_commit();
      if (lt < 32) {
        if (sa_valid) {
          const float2 sc = __ldg(static_cast<const float2*>(sc_src) + step);
          p.sa[lt][0] = sc.x;
          p.sa[lt][1] = sc.y;
        } else {
          p.sa[lt][0] = p.sa[lt][1] = 0.0f;
        }
      }
      {
        const unsigned short sc2 = __ldg(wsc_cold_src + step);
        p.sb[lt][0] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 & 0xFFu));
        p.sb[lt][1] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 >> 8));
      }
    }
  };

  auto stage_unit = [&](int unit, int buf) {
    const int lt = static_cast<int>(threadIdx.x);
    const int n_tiles = s_loop[2];
    const int n_block = unit / n_tiles;
    const int local_tile = unit - n_block * n_tiles;
    const int tile_idx = s_loop[0] + local_tile;
    const int expert = __ldg(tile_expert + tile_idx);
    const int begin = __ldg(tile_begin + tile_idx);
    const int cnt = __ldg(tile_end + tile_idx) - begin;
    const int col0 = n_block * 64;
    if (lt == 0) {
      const float os = gu_outer_scale ? __ldg(gu_outer_scale + expert) : 1.0f;
      s_meta[buf][0] = begin;
      s_meta[buf][1] = cnt;
      s_meta[buf][2] = col0;
      s_meta[buf][3] = __float_as_int(os);
    }

    const int ar = (BM == 128) ? (lt >> 1) : (lt >> 2);
    const int ac0 = (BM == 128) ? ((lt & 1) * 2) : (lt & 3);
    a_valid = (ar < cnt);
    const int tok = a_valid ? (__ldg(sorted_pairs + begin + ar) >> 3) : 0;
    a_src = xq_u4 + static_cast<size_t>(tok) * 144 + ac0;
    if constexpr (BM == 128) {
      if (!(lt & 1)) sc_src = xsc_f2 + static_cast<size_t>(tok) * 36;
    } else if (lt < 32) {
      sa_valid = (lt < cnt);
      const int tok_s = sa_valid ? (__ldg(sorted_pairs + begin + lt) >> 3) : 0;
      sc_src = xsc_f2 + static_cast<size_t>(tok_s) * 36;
    }

    const size_t exp_base = static_cast<size_t>(expert) * N2;
    auto row_idx_of = [&](int r, bool is_up) -> size_t {
      return exp_base + (INTERLEAVED ? (2 * (col0 + r) + (is_up ? 1 : 0))
                                     : ((is_up ? I : 0) + col0 + r));
    };
    const int br = lt >> 1;
    const int bc0 = (lt & 1) * 2;
    if constexpr (BM == 128) {
      const size_t rb_idx = row_idx_of(br & 63, br >= 64);
      b_src = w_u4 + rb_idx * 144 + bc0;
      if (lt & 1) sc_src = wsc_u16 + rb_idx * 36;
    } else {
      b_src = w_u4 + row_idx_of(br, false) * 144 + bc0;
      bu_src = w_u4 + row_idx_of(br, true) * 144 + bc0;
      wsc_cold_src = wsc_u16 + row_idx_of(lt & 63, lt >= 64) * 36;
    }
    load_stage(0, 0);
  };
)cuda"
R"cuda(
  stage_unit(s_meta[0][4], 0);

  for (int cur_buf = 0; ; cur_buf ^= 1) {
    ptx_cp_wait<0>();
    __syncthreads();

    float acc_g[M_ITERS][4][4];
    float acc_u[M_ITERS][4][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc_g[mi][j][0] = acc_g[mi][j][1] = acc_g[mi][j][2] = acc_g[mi][j][3] = 0.0f;
        acc_u[mi][j][0] = acc_u[mi][j][1] = acc_u[mi][j][2] = acc_u[mi][j][3] = 0.0f;
      }
    }

#pragma unroll 1
    for (int step = 0; step < K_STEPS; ++step) {
      const int cur = step & 1;
      const int nxt = cur ^ 1;
      if (step + 1 < K_STEPS) load_stage(nxt, step + 1);
      const Fp8GuStage& p = st[cur];
      const int cnt_k = s_meta[cur_buf][1];
      const int la_row_off = (lane & 15);
      const int la_chk = lane >> 4;
      const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
      const int lb_chk = (lane >> 3) & 1;

#pragma unroll 1
      for (int ks = 0; ks < 2; ++ks) {
        const int ku = ks * 2;
        if (wm * ROWS_PER_WM < cnt_k) {
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int rb = lb_row_base + j2 * 16;
            const int cb = swiz(rb, ku + lb_chk);
            const int c0 = wn * 32 + j2 * 16 + t * 2;
            const int c1 = c0 + 8;

            unsigned int b0, b1, b2, b3;
            ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[rb][cb]);
            const float sg0 = p.sb[c0][ks], sg1 = p.sb[c0 + 1][ks];
            const float sg2 = p.sb[c1][ks], sg3 = p.sb[c1 + 1][ks];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              const int r0 = wm * ROWS_PER_WM + mi * 16;
              if (mi > 0 && r0 >= cnt_k) break;
              const int ra = r0 + la_row_off;
              unsigned int a_reg[4];
              ptx_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                              &p.a[ra][swiz(ra, ku + la_chk)]);
              const float sa0 = p.sa[r0 + g][ks];
              const float sa1 = p.sa[r0 + g + 8][ks];
              float d[4];
              i2p_mma_fp8_z(d, a_reg, b0, b1);
              acc_g[mi][j2 * 2][0] = fmaf(d[0], sa0 * sg0, acc_g[mi][j2 * 2][0]);
              acc_g[mi][j2 * 2][1] = fmaf(d[1], sa0 * sg1, acc_g[mi][j2 * 2][1]);
              acc_g[mi][j2 * 2][2] = fmaf(d[2], sa1 * sg0, acc_g[mi][j2 * 2][2]);
              acc_g[mi][j2 * 2][3] = fmaf(d[3], sa1 * sg1, acc_g[mi][j2 * 2][3]);
              i2p_mma_fp8_z(d, a_reg, b2, b3);
              acc_g[mi][j2 * 2 + 1][0] = fmaf(d[0], sa0 * sg2, acc_g[mi][j2 * 2 + 1][0]);
              acc_g[mi][j2 * 2 + 1][1] = fmaf(d[1], sa0 * sg3, acc_g[mi][j2 * 2 + 1][1]);
              acc_g[mi][j2 * 2 + 1][2] = fmaf(d[2], sa1 * sg2, acc_g[mi][j2 * 2 + 1][2]);
              acc_g[mi][j2 * 2 + 1][3] = fmaf(d[3], sa1 * sg3, acc_g[mi][j2 * 2 + 1][3]);
            }

            ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[64 + rb][cb]);
            const float su0 = p.sb[64 + c0][ks], su1 = p.sb[64 + c0 + 1][ks];
            const float su2 = p.sb[64 + c1][ks], su3 = p.sb[64 + c1 + 1][ks];
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
              const int r0 = wm * ROWS_PER_WM + mi * 16;
              if (mi > 0 && r0 >= cnt_k) break;
              const int ra = r0 + la_row_off;
              unsigned int a_reg[4];
              ptx_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                              &p.a[ra][swiz(ra, ku + la_chk)]);
              const float sa0 = p.sa[r0 + g][ks];
              const float sa1 = p.sa[r0 + g + 8][ks];
              float d[4];
              i2p_mma_fp8_z(d, a_reg, b0, b1);
              acc_u[mi][j2 * 2][0] = fmaf(d[0], sa0 * su0, acc_u[mi][j2 * 2][0]);
              acc_u[mi][j2 * 2][1] = fmaf(d[1], sa0 * su1, acc_u[mi][j2 * 2][1]);
              acc_u[mi][j2 * 2][2] = fmaf(d[2], sa1 * su0, acc_u[mi][j2 * 2][2]);
              acc_u[mi][j2 * 2][3] = fmaf(d[3], sa1 * su1, acc_u[mi][j2 * 2][3]);
              i2p_mma_fp8_z(d, a_reg, b2, b3);
              acc_u[mi][j2 * 2 + 1][0] = fmaf(d[0], sa0 * su2, acc_u[mi][j2 * 2 + 1][0]);
              acc_u[mi][j2 * 2 + 1][1] = fmaf(d[1], sa0 * su3, acc_u[mi][j2 * 2 + 1][1]);
              acc_u[mi][j2 * 2 + 1][2] = fmaf(d[2], sa1 * su2, acc_u[mi][j2 * 2 + 1][2]);
              acc_u[mi][j2 * 2 + 1][3] = fmaf(d[3], sa1 * su3, acc_u[mi][j2 * 2 + 1][3]);
            }
          }
        }
      }
      if (step + 1 < K_STEPS) {
        ptx_cp_wait<0>();
        __syncthreads();
      }
    }

    __syncthreads();
    const int nxt_unit = s_meta[cur_buf][4] + static_cast<int>(gridDim.x);
    if (tid == 0) s_meta[cur_buf ^ 1][4] = nxt_unit;
    if (nxt_unit < s_loop[1]) stage_unit(nxt_unit, cur_buf ^ 1);

    const int begin = s_meta[cur_buf][0];
    const int cnt = s_meta[cur_buf][1];
    const int col0 = s_meta[cur_buf][2];
    const float outer_s = __int_as_float(s_meta[cur_buf][3]);
    const unsigned int bl = static_cast<unsigned int>(lane & ~3);

    // Fused SiTU(4,25) epilogue -> per-32 FP8 E4M3 (FUSE_OUT_MODE=2) OR BF16 (0)
    const int grp_col = (col0 + wn * 32) >> 5;
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
      const int r0 = wm * ROWS_PER_WM + mi * 16;
      if (r0 >= cnt) break;
#pragma unroll
      for (int r_half = 0; r_half < 2; ++r_half) {
        const int r_loc = r0 + g + r_half * 8;
        const int d_lo = r_half * 2;
        const int d_hi = d_lo + 1;
        float v[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[2 * j]     = i2p_situ_f32(acc_g[mi][j][d_lo] * outer_s, acc_u[mi][j][d_lo] * outer_s);
          v[2 * j + 1] = i2p_situ_f32(acc_g[mi][j][d_hi] * outer_s, acc_u[mi][j][d_hi] * outer_s);
        }
        if constexpr (FUSE_OUT_MODE == 2) {
          float am = 0.0f;
#pragma unroll
          for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
          am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
          const bool valid = (am > 0.0f) && isfinite(am);
          const float inv = valid ? (448.0f / am) : 0.0f;
          const size_t dst_grp = static_cast<size_t>(begin + r_loc) * 36 + grp_col;
          const unsigned int u0 = i2p_pack_f32x2_to_e4m3x2(v[0] * inv, v[1] * inv) |
              (static_cast<unsigned int>(i2p_pack_f32x2_to_e4m3x2(v[2] * inv, v[3] * inv)) << 16);
          const unsigned int a0 = __shfl_sync(0xffffffffu, u0, bl + 0);
          const unsigned int a1 = __shfl_sync(0xffffffffu, u0, bl + 1);
          const unsigned int a2 = __shfl_sync(0xffffffffu, u0, bl + 2);
          const unsigned int a3 = __shfl_sync(0xffffffffu, u0, bl + 3);
          if (r_loc < cnt && t == 0) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(mid_q) + dst_grp * 2 + 0,
                make_uint4(
                    (a0 & 0xFFFFu) | ((a1 & 0xFFFFu) << 16),
                    (a2 & 0xFFFFu) | ((a3 & 0xFFFFu) << 16),
                    (a0 >> 16) | (a1 & 0xFFFF0000u),
                    (a2 >> 16) | (a3 & 0xFFFF0000u)));
            mid_sc[dst_grp] = valid ? (am * (1.0f / 448.0f)) : 0.0f;
          }
          const unsigned int u1 = i2p_pack_f32x2_to_e4m3x2(v[4] * inv, v[5] * inv) |
              (static_cast<unsigned int>(i2p_pack_f32x2_to_e4m3x2(v[6] * inv, v[7] * inv)) << 16);
          const unsigned int b0 = __shfl_sync(0xffffffffu, u1, bl + 0);
          const unsigned int b1 = __shfl_sync(0xffffffffu, u1, bl + 1);
          const unsigned int b2 = __shfl_sync(0xffffffffu, u1, bl + 2);
          const unsigned int b3 = __shfl_sync(0xffffffffu, u1, bl + 3);
          if (r_loc < cnt && t == 1) {
            ptx_st_cs_u4(
                reinterpret_cast<uint4*>(mid_q) + dst_grp * 2 + 1,
                make_uint4(
                    (b0 & 0xFFFFu) | ((b1 & 0xFFFFu) << 16),
                    (b2 & 0xFFFFu) | ((b3 & 0xFFFFu) << 16),
                    (b0 >> 16) | (b1 & 0xFFFF0000u),
                    (b2 >> 16) | (b3 & 0xFFFF0000u)));
          }
        } else {
          if (r_loc < cnt) {
            nv_bfloat16* rp = mid_bf16 + static_cast<size_t>(begin + r_loc) * I + col0 + wn * 32 + t * 2;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              *reinterpret_cast<__nv_bfloat162*>(rp + j * 8) = __floats2bfloat162_rn(v[2 * j], v[2 * j + 1]);
            }
          }
        }
      }
    }
    if (s_meta[cur_buf][4] + static_cast<int>(gridDim.x) >= s_loop[1]) break;
  }
#endif
}
)cuda"
R"cuda(
// ============================================================================
// 9B. FP8-TC (m16n8k32.e4m3) 2D-Grid Down Projection for MXFP8
//     Non-persistent 2D grid dim3(18, max_tiles) keeps all 18 N-blocks of a
//     tile co-resident in L2 for 18x mid_q reuse!
//     2-stage 1-barrier cp.async.cg/ca + SMEM-unioned coalesced 16B st.cs.v4
//     BF16 writes to down_out[sorted_idx, 2304].
//     Hot:  BM=128, BN=128, 8 warps (256 thr), 36.0 KB SMEM (2 CTAs/SM).
//     Cold: BM=32,  BN=128, 4 warps (128 thr), 22.5 KB SMEM (4 CTAs/SM).
//     Grid: dim3(18, max_tiles, 1), Block: dim3(BM == 128 ? 256 : 128, 1, 1).
// ============================================================================
template <int BM, bool IS_COLD>
__global__ __launch_bounds__(BM == 128 ? 256 : 128, BM == 128 ? 2 : 4)
void ink2_moe_fp8_down_cuda(
    const unsigned int* __restrict__ dn_w,
    const unsigned char* __restrict__ dn_scales,
    const unsigned char* __restrict__ mid_q,
    const float* __restrict__ mid_sc,
    const int* __restrict__ tile_expert,
    const int* __restrict__ tile_begin,
    const int* __restrict__ tile_end,
    const int* __restrict__ num_tiles,
    nv_bfloat16* __restrict__ down_out) {
#if I2P_HAS_FP8_MMA
  constexpr int N = 2304;
  constexpr int K_STEPS = 18;
  constexpr int M_ITERS = (BM == 128) ? 4 : 2;
  constexpr int BLOCK_SZ = (BM == 128) ? 256 : 128;

  const int n_block = static_cast<int>(blockIdx.x);
  const int local_tile = static_cast<int>(blockIdx.y);
  const int base_tile = IS_COLD ? __ldg(num_tiles + 1) : 0;
  const int n_tiles = IS_COLD ? (__ldg(num_tiles) - base_tile) : __ldg(num_tiles + 1);
  if (local_tile >= n_tiles) return;

  const int tile_idx = base_tile + local_tile;
  const int expert = __ldg(tile_expert + tile_idx);
  const int begin = __ldg(tile_begin + tile_idx);
  const int cnt = __ldg(tile_end + tile_idx) - begin;
  if (cnt <= 0) return;

  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const int wm = (BM == 128) ? (warp >> 2) : 0;
  const int wn = warp & 3;
  const int g = lane >> 2;
  const int t = lane & 3;

  struct Fp8DnStage {
    alignas(16) uint4 a[BM][4];
    alignas(16) uint4 b[128][4];
    alignas(8) float sa[BM][2];
    alignas(8) float sb[128][2];
  };
  union Fp8DnShared {
    Fp8DnStage st[2];
    alignas(16) uint4 s_out[BM][16];
  };
  __shared__ alignas(128) Fp8DnShared sh;

  const uint4* w_u4 = reinterpret_cast<const uint4*>(dn_w);
  const uint4* mq_u4 = reinterpret_cast<const uint4*>(mid_q);
  const float2* msc_f2 = reinterpret_cast<const float2*>(mid_sc);
  const unsigned short* wsc_u16 = reinterpret_cast<const unsigned short*>(dn_scales);

  auto swiz = [](int r, int c) -> int { return c ^ ((r >> 1) & 3); };

  const int arow = (BM == 128) ? (tid >> 1) : (tid >> 2);
  const int ac0 = (BM == 128) ? ((tid & 1) * 2) : (tid & 3);
  const int br = tid >> 1;
  const int bc0 = (tid & 1) * 2;
  const int col0 = n_block * 128;

  const bool a_valid = (arow < cnt);
  const size_t srow = a_valid ? static_cast<size_t>(begin + arow) : 0u;
  const uint4* a_src = mq_u4 + srow * 72 + ac0;
  const size_t exp_base = static_cast<size_t>(expert) * N + col0;
  const uint4* b_src = w_u4 + (exp_base + br) * 72 + bc0;
  [[maybe_unused]] const uint4* b1_src = (BM == 32) ? (w_u4 + (exp_base + br + 64) * 72 + bc0) : w_u4;

  [[maybe_unused]] bool sa_valid = false;
  const float2* sa_src = msc_f2;
  const unsigned short* wsc_src = wsc_u16;
  if constexpr (BM == 128) {
    sa_src = msc_f2 + srow * 18;
    if (tid & 1) wsc_src = wsc_u16 + (exp_base + br) * 18;
  } else {
    if (tid < 32) {
      sa_valid = (tid < cnt);
      const size_t sr = sa_valid ? static_cast<size_t>(begin + tid) : 0u;
      sa_src = msc_f2 + sr * 18;
    }
    wsc_src = wsc_u16 + (exp_base + tid) * 18;
  }

  auto load_stage = [&](int s_idx, int step) {
    Fp8DnStage& p = sh.st[s_idx];
    if constexpr (BM == 128) {
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0)], a_src + step * 4, a_valid);
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0 + 1)], a_src + step * 4 + 1, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_commit();
      if (!(tid & 1)) {
        if (a_valid) {
          const float2 sc = __ldg(sa_src + step);
          p.sa[arow][0] = sc.x;
          p.sa[arow][1] = sc.y;
        } else {
          p.sa[arow][0] = p.sa[arow][1] = 0.0f;
        }
      } else {
        const unsigned short sc2 = __ldg(wsc_src + step);
        p.sb[br][0] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 & 0xFFu));
        p.sb[br][1] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 >> 8));
      }
    } else {
      i2p_cp_async16_ca_zfill(&p.a[arow][swiz(arow, ac0)], a_src + step * 4, a_valid);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0)], b_src + step * 4);
      ptx_cp_async16_cg(&p.b[br][swiz(br, bc0 + 1)], b_src + step * 4 + 1);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0)], b1_src + step * 4);
      ptx_cp_async16_cg(&p.b[br + 64][swiz(br + 64, bc0 + 1)], b1_src + step * 4 + 1);
      ptx_cp_commit();
      if (tid < 32) {
        if (sa_valid) {
          const float2 sc = __ldg(sa_src + step);
          p.sa[tid][0] = sc.x;
          p.sa[tid][1] = sc.y;
        } else {
          p.sa[tid][0] = p.sa[tid][1] = 0.0f;
        }
      }
      {
        const unsigned short sc2 = __ldg(wsc_src + step);
        p.sb[tid][0] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 & 0xFFu));
        p.sb[tid][1] = i2p_decode_ue8m0(static_cast<unsigned int>(sc2 >> 8));
      }
    }
  };

  const int la_row_off = (lane & 15);
  const int la_chk = lane >> 4;
  const int lb_row_base = wn * 32 + ((lane >> 4) << 3) + (lane & 7);
  const int lb_chk = (lane >> 3) & 1;

  load_stage(0, 0);
  ptx_cp_wait<0>();
  __syncthreads();

  float acc[M_ITERS][4][4];
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[mi][j][0] = acc[mi][j][1] = acc[mi][j][2] = acc[mi][j][3] = 0.0f;
  }

#pragma unroll 1
  for (int step = 0; step < K_STEPS; ++step) {
    const int cur = step & 1;
    const int nxt = cur ^ 1;
    if (step + 1 < K_STEPS) load_stage(nxt, step + 1);
    const Fp8DnStage& p = sh.st[cur];

#pragma unroll 1
    for (int ks = 0; ks < 2; ++ks) {
      const int ku = ks * 2;
      if (wm * 64 < cnt) {
#pragma unroll
        for (int j2 = 0; j2 < 2; ++j2) {
          const int rb = lb_row_base + j2 * 16;
          const int cb = swiz(rb, ku + lb_chk);
          const int c0 = wn * 32 + j2 * 16 + t * 2;
          const int c1 = c0 + 8;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &p.b[rb][cb]);
          const float sb0 = p.sb[c0][ks], sb1 = p.sb[c0 + 1][ks];
          const float sb2 = p.sb[c1][ks], sb3 = p.sb[c1 + 1][ks];
#pragma unroll
          for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = wm * 64 + mi * 16;
            if (r0 >= cnt) break;
            const int ra = r0 + la_row_off;
            unsigned int a_reg[4];
            ptx_ldmatrix_x4(a_reg[0], a_reg[1], a_reg[2], a_reg[3],
                            &p.a[ra][swiz(ra, ku + la_chk)]);
            const float sa0 = p.sa[r0 + g][ks];
            const float sa1 = p.sa[r0 + g + 8][ks];
            float d[4];
            i2p_mma_fp8_z(d, a_reg, b0, b1);
            acc[mi][j2 * 2][0] = fmaf(d[0], sa0 * sb0, acc[mi][j2 * 2][0]);
            acc[mi][j2 * 2][1] = fmaf(d[1], sa0 * sb1, acc[mi][j2 * 2][1]);
            acc[mi][j2 * 2][2] = fmaf(d[2], sa1 * sb0, acc[mi][j2 * 2][2]);
            acc[mi][j2 * 2][3] = fmaf(d[3], sa1 * sb1, acc[mi][j2 * 2][3]);
            i2p_mma_fp8_z(d, a_reg, b2, b3);
            acc[mi][j2 * 2 + 1][0] = fmaf(d[0], sa0 * sb2, acc[mi][j2 * 2 + 1][0]);
            acc[mi][j2 * 2 + 1][1] = fmaf(d[1], sa0 * sb3, acc[mi][j2 * 2 + 1][1]);
            acc[mi][j2 * 2 + 1][2] = fmaf(d[2], sa1 * sb2, acc[mi][j2 * 2 + 1][2]);
            acc[mi][j2 * 2 + 1][3] = fmaf(d[3], sa1 * sb3, acc[mi][j2 * 2 + 1][3]);
          }
        }
      }
    }
    if (step + 1 < K_STEPS) {
      ptx_cp_wait<0>();
      __syncthreads();
    }
  }

  __syncthreads();
#pragma unroll
  for (int mi = 0; mi < M_ITERS; ++mi) {
    const int r0 = wm * 64 + mi * 16;
    if (r0 >= cnt) break;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int r = r0 + g + h * 8;
      if (r < cnt) {
        const int d0 = h * 2;
        const int d1 = d0 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c_u4 = (wn * 4 + j) ^ (r & 7);
          reinterpret_cast<__nv_bfloat162*>(&sh.s_out[r][c_u4])[t] =
              __floats2bfloat162_rn(acc[mi][j][d0], acc[mi][j][d1]);
        }
      }
    }
  }
  __syncthreads();

  const int total_u4 = cnt * 16;
  uint4* dn_u4 = reinterpret_cast<uint4*>(down_out) +
      static_cast<size_t>(begin) * 288 + n_block * 16;
  for (int idx = tid; idx < total_u4; idx += BLOCK_SZ) {
    const int r = idx >> 4;
    const int c = idx & 15;
    ptx_st_cs_u4(dn_u4 + static_cast<size_t>(r) * 288 + c,
                 sh.s_out[r][c ^ (r & 7)]);
  }
#endif
}
)cuda"
