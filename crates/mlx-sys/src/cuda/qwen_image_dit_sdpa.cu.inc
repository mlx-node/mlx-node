R"cuda(
#include <cuda_bf16.h>

// ============================================================================
// DiT21 Split-KV FlashAttention-2 & SageAttention2 (HEAD_DIM = 128)
//   Requires ptx_helpers.cu.inc prepended.
//   Non-causal bidirectional attention, arbitrary S_q >= 1, arbitrary S_pre >= 0,
//   B = 1 or ragged B = 2 CFG (S_pre0 != S_pre1 in a single launch), 0 B spill.
//
//   Fused Epilogue OUT_MODE (all 3 kernels):
//     0: BF16 BHSD out_bf16 [B, H, S_q, 128]
//     1: Per-64 INT8 out_xq [B*S_q, H*128] (s8) + out_xs [B*S_q, H*2] (f32)
//     2: MXFP8 out_xq [B*S_q, H*32] (u32, 4xE4M3) +
//        out_xs [pad_128(B*S_q), H*4] (u8, F8_128x4 swizzled UE8M0, 0-padded)
// ============================================================================

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890) && \
    (!defined(__CUDACC_VER_MAJOR__) || (__CUDACC_VER_MAJOR__ > 12) || \
     (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ >= 1))
#define QI21_DIT_HAS_FP8_HW 1
#else
#define QI21_DIT_HAS_FP8_HW 0
#endif

__device__ __forceinline__ unsigned int qi21_dit_pack_bf16x2(float lo, float hi) {
  __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const unsigned int*>(&v);
}

// IEEE-754 maxNum that propagates NaN (sm_80+).
__device__ __forceinline__ float qi21_dit_fmax_nan(float a, float b) {
  float r;
  asm("max.NaN.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ int qi21_dit_quant_s8(float v, float inv) {
  const float r = fminf(fmaxf(rintf(v * inv), -127.0f), 127.0f);
  return static_cast<int>(r);
}

__device__ __forceinline__ unsigned short qi21_dit_pack_i8x2(int q0, int q1) {
  return static_cast<unsigned short>(
      (static_cast<unsigned int>(q0 & 0xff)) |
      (static_cast<unsigned int>(q1 & 0xff) << 8));
}

// Exact software round-to-nearest-even non-negative FP32 -> unsigned E4M3 (0x00..0x7E).
__device__ __forceinline__ unsigned int qi21_dit_f32_to_ue4m3_sw(float val) {
  if (!(val > 0.0f)) return 0u;
  if (val >= 448.0f) return 0x7Eu;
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

// Pack 2 finite floats -> signed FP8 E4M3x2 (low byte = x0, high byte = x1).
__device__ __forceinline__ unsigned short qi21_dit_pack_f32x2_to_e4m3x2(
    float x0, float x1) {
  const float a0 = isnan(x0) ? 0.0f : fminf(fmaxf(x0, -448.0f), 448.0f);
  const float a1 = isnan(x1) ? 0.0f : fminf(fmaxf(x1, -448.0f), 448.0f);
#if QI21_DIT_HAS_FP8_HW
  unsigned short packed;
  asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }"
      : "=h"(packed) : "f"(a0), "f"(a1));
  return packed;
#else
  const unsigned int s0 = (__float_as_uint(a0) & 0x80000000u) >> 24;
  const unsigned int s1 = (__float_as_uint(a1) & 0x80000000u) >> 24;
  const unsigned int m0 = qi21_dit_f32_to_ue4m3_sw(fabsf(a0));
  const unsigned int m1 = qi21_dit_f32_to_ue4m3_sw(fabsf(a1));
  const unsigned int b0 = (m0 == 0u) ? 0u : (s0 | m0);
  const unsigned int b1 = (m1 == 0u) ? 0u : (s1 | m1);
  return static_cast<unsigned short>(b0 | (b1 << 8));
#endif
}

// Exact power-of-2 ceiling UE8M0 scale matching mxfp8_dense.cu.inc / CUTLASS.
__device__ __forceinline__ void qi21_dit_f32_to_ue8m0_ceil(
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

#if QI21_DIT_HAS_FP8_HW
__device__ __forceinline__ void qi21_dit_mma_m16n8k32_fp8(
    float& c0, float& c1, float& c2, float& c3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif
)cuda"
R"cuda(
// Shared 3-mode fused epilogue for D=128 DiT SDPA kernels.
//   sEpi_raw must point to at least (WARPS * 2048) bytes of 16B-aligned SMEM
//   (aliased over the sK/sV union; caller must ensure prior SMEM reads finished
//   via __syncthreads() when OUT_MODE != 0).
template <int OUT_MODE, int BQ>
__device__ __forceinline__ void qi21_dit_sdpa_epilogue(
    const float accO[16][4],
    float inv0,
    float inv1,
    const float* __restrict__ v_sc_final,
    nv_bfloat16* __restrict__ out_bf16,
    void* __restrict__ out_xq,
    void* __restrict__ out_xs,
    void* sEpi_raw,
    int B,
    int H,
    int S_q,
    int b,
    int h,
    int q_blk,
    int q_warp,
    int tid,
    int warp,
    int lane,
    int g,
    int t) {
  const int r0 = q_warp + g;
  const int r1 = r0 + 8;

  if constexpr (OUT_MODE == 0) {
    nv_bfloat16* O_bh =
        out_bf16 + (static_cast<size_t>(b) * static_cast<size_t>(H) + h) *
                       static_cast<size_t>(S_q) * 128;
    if (r0 < S_q) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d0 = i * 8 + 2 * t;
        const float vs0 = v_sc_final ? v_sc_final[d0] : 1.0f;
        const float vs1 = v_sc_final ? v_sc_final[d0 + 1] : 1.0f;
        *reinterpret_cast<unsigned int*>(O_bh + static_cast<size_t>(r0) * 128 + d0) =
            qi21_dit_pack_bf16x2(accO[i][0] * (vs0 * inv0), accO[i][1] * (vs1 * inv0));
      }
    }
    if (r1 < S_q) {
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        const int d0 = i * 8 + 2 * t;
        const float vs0 = v_sc_final ? v_sc_final[d0] : 1.0f;
        const float vs1 = v_sc_final ? v_sc_final[d0 + 1] : 1.0f;
        *reinterpret_cast<unsigned int*>(O_bh + static_cast<size_t>(r1) * 128 + d0) =
            qi21_dit_pack_bf16x2(accO[i][2] * (vs0 * inv1), accO[i][3] * (vs1 * inv1));
      }
    }
    return;
  }

  __syncthreads();
  unsigned short* sWarp = reinterpret_cast<unsigned short*>(sEpi_raw) + warp * (16 * 64);

  if constexpr (OUT_MODE == 1) {
    float* out_x_sc = reinterpret_cast<float*>(out_xs);
    const float qnan = __int_as_float(0x7fc00000);
#pragma unroll
    for (int row_sel = 0; row_sel < 2; ++row_sel) {
      const int row_abs = (row_sel == 0) ? r0 : r1;
      const int r_loc = (row_sel == 0) ? g : (g + 8);
      const float inv_l = (row_sel == 0) ? inv0 : inv1;
      const size_t m_row =
          static_cast<size_t>(b) * static_cast<size_t>(S_q) + static_cast<size_t>(row_abs);
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        float vf[8][2];
        float ax = 0.0f;
        unsigned int nf_any = 0u;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int i = half * 8 + k;
          const int d0 = i * 8 + 2 * t;
          const float vs0 = v_sc_final ? v_sc_final[d0] : 1.0f;
          const float vs1 = v_sc_final ? v_sc_final[d0 + 1] : 1.0f;
          const float a0 = (row_sel == 0 ? accO[i][0] : accO[i][2]) * (vs0 * inv_l);
          const float a1 = (row_sel == 0 ? accO[i][1] : accO[i][3]) * (vs1 * inv_l);
          vf[k][0] = a0;
          vf[k][1] = a1;
          if (isfinite(a0)) ax = fmaxf(ax, fabsf(a0)); else nf_any = 1u;
          if (isfinite(a1)) ax = fmaxf(ax, fabsf(a1)); else nf_any = 1u;
        }
        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 1));
        ax = fmaxf(ax, __shfl_xor_sync(0xffffffffu, ax, 2));
        nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 1);
        nf_any |= __shfl_xor_sync(0xffffffffu, nf_any, 2);

        const bool any_nf = (nf_any != 0u);
        const bool coded = (!any_nf) && (ax > 1.3e-18f);
        const float inv_q = coded ? __fdiv_rn(127.0f, ax) : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const int i = half * 8 + k;
          const unsigned short p16 = coded
              ? qi21_dit_pack_i8x2(
                    qi21_dit_quant_s8(vf[k][0], inv_q),
                    qi21_dit_quant_s8(vf[k][1], inv_q))
              : static_cast<unsigned short>(0u);
          sWarp[r_loc * 64 + i * 4 + t] = p16;
        }
        if (t == 0 && row_abs < S_q) {
          out_x_sc[(m_row * static_cast<size_t>(H) + static_cast<size_t>(h)) * 2 + half] =
              any_nf ? qnan : (coded ? __fdiv_rn(ax, 127.0f) : 0.0f);
        }
      }
    }
  } else {
    // OUT_MODE == 2: MXFP8 E4M3 payload + F8_128x4 swizzled UE8M0 scales.
    unsigned int* out_xs_u32 = reinterpret_cast<unsigned int*>(out_xs);
#pragma unroll
    for (int row_sel = 0; row_sel < 2; ++row_sel) {
      const int row_abs = (row_sel == 0) ? r0 : r1;
      const int r_loc = (row_sel == 0) ? g : (g + 8);
      const float inv_l = (row_sel == 0) ? inv0 : inv1;
      unsigned int q_s[4];
#pragma unroll
      for (int grp = 0; grp < 4; ++grp) {
        float vf[4][2];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = grp * 4 + k;
          const int d0 = i * 8 + 2 * t;
          const float vs0 = v_sc_final ? v_sc_final[d0] : 1.0f;
          const float vs1 = v_sc_final ? v_sc_final[d0 + 1] : 1.0f;
          const float a0 = (row_sel == 0 ? accO[i][0] : accO[i][2]) * (vs0 * inv_l);
          const float a1 = (row_sel == 0 ? accO[i][1] : accO[i][3]) * (vs1 * inv_l);
          vf[k][0] = a0;
          vf[k][1] = a1;
          amax = qi21_dit_fmax_nan(amax, qi21_dit_fmax_nan(fabsf(a0), fabsf(a1)));
        }
        amax = qi21_dit_fmax_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        amax = qi21_dit_fmax_nan(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        float inv_q = 0.0f;
        qi21_dit_f32_to_ue8m0_ceil(amax, q_s[grp], inv_q);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int i = grp * 4 + k;
          const unsigned short p16 = (inv_q > 0.0f)
              ? qi21_dit_pack_f32x2_to_e4m3x2(vf[k][0] * inv_q, vf[k][1] * inv_q)
              : static_cast<unsigned short>(0u);
          sWarp[r_loc * 64 + i * 4 + t] = p16;
        }
      }
      if (t == 0 && row_abs < S_q) {
        const size_t m_row =
            static_cast<size_t>(b) * static_cast<size_t>(S_q) + static_cast<size_t>(row_abs);
        const size_t rb = m_row >> 7;
        const size_t r_in = m_row & 127;
        out_xs_u32
            [((rb * static_cast<size_t>(H) + static_cast<size_t>(h)) * 32 + (r_in & 31)) * 4 +
             (r_in >> 5)] = q_s[0] | (q_s[1] << 8) | (q_s[2] << 16) | (q_s[3] << 24);
      }
    }
    // Zero-pad tail rows [B*S_q, pad_128(B*S_q)) in F8_128x4 swizzled scales.
    if (b == B - 1 && q_blk + BQ >= S_q) {
      const size_t M_tot = static_cast<size_t>(B) * static_cast<size_t>(S_q);
      const size_t pad_m = (M_tot + 127) & ~static_cast<size_t>(127);
      const size_t m_pad = M_tot + static_cast<size_t>(tid);
      if (m_pad < pad_m) {
        const size_t rb = m_pad >> 7;
        const size_t r_in = m_pad & 127;
        out_xs_u32
            [((rb * static_cast<size_t>(H) + static_cast<size_t>(h)) * 32 + (r_in & 31)) * 4 +
             (r_in >> 5)] = 0u;
      }
    }
  }

  __syncwarp();
  const uint4* sWarp_u4 = reinterpret_cast<const uint4*>(sWarp);
  uint4* dst_u4 = reinterpret_cast<uint4*>(out_xq);
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = it * 32 + lane;
    const int rl = idx >> 3;
    const int c16 = idx & 7;
    const int gr = q_warp + rl;
    if (gr < S_q) {
      const size_t m_row =
          static_cast<size_t>(b) * static_cast<size_t>(S_q) + static_cast<size_t>(gr);
      dst_u4[(m_row * static_cast<size_t>(H) + static_cast<size_t>(h)) * 8 + c16] =
          sWarp_u4[idx];
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 1. Exact BF16 Split-KV FlashAttention-2 (`qi21_dit_sdpa_bf16<OUT_MODE>`)
//    Works on all sm_80+ GPUs. 0 B spill, 4 warps (BQ=64, BK=64, D=128).
//    Single-body 2-segment Split-KV loop (prefix -> target) for zero I-cache
//    duplication and 100% branchless full-tile fast path on target tiles.
//    Grid: ((S_q + 63) / 64, H, B), Block: (128, 1, 1), Dynamic SMEM: 0 B.
// ============================================================================
template <int OUT_MODE>
__global__ __launch_bounds__(128, 2) void qi21_dit_sdpa_bf16(
    const nv_bfloat16* __restrict__ Q,       // [B, H, S_q, 128]
    const nv_bfloat16* __restrict__ cur_K,   // [B, H, S_q, 128]
    const nv_bfloat16* __restrict__ cur_V,   // [B, H, S_q, 128]
    const nv_bfloat16* __restrict__ pre_K0,  // [1, H, S_pre0, 128] or nullptr
    const nv_bfloat16* __restrict__ pre_V0,  // [1, H, S_pre0, 128] or nullptr
    const nv_bfloat16* __restrict__ pre_K1,  // [1, H, S_pre1, 128] or nullptr
    const nv_bfloat16* __restrict__ pre_V1,  // [1, H, S_pre1, 128] or nullptr
    nv_bfloat16* __restrict__ out_bf16,      // OUT_MODE == 0: [B, H, S_q, 128]
    void* __restrict__ out_xq,               // OUT_MODE == 1/2: [B*S_q, H*128] B
    void* __restrict__ out_xs,               // OUT_MODE == 1: f32[M,H*2]; 2: u8[pad_m,H*4]
    int B,
    int H,
    int S_q,
    int S_pre0,
    int S_pre1,
    float scale) {
  constexpr int D = 128;
  constexpr int BQ = 64;
  constexpr int BK = 64;
  constexpr int NT = 8;
  constexpr int KT = 8;

  const int q_blk = static_cast<int>(blockIdx.x) * BQ;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (q_blk >= S_q || S_q <= 0 || h >= H || b >= B) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_warp = q_blk + warp * 16;

  __shared__ alignas(128) uint4 sK[BK][16];  // 16 KB
  __shared__ alignas(128) uint4 sV[BK][16];  // 16 KB

  const int S_pre = (b == 0) ? S_pre0 : S_pre1;
  const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const nv_bfloat16* Q_bh = Q + bh * static_cast<size_t>(S_q) * D;

  unsigned int q_reg[8][4];
  {
    const int r0 = q_warp + g;
    const int r1 = r0 + 8;
    const nv_bfloat16* p0 = (r0 < S_q) ? (Q_bh + static_cast<size_t>(r0) * D + 2 * t) : nullptr;
    const nv_bfloat16* p1 = (r1 < S_q) ? (Q_bh + static_cast<size_t>(r1) * D + 2 * t) : nullptr;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      q_reg[kt][0] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 16) : 0u;
      q_reg[kt][1] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 16) : 0u;
      q_reg[kt][2] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 16 + 8) : 0u;
      q_reg[kt][3] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 16 + 8) : 0u;
    }
  }

  float accO[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    accO[i][0] = accO[i][1] = accO[i][2] = accO[i][3] = 0.0f;
  }

  const float scale_log2 = scale * 1.4426950408889634f;
  const float NEG_INF = __int_as_float(0xff800000);
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

  const int ld_k_r = (lane & 7) + ((lane >> 4) & 1) * 8;
  const int ld_k_c = (lane >> 3) & 1;
  const int ld_v_r = lane & 15;
  const int ld_v_c = (lane >> 4) & 1;

  auto load_tile = [&](uint4 dst[BK][16], const uint4* src_u4, int row0, int S_seg) {
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int idx = tid + it * 128;
      const int r = idx >> 4;
      const int c = idx & 15;
      const int gr = row0 + r;
      const bool ok = (gr < S_seg);
      ptx_cp_async16_cg_zfill(
          &dst[r][c ^ (r & 7)], src_u4 + static_cast<size_t>(ok ? gr : 0) * 16 + c, ok);
    }
    ptx_cp_commit();
  };

#pragma unroll 1
  for (int seg = (S_pre > 0 ? 0 : 1); seg < 2; ++seg) {
    const int S_seg = (seg == 0) ? S_pre : S_q;
    const uint4* K_u4 = reinterpret_cast<const uint4*>(
        (seg == 0)
            ? (((b == 0) ? pre_K0 : pre_K1) + static_cast<size_t>(h) * static_cast<size_t>(S_pre) * D)
            : (cur_K + bh * static_cast<size_t>(S_q) * D));
    const uint4* V_u4 = reinterpret_cast<const uint4*>(
        (seg == 0)
            ? (((b == 0) ? pre_V0 : pre_V1) + static_cast<size_t>(h) * static_cast<size_t>(S_pre) * D)
            : (cur_V + bh * static_cast<size_t>(S_q) * D));
    const int num_tiles = (S_seg + BK - 1) / BK;
    load_tile(sK, K_u4, 0, S_seg);
)cuda"
R"cuda(
#pragma unroll 1
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int k0 = tile * BK;
      ptx_cp_wait<0>();
      __syncthreads();
      load_tile(sV, V_u4, k0, S_seg);

      float S[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) S[j][0] = S[j][1] = S[j][2] = S[j][3] = 0.0f;

#pragma unroll
      for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
          const int r = j * 8 + ld_k_r;
          const int c = kt * 2 + ld_k_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[r][c ^ (r & 7)]);
          ptx_mma_m16n8k16_bf16(
              S[j][0], S[j][1], S[j][2], S[j][3],
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1);
          ptx_mma_m16n8k16_bf16(
              S[j + 1][0], S[j + 1][1], S[j + 1][2], S[j + 1][3],
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3);
        }
      }

      const bool full = (k0 + BK <= S_seg);
      float rmax0 = NEG_INF, rmax1 = NEG_INF;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        if (full) {
          S[j][0] *= scale_log2; S[j][1] *= scale_log2;
          S[j][2] *= scale_log2; S[j][3] *= scale_log2;
        } else {
          const int c0 = k0 + j * 8 + 2 * t;
          S[j][0] = (c0     < S_seg) ? (S[j][0] * scale_log2) : NEG_INF;
          S[j][1] = (c0 + 1 < S_seg) ? (S[j][1] * scale_log2) : NEG_INF;
          S[j][2] = (c0     < S_seg) ? (S[j][2] * scale_log2) : NEG_INF;
          S[j][3] = (c0 + 1 < S_seg) ? (S[j][3] * scale_log2) : NEG_INF;
        }
        rmax0 = qi21_dit_fmax_nan(rmax0, qi21_dit_fmax_nan(S[j][0], S[j][1]));
        rmax1 = qi21_dit_fmax_nan(rmax1, qi21_dit_fmax_nan(S[j][2], S[j][3]));
      }
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float nm0 = qi21_dit_fmax_nan(m0, rmax0);
      const float nm1 = qi21_dit_fmax_nan(m1, rmax1);
      const float a0 = isnan(nm0)
          ? nm0
          : ((m0 > NEG_INF && nm0 > NEG_INF) ? ptx_ex2_approx_ftz(m0 - nm0) : 0.0f);
      const float a1 = isnan(nm1)
          ? nm1
          : ((m1 > NEG_INF && nm1 > NEG_INF) ? ptx_ex2_approx_ftz(m1 - nm1) : 0.0f);
      m0 = nm0;
      m1 = nm1;
      const float m0_sub = (m0 == NEG_INF) ? 0.0f : m0;
      const float m1_sub = (m1 == NEG_INF) ? 0.0f : m1;

      unsigned int p_reg[4][4];
      float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        const int j0 = jb * 2, j1 = jb * 2 + 1;
        const float p00 = ptx_ex2_approx_ftz(S[j0][0] - m0_sub);
        const float p01 = ptx_ex2_approx_ftz(S[j0][1] - m0_sub);
        const float p02 = ptx_ex2_approx_ftz(S[j0][2] - m1_sub);
        const float p03 = ptx_ex2_approx_ftz(S[j0][3] - m1_sub);
        const float p10 = ptx_ex2_approx_ftz(S[j1][0] - m0_sub);
        const float p11 = ptx_ex2_approx_ftz(S[j1][1] - m0_sub);
        const float p12 = ptx_ex2_approx_ftz(S[j1][2] - m1_sub);
        const float p13 = ptx_ex2_approx_ftz(S[j1][3] - m1_sub);
        rsum0 += (p00 + p01) + (p10 + p11);
        rsum1 += (p02 + p03) + (p12 + p13);
        p_reg[jb][0] = qi21_dit_pack_bf16x2(p00, p01);
        p_reg[jb][1] = qi21_dit_pack_bf16x2(p02, p03);
        p_reg[jb][2] = qi21_dit_pack_bf16x2(p10, p11);
        p_reg[jb][3] = qi21_dit_pack_bf16x2(p12, p13);
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
      l0 = l0 * a0 + rsum0;
      l1 = l1 * a1 + rsum1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        accO[i][0] *= a0; accO[i][1] *= a0;
        accO[i][2] *= a1; accO[i][3] *= a1;
      }

      ptx_cp_wait<0>();
      __syncthreads();
      if (tile + 1 < num_tiles) {
        load_tile(sK, K_u4, (tile + 1) * BK, S_seg);
      }

#pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        const int vr = jb * 16 + ld_v_r;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int vc = dt * 2 + ld_v_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[vr][vc ^ (vr & 7)]);
          ptx_mma_m16n8k16_bf16(
              accO[dt * 2][0], accO[dt * 2][1], accO[dt * 2][2], accO[dt * 2][3],
              p_reg[jb][0], p_reg[jb][1], p_reg[jb][2], p_reg[jb][3], b0, b1);
          ptx_mma_m16n8k16_bf16(
              accO[dt * 2 + 1][0], accO[dt * 2 + 1][1], accO[dt * 2 + 1][2], accO[dt * 2 + 1][3],
              p_reg[jb][0], p_reg[jb][1], p_reg[jb][2], p_reg[jb][3], b2, b3);
        }
      }
    }
    if (seg == 0) {
      __syncthreads();
    }
  }

  const float qnan = __int_as_float(0x7fc00000);
  const float inv0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : qnan;
  const float inv1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : qnan;
  qi21_dit_sdpa_epilogue<OUT_MODE, BQ>(
      accO, inv0, inv1, nullptr, out_bf16, out_xq, out_xs, &sK[0][0],
      B, H, S_q, b, h, q_blk, q_warp, tid, warp, lane, g, t);
}
)cuda"
R"cuda(
// ============================================================================
// Helper: Exact Split-KV K-Smoothing Boundary Logit Shift
//   Computes delta_r = dot(q_i8[r], (pre_mean - cur_mean)) * q_scale_log2
//   directly from Q's m16n8k32 INT8 A-fragment registers (0 extra Q loads!).
// ============================================================================
__device__ __forceinline__ void qi21_dit_k_smooth_boundary_shift(
    const unsigned int q_reg[4][4],
    float q_scale_log2,
    const float* __restrict__ pre_k_mean,
    const float* __restrict__ cur_k_mean,
    int t,
    float& m0,
    float& m1) {
  if (!pre_k_mean && !cur_k_mean) {
    return;
  }
  float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    const int base0 = kt * 32 + 4 * t;
    const int base1 = base0 + 16;
    const float4 pm0 = pre_k_mean
        ? *reinterpret_cast<const float4*>(pre_k_mean + base0)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 cm0 = cur_k_mean
        ? *reinterpret_cast<const float4*>(cur_k_mean + base0)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 df0 = make_float4(pm0.x - cm0.x, pm0.y - cm0.y, pm0.z - cm0.z, pm0.w - cm0.w);

    const float4 pm1 = pre_k_mean
        ? *reinterpret_cast<const float4*>(pre_k_mean + base1)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 cm1 = cur_k_mean
        ? *reinterpret_cast<const float4*>(cur_k_mean + base1)
        : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float4 df1 = make_float4(pm1.x - cm1.x, pm1.y - cm1.y, pm1.z - cm1.z, pm1.w - cm1.w);

    const signed char* qa0 = reinterpret_cast<const signed char*>(&q_reg[kt][0]);
    const signed char* qb0 = reinterpret_cast<const signed char*>(&q_reg[kt][1]);
    const signed char* qa1 = reinterpret_cast<const signed char*>(&q_reg[kt][2]);
    const signed char* qb1 = reinterpret_cast<const signed char*>(&q_reg[kt][3]);

    d0 += static_cast<float>(qa0[0]) * df0.x + static_cast<float>(qa0[1]) * df0.y +
          static_cast<float>(qa0[2]) * df0.z + static_cast<float>(qa0[3]) * df0.w +
          static_cast<float>(qa1[0]) * df1.x + static_cast<float>(qa1[1]) * df1.y +
          static_cast<float>(qa1[2]) * df1.z + static_cast<float>(qa1[3]) * df1.w;
    d1 += static_cast<float>(qb0[0]) * df0.x + static_cast<float>(qb0[1]) * df0.y +
          static_cast<float>(qb0[2]) * df0.z + static_cast<float>(qb0[3]) * df0.w +
          static_cast<float>(qb1[0]) * df1.x + static_cast<float>(qb1[1]) * df1.y +
          static_cast<float>(qb1[2]) * df1.z + static_cast<float>(qb1[3]) * df1.w;
  }
  d0 += __shfl_xor_sync(0xffffffffu, d0, 1);
  d0 += __shfl_xor_sync(0xffffffffu, d0, 2);
  d1 += __shfl_xor_sync(0xffffffffu, d1, 1);
  d1 += __shfl_xor_sync(0xffffffffu, d1, 2);
  m0 += d0 * q_scale_log2;
  m1 += d1 * q_scale_log2;
}

// ============================================================================
// 2. SageAttention1 Split-KV: INT8-QK + BF16-PV (`qi21_dit_sdpa_sage_i8_bf16`)
//    Works on all sm_80+ GPUs. 0 B spill, 4 warps (BQ=64, BK=64, D=128).
//    Single-body 2-segment Split-KV loop (prefix -> target) with exact
//    optional K-smoothing boundary shift.
//    Grid: ((S_q + 63) / 64, H, B), Block: (128, 1, 1), Dynamic SMEM: 0 B.
// ============================================================================
template <int OUT_MODE>
__global__ __launch_bounds__(128, 3) void qi21_dit_sdpa_sage_i8_bf16(
    const signed char* __restrict__ Q_i8,       // [B, H, S_q, 128]
    const float* __restrict__ Q_sc,             // [B, H, ceil(S_q/16)]
    const signed char* __restrict__ cur_K_i8,   // [B, H, S_cur_k_pad, 128] (natural order)
    const float* __restrict__ cur_K_sc,         // [B, H, S_cur_k_pad / 64]
    const nv_bfloat16* __restrict__ cur_V,      // [B, H, S_q, 128]
    const signed char* __restrict__ pre_K0_i8,  // [1, H, S_pre0_pad, 128] or nullptr
    const float* __restrict__ pre_K0_sc,        // [1, H, S_pre0_pad / 64] or nullptr
    const nv_bfloat16* __restrict__ pre_V0,     // [1, H, S_pre0, 128] or nullptr
    const signed char* __restrict__ pre_K1_i8,  // [1, H, S_pre1_pad, 128] or nullptr
    const float* __restrict__ pre_K1_sc,        // [1, H, S_pre1_pad / 64] or nullptr
    const nv_bfloat16* __restrict__ pre_V1,     // [1, H, S_pre1, 128] or nullptr
    const float* __restrict__ pre_k_mean0,      // [1, H, 128] or nullptr
    const float* __restrict__ pre_k_mean1,      // [1, H, 128] or nullptr
    const float* __restrict__ cur_k_mean,       // [B, H, 128] or nullptr
    nv_bfloat16* __restrict__ out_bf16,
    void* __restrict__ out_xq,
    void* __restrict__ out_xs,
    int B,
    int H,
    int S_q,
    int S_cur_k_pad,
    int S_pre0,
    int S_pre0_pad,
    int S_pre1,
    int S_pre1_pad,
    float scale) {
  constexpr int D = 128;
  constexpr int BQ = 64;
  constexpr int BK = 64;
  constexpr int NT = 8;

  const int q_blk = static_cast<int>(blockIdx.x) * BQ;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (q_blk >= S_q || S_q <= 0 || h >= H || b >= B) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_warp = q_blk + warp * 16;

  __shared__ alignas(128) uint4 sK[BK][8];   // 8 KB
  __shared__ alignas(128) uint4 sV[BK][16];  // 16 KB (24 KB total)

  const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const int num_q16 = (S_q + 15) >> 4;
  const int q16 = q_warp >> 4;
  const float q_scale = (q16 < num_q16)
      ? (Q_sc[bh * static_cast<size_t>(num_q16) + q16] * scale * 1.4426950408889634f)
      : 0.0f;

  unsigned int q_reg[4][4];
  {
    const signed char* Q_bh = Q_i8 + bh * static_cast<size_t>(S_q) * D;
    const int r0 = q_warp + g;
    const int r1 = r0 + 8;
    const signed char* p0 = (r0 < S_q) ? (Q_bh + static_cast<size_t>(r0) * D + 4 * t) : nullptr;
    const signed char* p1 = (r1 < S_q) ? (Q_bh + static_cast<size_t>(r1) * D + 4 * t) : nullptr;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      q_reg[kt][0] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 32) : 0u;
      q_reg[kt][1] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 32) : 0u;
      q_reg[kt][2] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 32 + 16) : 0u;
      q_reg[kt][3] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 32 + 16) : 0u;
    }
  }

  float accO[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    accO[i][0] = accO[i][1] = accO[i][2] = accO[i][3] = 0.0f;
  }

  const float NEG_INF = __int_as_float(0xff800000);
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

  const int ld_k_r = (lane & 7) + ((lane >> 4) & 1) * 8;
  const int ld_k_c = (lane >> 3) & 1;
  const int ld_v_r = lane & 15;
  const int ld_v_c = (lane >> 4) & 1;

  const int S_pre = (b == 0) ? S_pre0 : S_pre1;
  const int S_pre_pad = (b == 0) ? S_pre0_pad : S_pre1_pad;

  auto run_segment = [&](const signed char* K_seg,
                         const float* K_sc_seg,
                         const nv_bfloat16* V_seg,
                         int S_seg) {
    const uint4* K_u4 = reinterpret_cast<const uint4*>(K_seg);
    const uint4* V_u4 = reinterpret_cast<const uint4*>(V_seg);
    const int num_tiles = (S_seg + BK - 1) / BK;

    auto load_k = [&](int row0) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 3;
        const int c = idx & 7;
        ptx_cp_async16_cg(&sK[r][c ^ (r & 7)], K_u4 + static_cast<size_t>(row0 + r) * 8 + c);
      }
      ptx_cp_commit();
    };
    auto load_v = [&](int row0) {
#pragma unroll
      for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gr = row0 + r;
        const bool ok = (gr < S_seg);
        ptx_cp_async16_cg_zfill(
            &sV[r][c ^ (r & 7)], V_u4 + static_cast<size_t>(ok ? gr : 0) * 16 + c, ok);
      }
      ptx_cp_commit();
    };

    load_k(0);
)cuda"
R"cuda(
#pragma unroll 1
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int k0 = tile * BK;
      ptx_cp_wait<0>();
      __syncthreads();
      load_v(k0);

      int Si[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) Si[j][0] = Si[j][1] = Si[j][2] = Si[j][3] = 0;

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
          const int r = j * 8 + ld_k_r;
          const int c = kt * 2 + ld_k_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[r][c ^ (r & 7)]);
          ptx_mma_m16n8k32_s8(
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1,
              Si[j][0], Si[j][1], Si[j][2], Si[j][3]);
          ptx_mma_m16n8k32_s8(
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3,
              Si[j + 1][0], Si[j + 1][1], Si[j + 1][2], Si[j + 1][3]);
        }
      }

      const float sc = q_scale * K_sc_seg[tile];
      const bool full = (k0 + BK <= S_seg);
      float S[NT][4];
      float rmax0 = NEG_INF, rmax1 = NEG_INF;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        S[j][0] = static_cast<float>(Si[j][0]) * sc;
        S[j][1] = static_cast<float>(Si[j][1]) * sc;
        S[j][2] = static_cast<float>(Si[j][2]) * sc;
        S[j][3] = static_cast<float>(Si[j][3]) * sc;
        if (!full) {
          const int c0 = k0 + j * 8 + 2 * t;
          if (c0 >= S_seg)     { S[j][0] = NEG_INF; S[j][2] = NEG_INF; }
          if (c0 + 1 >= S_seg) { S[j][1] = NEG_INF; S[j][3] = NEG_INF; }
        }
        rmax0 = qi21_dit_fmax_nan(rmax0, qi21_dit_fmax_nan(S[j][0], S[j][1]));
        rmax1 = qi21_dit_fmax_nan(rmax1, qi21_dit_fmax_nan(S[j][2], S[j][3]));
      }
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float nm0 = qi21_dit_fmax_nan(m0, rmax0);
      const float nm1 = qi21_dit_fmax_nan(m1, rmax1);
      const float a0 = isnan(nm0)
          ? nm0
          : ((m0 > NEG_INF && nm0 > NEG_INF) ? ptx_ex2_approx_ftz(m0 - nm0) : 0.0f);
      const float a1 = isnan(nm1)
          ? nm1
          : ((m1 > NEG_INF && nm1 > NEG_INF) ? ptx_ex2_approx_ftz(m1 - nm1) : 0.0f);
      m0 = nm0;
      m1 = nm1;
      const float m0_sub = (m0 == NEG_INF) ? 0.0f : m0;
      const float m1_sub = (m1 == NEG_INF) ? 0.0f : m1;

      unsigned int p_reg[4][4];
      float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        const int j0 = jb * 2, j1 = jb * 2 + 1;
        const float p00 = ptx_ex2_approx_ftz(S[j0][0] - m0_sub);
        const float p01 = ptx_ex2_approx_ftz(S[j0][1] - m0_sub);
        const float p02 = ptx_ex2_approx_ftz(S[j0][2] - m1_sub);
        const float p03 = ptx_ex2_approx_ftz(S[j0][3] - m1_sub);
        const float p10 = ptx_ex2_approx_ftz(S[j1][0] - m0_sub);
        const float p11 = ptx_ex2_approx_ftz(S[j1][1] - m0_sub);
        const float p12 = ptx_ex2_approx_ftz(S[j1][2] - m1_sub);
        const float p13 = ptx_ex2_approx_ftz(S[j1][3] - m1_sub);
        rsum0 += (p00 + p01) + (p10 + p11);
        rsum1 += (p02 + p03) + (p12 + p13);
        p_reg[jb][0] = qi21_dit_pack_bf16x2(p00, p01);
        p_reg[jb][1] = qi21_dit_pack_bf16x2(p02, p03);
        p_reg[jb][2] = qi21_dit_pack_bf16x2(p10, p11);
        p_reg[jb][3] = qi21_dit_pack_bf16x2(p12, p13);
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
      l0 = l0 * a0 + rsum0;
      l1 = l1 * a1 + rsum1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        accO[i][0] *= a0; accO[i][1] *= a0;
        accO[i][2] *= a1; accO[i][3] *= a1;
      }

      ptx_cp_wait<0>();
      __syncthreads();
      if (tile + 1 < num_tiles) {
        load_k((tile + 1) * BK);
      }

#pragma unroll
      for (int jb = 0; jb < 4; ++jb) {
        const int vr = jb * 16 + ld_v_r;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int vc = dt * 2 + ld_v_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4_trans(b0, b1, b2, b3, &sV[vr][vc ^ (vr & 7)]);
          ptx_mma_m16n8k16_bf16(
              accO[dt * 2][0], accO[dt * 2][1], accO[dt * 2][2], accO[dt * 2][3],
              p_reg[jb][0], p_reg[jb][1], p_reg[jb][2], p_reg[jb][3], b0, b1);
          ptx_mma_m16n8k16_bf16(
              accO[dt * 2 + 1][0], accO[dt * 2 + 1][1], accO[dt * 2 + 1][2], accO[dt * 2 + 1][3],
              p_reg[jb][0], p_reg[jb][1], p_reg[jb][2], p_reg[jb][3], b2, b3);
        }
      }
    }
  };

  if (S_pre > 0) {
    run_segment(
        ((b == 0) ? pre_K0_i8 : pre_K1_i8) + static_cast<size_t>(h) * static_cast<size_t>(S_pre_pad) * D,
        ((b == 0) ? pre_K0_sc : pre_K1_sc) + static_cast<size_t>(h) * static_cast<size_t>(S_pre_pad >> 6),
        ((b == 0) ? pre_V0 : pre_V1) + static_cast<size_t>(h) * static_cast<size_t>(S_pre) * D,
        S_pre);
    __syncthreads();
    const float* pm_base = (b == 0) ? pre_k_mean0 : pre_k_mean1;
    const float* pm_h = pm_base ? (pm_base + static_cast<size_t>(h) * D) : nullptr;
    const float* cm_h = cur_k_mean ? (cur_k_mean + bh * D) : nullptr;
    qi21_dit_k_smooth_boundary_shift(q_reg, q_scale, pm_h, cm_h, t, m0, m1);
  }
  run_segment(
      cur_K_i8 + bh * static_cast<size_t>(S_cur_k_pad) * D,
      cur_K_sc + bh * static_cast<size_t>(S_cur_k_pad >> 6),
      cur_V + bh * static_cast<size_t>(S_q) * D,
      S_q);

  const float qnan = __int_as_float(0x7fc00000);
  const float inv0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : qnan;
  const float inv1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : qnan;
  qi21_dit_sdpa_epilogue<OUT_MODE, BQ>(
      accO, inv0, inv1, nullptr, out_bf16, out_xq, out_xs, &sK[0][0],
      B, H, S_q, b, h, q_blk, q_warp, tid, warp, lane, g, t);
}
)cuda"
R"cuda(
// ============================================================================
// 3. SageAttention2 Split-KV: INT8-QK + Per-Ch FP8-PV, 0-Shuffle P-Pack!
//    (`qi21_dit_sdpa_sage2_i8_fp8<OUT_MODE>`)
//    sm_89+ / sm_120+ / sm_121a. 0 B spill, 8 warps (BQ=128, BK=128, D=128).
//    Single-body 2-segment Split-KV loop (prefix -> target) with exact
//    K-smoothing boundary shift and exact per-segment V_sc boundary rescale.
//    Grid: ((S_q + 127) / 128, H, B), Block: (256, 1, 1), Dynamic SMEM: 0 B.
// ============================================================================
template <int OUT_MODE>
__global__ __launch_bounds__(256, 1) void qi21_dit_sdpa_sage2_i8_fp8(
    const signed char* __restrict__ Q_i8,        // [B, H, S_q, 128]
    const float* __restrict__ Q_sc,              // [B, H, ceil(S_q/16)]
    const signed char* __restrict__ cur_K_i8,    // [B, H, S_cur_pad, 128] (perm-16)
    const float* __restrict__ cur_K_sc,          // [B, H, S_cur_pad / 64]
    const unsigned char* __restrict__ cur_VT8,   // [B, H, 128, S_cur_pad] (E4M3)
    const float* __restrict__ cur_V_sc,          // [B, H, 128]
    const signed char* __restrict__ pre_K0_i8,   // [1, H, S_pre0_pad, 128] or nullptr
    const float* __restrict__ pre_K0_sc,         // [1, H, S_pre0_pad / 64] or nullptr
    const unsigned char* __restrict__ pre_VT0,   // [1, H, 128, S_pre0_pad] or nullptr
    const float* __restrict__ pre_V0_sc,         // [1, H, 128] or nullptr
    const signed char* __restrict__ pre_K1_i8,   // [1, H, S_pre1_pad, 128] or nullptr
    const float* __restrict__ pre_K1_sc,         // [1, H, S_pre1_pad / 64] or nullptr
    const unsigned char* __restrict__ pre_VT1,   // [1, H, 128, S_pre1_pad] or nullptr
    const float* __restrict__ pre_V1_sc,         // [1, H, 128] or nullptr
    const float* __restrict__ pre_k_mean0,       // [1, H, 128] or nullptr
    const float* __restrict__ pre_k_mean1,       // [1, H, 128] or nullptr
    const float* __restrict__ cur_k_mean,        // [B, H, 128] or nullptr
    nv_bfloat16* __restrict__ out_bf16,
    void* __restrict__ out_xq,
    void* __restrict__ out_xs,
    int B,
    int H,
    int S_q,
    int S_cur_pad,
    int S_pre0,
    int S_pre0_pad,
    int S_pre1,
    int S_pre1_pad,
    float scale) {
#if !QI21_DIT_HAS_FP8_HW
  (void)Q_i8; (void)Q_sc; (void)cur_K_i8; (void)cur_K_sc; (void)cur_VT8; (void)cur_V_sc;
  (void)pre_K0_i8; (void)pre_K0_sc; (void)pre_VT0; (void)pre_V0_sc;
  (void)pre_K1_i8; (void)pre_K1_sc; (void)pre_VT1; (void)pre_V1_sc;
  (void)pre_k_mean0; (void)pre_k_mean1; (void)cur_k_mean;
  (void)out_bf16; (void)out_xq; (void)out_xs;
  (void)B; (void)H; (void)S_q; (void)S_cur_pad;
  (void)S_pre0; (void)S_pre0_pad; (void)S_pre1; (void)S_pre1_pad; (void)scale;
  __trap();
#else
  constexpr int D = 128;
  constexpr int BQ = 128;
  constexpr int BK = 128;
  constexpr int NT = 16;   // BK / 8
  constexpr int PV_K = 4;  // BK / 32
  constexpr int VT_C = 8;  // BK / 16

  const int q_blk = static_cast<int>(blockIdx.x) * BQ;
  const int h = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  if (q_blk >= S_q || S_q <= 0 || h >= H || b >= B) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g = lane >> 2;
  const int t = lane & 3;
  const int q_warp = q_blk + warp * 16;

  __shared__ alignas(128) uint4 sK[BK][8];     // 16 KB
  __shared__ alignas(128) uint4 sVT[D][VT_C];  // 16 KB (32 KB total)
  __shared__ float sVsc_final[D];              // 512 B

  const size_t bh = static_cast<size_t>(b) * static_cast<size_t>(H) + static_cast<size_t>(h);
  const int num_q16 = (S_q + 15) >> 4;
  const int q16 = q_warp >> 4;
  const float q_scale = (q16 < num_q16)
      ? (Q_sc[bh * static_cast<size_t>(num_q16) + q16] * scale * 1.4426950408889634f)
      : 0.0f;

  unsigned int q_reg[4][4];
  {
    const signed char* Q_bh = Q_i8 + bh * static_cast<size_t>(S_q) * D;
    const int r0 = q_warp + g;
    const int r1 = r0 + 8;
    const signed char* p0 = (r0 < S_q) ? (Q_bh + static_cast<size_t>(r0) * D + 4 * t) : nullptr;
    const signed char* p1 = (r1 < S_q) ? (Q_bh + static_cast<size_t>(r1) * D + 4 * t) : nullptr;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      q_reg[kt][0] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 32) : 0u;
      q_reg[kt][1] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 32) : 0u;
      q_reg[kt][2] = p0 ? *reinterpret_cast<const unsigned int*>(p0 + kt * 32 + 16) : 0u;
      q_reg[kt][3] = p1 ? *reinterpret_cast<const unsigned int*>(p1 + kt * 32 + 16) : 0u;
    }
  }

  float accO[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    accO[i][0] = accO[i][1] = accO[i][2] = accO[i][3] = 0.0f;
  }

  const float NEG_INF = __int_as_float(0xff800000);
  constexpr float LOG2_448 = 8.807354922057604f;
  float m0 = NEG_INF, m1 = NEG_INF, l0 = 0.0f, l1 = 0.0f;

  const int ld_k_r = (lane & 7) + ((lane >> 4) & 1) * 8;
  const int ld_k_c = (lane >> 3) & 1;

  const float* cur_vsc_h = cur_V_sc + bh * D;
  const int S_pre = (b == 0) ? S_pre0 : S_pre1;
  const int S_pre_pad = (b == 0) ? S_pre0_pad : S_pre1_pad;
  const float* pre_vsc_h =
      (S_pre > 0) ? (((b == 0) ? pre_V0_sc : pre_V1_sc) + static_cast<size_t>(h) * D) : nullptr;

  const float qnan = __int_as_float(0x7fc00000);
  if (tid < D) {
    const float cs = cur_vsc_h[tid];
    if (!pre_vsc_h) {
      sVsc_final[tid] = isfinite(cs) ? cs : qnan;
    } else {
      const float ps = pre_vsc_h[tid];
      sVsc_final[tid] = (!isfinite(cs) || !isfinite(ps))
          ? qnan
          : ((cs > 0.0f) ? cs : ps);
    }
  }

  auto run_segment = [&](const signed char* K_seg,
                         const float* K_sc_seg,
                         const unsigned char* VT_seg,
                         int S_seg,
                         int S_seg_pad) {
    const uint4* K_u4 = reinterpret_cast<const uint4*>(K_seg);
    const uint4* VT_u4 = reinterpret_cast<const uint4*>(VT_seg);
    const size_t vt_stride_u4 = static_cast<size_t>(S_seg_pad) >> 4;
    const int num_tiles = (S_seg + BK - 1) / BK;

    auto load_k = [&](int row0) {
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int c = idx & 7;
        ptx_cp_async16_cg(&sK[r][c ^ (r & 7)], K_u4 + static_cast<size_t>(row0 + r) * 8 + c);
      }
      ptx_cp_commit();
    };
    auto load_vt = [&](int tile_idx) {
      const size_t c0_u4 = static_cast<size_t>(tile_idx) * VT_C;
#pragma unroll
      for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int r = idx >> 3;
        const int c = idx & 7;
        ptx_cp_async16_cg(
            &sVT[r][c ^ (r & 7)], VT_u4 + static_cast<size_t>(r) * vt_stride_u4 + c0_u4 + c);
      }
      ptx_cp_commit();
    };

    load_k(0);
)cuda"
R"cuda(
#pragma unroll 1
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int k0 = tile * BK;
      ptx_cp_wait<0>();
      __syncthreads();
      load_vt(tile);

      int Si[NT][4];
#pragma unroll
      for (int j = 0; j < NT; ++j) Si[j][0] = Si[j][1] = Si[j][2] = Si[j][3] = 0;

#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
#pragma unroll
        for (int j = 0; j < NT; j += 2) {
          const int r = j * 8 + ld_k_r;
          const int c = kt * 2 + ld_k_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sK[r][c ^ (r & 7)]);
          ptx_mma_m16n8k32_s8(
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b0, b1,
              Si[j][0], Si[j][1], Si[j][2], Si[j][3]);
          ptx_mma_m16n8k32_s8(
              q_reg[kt][0], q_reg[kt][1], q_reg[kt][2], q_reg[kt][3], b2, b3,
              Si[j + 1][0], Si[j + 1][1], Si[j + 1][2], Si[j + 1][3]);
        }
      }

      const float sc_lo = q_scale * K_sc_seg[tile * 2];
      const float sc_hi = q_scale * K_sc_seg[tile * 2 + 1];
      const bool full = (k0 + BK <= S_seg);
      float S[NT][4];
      float rmax0 = NEG_INF, rmax1 = NEG_INF;
#pragma unroll
      for (int j = 0; j < NT; ++j) {
        const float sc = (j < 8) ? sc_lo : sc_hi;
        S[j][0] = static_cast<float>(Si[j][0]) * sc;
        S[j][1] = static_cast<float>(Si[j][1]) * sc;
        S[j][2] = static_cast<float>(Si[j][2]) * sc;
        S[j][3] = static_cast<float>(Si[j][3]) * sc;
        if (!full) {
          const int c0 = k0 + (j >> 1) * 16 + 4 * t + (j & 1) * 2;
          if (c0 >= S_seg)     { S[j][0] = NEG_INF; S[j][2] = NEG_INF; }
          if (c0 + 1 >= S_seg) { S[j][1] = NEG_INF; S[j][3] = NEG_INF; }
        }
        rmax0 = qi21_dit_fmax_nan(rmax0, qi21_dit_fmax_nan(S[j][0], S[j][1]));
        rmax1 = qi21_dit_fmax_nan(rmax1, qi21_dit_fmax_nan(S[j][2], S[j][3]));
      }
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
      rmax0 = qi21_dit_fmax_nan(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
      rmax1 = qi21_dit_fmax_nan(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));

      const float nm0 = qi21_dit_fmax_nan(m0, rmax0);
      const float nm1 = qi21_dit_fmax_nan(m1, rmax1);
      const float a0 = isnan(nm0)
          ? nm0
          : ((m0 > NEG_INF && nm0 > NEG_INF) ? ptx_ex2_approx_ftz(m0 - nm0) : 0.0f);
      const float a1 = isnan(nm1)
          ? nm1
          : ((m1 > NEG_INF && nm1 > NEG_INF) ? ptx_ex2_approx_ftz(m1 - nm1) : 0.0f);
      m0 = nm0;
      m1 = nm1;
      const float m0_s = (m0 == NEG_INF) ? 0.0f : (m0 - LOG2_448);
      const float m1_s = (m1 == NEG_INF) ? 0.0f : (m1 - LOG2_448);
)cuda"
R"cuda(
      // Zero-shuffle P -> m16n8k32 E4M3 A-fragment packing (448 cancels in accO / l).
      unsigned int p_reg[PV_K][4];
      float rsum0 = 0.0f, rsum1 = 0.0f;
#pragma unroll
      for (int pk = 0; pk < PV_K; ++pk) {
        const int j0 = pk * 4;
        unsigned short h00, h01, h02, h03, h10, h11, h12, h13;
        float e0, e1, e2, e3;

        e0 = ptx_ex2_approx_ftz(S[j0 + 0][0] - m0_s); e1 = ptx_ex2_approx_ftz(S[j0 + 0][1] - m0_s);
        e2 = ptx_ex2_approx_ftz(S[j0 + 0][2] - m1_s); e3 = ptx_ex2_approx_ftz(S[j0 + 0][3] - m1_s);
        rsum0 += e0 + e1; rsum1 += e2 + e3;
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h00) : "f"(e0), "f"(e1));
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h10) : "f"(e2), "f"(e3));

        e0 = ptx_ex2_approx_ftz(S[j0 + 1][0] - m0_s); e1 = ptx_ex2_approx_ftz(S[j0 + 1][1] - m0_s);
        e2 = ptx_ex2_approx_ftz(S[j0 + 1][2] - m1_s); e3 = ptx_ex2_approx_ftz(S[j0 + 1][3] - m1_s);
        rsum0 += e0 + e1; rsum1 += e2 + e3;
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h01) : "f"(e0), "f"(e1));
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h11) : "f"(e2), "f"(e3));

        e0 = ptx_ex2_approx_ftz(S[j0 + 2][0] - m0_s); e1 = ptx_ex2_approx_ftz(S[j0 + 2][1] - m0_s);
        e2 = ptx_ex2_approx_ftz(S[j0 + 2][2] - m1_s); e3 = ptx_ex2_approx_ftz(S[j0 + 2][3] - m1_s);
        rsum0 += e0 + e1; rsum1 += e2 + e3;
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h02) : "f"(e0), "f"(e1));
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h12) : "f"(e2), "f"(e3));

        e0 = ptx_ex2_approx_ftz(S[j0 + 3][0] - m0_s); e1 = ptx_ex2_approx_ftz(S[j0 + 3][1] - m0_s);
        e2 = ptx_ex2_approx_ftz(S[j0 + 3][2] - m1_s); e3 = ptx_ex2_approx_ftz(S[j0 + 3][3] - m1_s);
        rsum0 += e0 + e1; rsum1 += e2 + e3;
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h03) : "f"(e0), "f"(e1));
        asm("{ cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1; }" : "=h"(h13) : "f"(e2), "f"(e3));

        p_reg[pk][0] = static_cast<unsigned int>(h00) | (static_cast<unsigned int>(h01) << 16);
        p_reg[pk][1] = static_cast<unsigned int>(h10) | (static_cast<unsigned int>(h11) << 16);
        p_reg[pk][2] = static_cast<unsigned int>(h02) | (static_cast<unsigned int>(h03) << 16);
        p_reg[pk][3] = static_cast<unsigned int>(h12) | (static_cast<unsigned int>(h13) << 16);
      }
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 1);
      rsum0 += __shfl_xor_sync(0xffffffffu, rsum0, 2);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 1);
      rsum1 += __shfl_xor_sync(0xffffffffu, rsum1, 2);
      l0 = l0 * a0 + rsum0;
      l1 = l1 * a1 + rsum1;
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        accO[i][0] *= a0; accO[i][1] *= a0;
        accO[i][2] *= a1; accO[i][3] *= a1;
      }

      ptx_cp_wait<0>();
      __syncthreads();
      if (tile + 1 < num_tiles) {
        load_k((tile + 1) * BK);
      }

#pragma unroll
      for (int pk = 0; pk < PV_K; ++pk) {
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
          const int r = dt * 16 + ld_k_r;
          const int c = pk * 2 + ld_k_c;
          unsigned int b0, b1, b2, b3;
          ptx_ldmatrix_x4(b0, b1, b2, b3, &sVT[r][c ^ (r & 7)]);
          qi21_dit_mma_m16n8k32_fp8(
              accO[dt * 2][0], accO[dt * 2][1], accO[dt * 2][2], accO[dt * 2][3],
              p_reg[pk][0], p_reg[pk][1], p_reg[pk][2], p_reg[pk][3], b0, b1);
          qi21_dit_mma_m16n8k32_fp8(
              accO[dt * 2 + 1][0], accO[dt * 2 + 1][1], accO[dt * 2 + 1][2], accO[dt * 2 + 1][3],
              p_reg[pk][0], p_reg[pk][1], p_reg[pk][2], p_reg[pk][3], b2, b3);
        }
      }
    }
  };

  if (S_pre > 0) {
    run_segment(
        ((b == 0) ? pre_K0_i8 : pre_K1_i8) + static_cast<size_t>(h) * static_cast<size_t>(S_pre_pad) * D,
        ((b == 0) ? pre_K0_sc : pre_K1_sc) + static_cast<size_t>(h) * static_cast<size_t>(S_pre_pad >> 6),
        ((b == 0) ? pre_VT0 : pre_VT1) + static_cast<size_t>(h) * D * static_cast<size_t>(S_pre_pad),
        S_pre, S_pre_pad);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d0 = i * 8 + 2 * t;
      const float cs0 = cur_vsc_h[d0], cs1 = cur_vsc_h[d0 + 1];
      const float ps0 = pre_vsc_h[d0], ps1 = pre_vsc_h[d0 + 1];
      const float r0_sc = (!isfinite(cs0) || !isfinite(ps0))
          ? qnan
          : ((cs0 > 0.0f) ? (ps0 / cs0) : 1.0f);
      const float r1_sc = (!isfinite(cs1) || !isfinite(ps1))
          ? qnan
          : ((cs1 > 0.0f) ? (ps1 / cs1) : 1.0f);
      accO[i][0] *= r0_sc; accO[i][1] *= r1_sc;
      accO[i][2] *= r0_sc; accO[i][3] *= r1_sc;
    }
    const float* pm_base = (b == 0) ? pre_k_mean0 : pre_k_mean1;
    const float* pm_h = pm_base ? (pm_base + static_cast<size_t>(h) * D) : nullptr;
    const float* cm_h = cur_k_mean ? (cur_k_mean + bh * D) : nullptr;
    qi21_dit_k_smooth_boundary_shift(q_reg, q_scale, pm_h, cm_h, t, m0, m1);
  }
  run_segment(
      cur_K_i8 + bh * static_cast<size_t>(S_cur_pad) * D,
      cur_K_sc + bh * static_cast<size_t>(S_cur_pad >> 6),
      cur_VT8 + bh * D * static_cast<size_t>(S_cur_pad),
      S_q, S_cur_pad);

  const float inv0 = (l0 > 0.0f && isfinite(l0)) ? (1.0f / l0) : qnan;
  const float inv1 = (l1 > 0.0f && isfinite(l1)) ? (1.0f / l1) : qnan;
  qi21_dit_sdpa_epilogue<OUT_MODE, BQ>(
      accO, inv0, inv1, sVsc_final, out_bf16, out_xq, out_xs, &sK[0][0],
      B, H, S_q, b, h, q_blk, q_warp, tid, warp, lane, g, t);
#endif
}
)cuda"
