R"cuda(
#include <cuda_bf16.h>

// ============================================================================
// Custom CUDA VAE BF16 NHWC Conv2d Kernels (sm_80+, 0 B workspace, 0 B spill)
// Prepended with `cuda/ptx_helpers.cu.inc` via C++ string literal concatenation.
//
// Kernels:
//   1. `qi21_vae_conv2d_3x3_bf16<bool HAS_BIAS, bool HAS_RESIDUAL>`:
//      2D-halo implicit-GEMM 3x3 stride-1 pad-1 NHWC BF16 Tensor-Core conv.
//      x: [B, H, W, C_in], w: [C_out, 3, 3, C_in] (OHWI),
//      bias: [C_out] (ignored if !HAS_BIAS), residual: [B, H, W, C_out] (if HAS_RESIDUAL),
//      out: [B, H, W, C_out].
//      Preconditions: C_in >= 16 && C_in % 16 == 0, C_out >= 16 && C_out % 16 == 0,
//                     16-byte aligned pointers, B >= 1, H >= 1, W >= 1.
//      Launch: grid = ((C_out + 143) / 144, (W + 31) / 32, B * ((H + 3) / 4)),
//              block = (192, 1, 1), dynamic_smem = 0 (static 44,544 B <= 48 KB).
//
//   2. `qi21_vae_upsample2x_conv2d_3x3_bf16<bool HAS_BIAS>`:
//      Fused nearest-neighbor 2x upsample + 3x3 stride-1 pad-1 NHWC BF16 conv
//      with on-the-fly 4-phase folding from raw [C_out, 3, 3, C_in] weights
//      (0 B upsampled buffer, 0 B pre-folded weights, 0 B workspace).
//      x: [B, H_in, W_in, C_in], w: [C_out, 3, 3, C_in], bias: [C_out],
//      out: [B, 2 * H_in, 2 * W_in, C_out].
//      Preconditions: C_in >= 16 && C_in % 16 == 0, C_out >= 16 && C_out % 16 == 0,
//                     16-byte aligned pointers, B >= 1, H_in >= 1, W_in >= 1.
//      Launch: grid = ((C_out + 63) / 64, (W_in + 15) / 16, B * ((H_in + 3) / 4)),
//              block = (256, 1, 1), dynamic_smem = 0 (static 30,208 B <= 48 KB).
//
//   3. `qi21_vae_conv2d_3x3_small_out_bf16<bool HAS_BIAS>`:
//      Direct register-tiled 3x3 stride-1 pad-1 NHWC BF16 conv for small C_out
//      (e.g. VAE conv_out 144 -> 4; supports arbitrary 1 <= C_out <= 16, C_in % 8 == 0).
//      Optional clamp(-1.0f, 1.0f) when `clamp_unit != 0`.
//      Launch: grid = ((W + 31) / 32, (H + 7) / 8, B),
//              block = (256, 1, 1), dynamic_smem = 0 (static 26,368 B <= 48 KB).
// ============================================================================

template <bool HAS_BIAS, bool HAS_RESIDUAL>
__global__ __launch_bounds__(192, 2) void qi21_vae_conv2d_3x3_bf16(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    const nv_bfloat16* __restrict__ bias,
    const nv_bfloat16* __restrict__ residual,
    nv_bfloat16* __restrict__ out,
    int B, int H, int W, int C_in, int C_out) {
  constexpr int BH = 4;
  constexpr int BW = 32;
  constexpr int HH = BH + 2; // 6
  constexpr int HW = BW + 2; // 34
  constexpr int HALO_PIX = HH * HW; // 204
  constexpr int BN = 144;

  const int oc0 = static_cast<int>(blockIdx.x) * BN;
  const int ow0 = static_cast<int>(blockIdx.y) * BW;
  const int n_bh = (H + BH - 1) / BH;
  const int b = static_cast<int>(blockIdx.z) / n_bh;
  const int oh0 = (static_cast<int>(blockIdx.z) - b * n_bh) * BH;
  if (b >= B || oc0 >= C_out || ow0 >= W || oh0 >= H) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp / 3;       // 0..1 (2 output rows each)
  const int wn = warp - wm * 3;  // 0..2 (48 output channels each)
  const int g = lane >> 2;       // 0..7
  const int t = lane & 3;        // 0..3

  // 2 * 204 * 64 + 2 * 144 * 64 = 26,112 + 18,432 = 44,544 B (<= 48 KB)
  union Smem {
    struct {
      uint4 s_x[2][HALO_PIX][4];
      uint4 s_w[2][BN][4];
    } pipe;
    float s_out_f32[64][BN + 4];         // 37,888 B <= 44,544 B
    nv_bfloat16 s_out_bf16[128][BN + 8]; // 38,912 B <= 44,544 B
  };
  __shared__ Smem sm;

  const int c_in_u4 = C_in >> 3;
  const size_t x_b_off = static_cast<size_t>(b) * H * W * c_in_u4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + x_b_off;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const size_t w_oc_stride_u4 = static_cast<size_t>(9) * c_in_u4;
  const int num_ci = (C_in + 31) >> 5;
  const bool interior =
      (oh0 >= 1) && (oh0 + BH < H) && (ow0 >= 1) && (ow0 + BW < W);

  auto cp_load_halo = [&](int st, int ci_blk) {
    const int ci_u4 = ci_blk * 4;
    const bool full_c = (ci_u4 + 4 <= c_in_u4);
    if (interior && full_c) {
      const uint4* x_top =
          x_u4 + (static_cast<size_t>(oh0 - 1) * W + (ow0 - 1)) * c_in_u4 + ci_u4;
#pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int v = tid + it * 192;
        if (v < HALO_PIX * 4) {
          const int p = v >> 2;
          const int c = v & 3;
          const int hy = (p * 1928) >> 16; // floor(p / 34) for p in [0, 203]
          const int hx = p - hy * HW;
          ptx_cp_async16_cg(
              &sm.pipe.s_x[st][p][c ^ ((p >> 1) & 3)],
              x_top + (static_cast<size_t>(hy) * W + hx) * c_in_u4 + c);
        }
      }
    } else {
#pragma unroll
      for (int it = 0; it < 5; ++it) {
        const int v = tid + it * 192;
        if (v < HALO_PIX * 4) {
          const int p = v >> 2;
          const int c = v & 3;
          const int hy = (p * 1928) >> 16;
          const int hx = p - hy * HW;
          const int ih = oh0 + hy - 1;
          const int iw = ow0 + hx - 1;
          const bool ok =
              (ih >= 0 && ih < H && iw >= 0 && iw < W && (ci_u4 + c < c_in_u4));
          const uint4* xp = ok
              ? (x_u4 + (static_cast<size_t>(ih) * W + iw) * c_in_u4 + ci_u4 + c)
              : x_u4;
          ptx_cp_async16_cg_zfill(&sm.pipe.s_x[st][p][c ^ ((p >> 1) & 3)], xp, ok);
        }
      }
    }
  };

  auto cp_load_w = [&](int st, int ci_blk, int tap) {
    const int ci_u4 = ci_blk * 4;
    const size_t tap_off = static_cast<size_t>(tap) * c_in_u4 + ci_u4;
    const bool full_n = (oc0 + BN <= C_out);
    const bool full_c = (ci_u4 + 4 <= c_in_u4);
    if (full_n && full_c) {
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int v = tid + it * 192; // 0..575 exact
        const int n = v >> 2;
        const int c = v & 3;
        ptx_cp_async16_cg(
            &sm.pipe.s_w[st][n][c ^ ((n >> 1) & 3)],
            w_u4 + static_cast<size_t>(oc0 + n) * w_oc_stride_u4 + tap_off + c);
      }
    } else {
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int v = tid + it * 192;
        const int n = v >> 2;
        const int c = v & 3;
        const int gn = oc0 + n;
        const bool ok = (gn < C_out) && (ci_u4 + c < c_in_u4);
        const uint4* wp = ok
            ? (w_u4 + static_cast<size_t>(gn) * w_oc_stride_u4 + tap_off + c)
            : w_u4;
        ptx_cp_async16_cg_zfill(&sm.pipe.s_w[st][n][c ^ ((n >> 1) & 3)], wp, ok);
      }
    }
  };

  float acc[4][6][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.0f;
    }
  }

  cp_load_halo(0, 0);
  cp_load_w(0, 0, 0);
  ptx_cp_commit();
)cuda"
R"cuda(
  const int ld_a_off = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r0 = wn * 48 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

  for (int ci = 0; ci < num_ci; ++ci) {
    const int x_cur = ci & 1;
    const int x_nxt = x_cur ^ 1;
    const bool has_ks1 = ((ci + 1) * 32 <= C_in);

#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const int w_cur = (ci * 9 + tap) & 1;
      const int w_nxt = w_cur ^ 1;
      const int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
      const int kx = tap - ky * 3;

      ptx_cp_wait<0>();
      __syncthreads();

      if (tap + 1 < 9) {
        cp_load_w(w_nxt, ci, tap + 1);
        ptx_cp_commit();
      } else if (ci + 1 < num_ci) {
        cp_load_halo(x_nxt, ci + 1);
        cp_load_w(w_nxt, ci + 1, 0);
        ptx_cp_commit();
      }

      const int p_row0 = (wm * 2 + ky) * HW + kx + ld_a_off;
      const int p_row1 = p_row0 + HW;
      const int ps[4] = {p_row0, p_row0 + 16, p_row1, p_row1 + 16};

      auto run_ks = [&](int ks) {
        unsigned int bf[6][2];
#pragma unroll
        for (int jp = 0; jp < 3; ++jp) {
          const int br = ld_b_r0 + jp * 16;
          ptx_ldmatrix_x4(
              bf[2 * jp][0], bf[2 * jp][1],
              bf[2 * jp + 1][0], bf[2 * jp + 1][1],
              &sm.pipe.s_w[w_cur][br][(ks * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
        }
        unsigned int af[2][4];
        ptx_ldmatrix_x4(
            af[0][0], af[0][1], af[0][2], af[0][3],
            &sm.pipe.s_x[x_cur][ps[0]][(ks * 2 + ld_a_c) ^ ((ps[0] >> 1) & 3)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i + 1 < 4) {
            const int pn = ps[i + 1];
            ptx_ldmatrix_x4(
                af[(i + 1) & 1][0], af[(i + 1) & 1][1],
                af[(i + 1) & 1][2], af[(i + 1) & 1][3],
                &sm.pipe.s_x[x_cur][pn][(ks * 2 + ld_a_c) ^ ((pn >> 1) & 3)]);
          }
          const int ca = i & 1;
#pragma unroll
          for (int j = 0; j < 6; ++j) {
            ptx_mma_m16n8k16_bf16_v(
                acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf[j][0], bf[j][1]);
          }
        }
      };

      run_ks(0);
      if (has_ks1) {
        run_ks(1);
      }
    }
  }
  ptx_cp_wait<0>();

  if constexpr (HAS_BIAS) {
#pragma unroll
    for (int j = 0; j < 6; ++j) {
      const int c0 = oc0 + wn * 48 + j * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (c0 < C_out) {
        const float2 bf = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(bias + c0));
        b0 = bf.x;
        b1 = bf.y;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[i][j][0] += b0;
        acc[i][j][1] += b1;
        acc[i][j][2] += b0;
        acc[i][j][3] += b1;
      }
    }
  }

  const int c_out_u4 = C_out >> 3;
  const size_t out_b_off = static_cast<size_t>(b) * H * W * c_out_u4;
  uint4* out_u4 = reinterpret_cast<uint4*>(out) + out_b_off;

  if constexpr (!HAS_RESIDUAL) {
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int ry = i >> 1;
      const int wh = i & 1;
      const int pix0 = (wm * 2 + ry) * BW + wh * 16 + g;
      const int pix1 = pix0 + 8;
#pragma unroll
      for (int j = 0; j < 6; ++j) {
        const int cl = wn * 48 + j * 8 + 2 * t;
        *reinterpret_cast<__nv_bfloat162*>(&sm.s_out_bf16[pix0][cl]) =
            __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
        *reinterpret_cast<__nv_bfloat162*>(&sm.s_out_bf16[pix1][cl]) =
            __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 12; ++it) {
      const int v = tid + it * 192;
      const int pix = (v * 3641) >> 16; // floor(v / 18) for v in [0, 2303]
      const int c8 = v - pix * 18;
      const int gh = oh0 + (pix >> 5);
      const int gw = ow0 + (pix & 31);
      const int gc8 = (oc0 >> 3) + c8;
      if (gh < H && gw < W && gc8 < c_out_u4) {
        out_u4[(static_cast<size_t>(gh) * W + gw) * c_out_u4 + gc8] =
            *reinterpret_cast<const uint4*>(&sm.s_out_bf16[pix][c8 * 8]);
      }
    }
  } else {
    const uint4* res_u4 = reinterpret_cast<const uint4*>(residual) + out_b_off;
#pragma unroll
    for (int hm = 0; hm < 2; ++hm) {
      __syncthreads();
      if (wm == hm) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int ry = i >> 1;
          const int wh = i & 1;
          const int pix0 = ry * BW + wh * 16 + g;
          const int pix1 = pix0 + 8;
#pragma unroll
          for (int j = 0; j < 6; ++j) {
            const int cl = wn * 48 + j * 8 + 2 * t;
            sm.s_out_f32[pix0][cl]     = acc[i][j][0];
            sm.s_out_f32[pix0][cl + 1] = acc[i][j][1];
            sm.s_out_f32[pix1][cl]     = acc[i][j][2];
            sm.s_out_f32[pix1][cl + 1] = acc[i][j][3];
          }
        }
      }
      __syncthreads();
#pragma unroll
      for (int it = 0; it < 6; ++it) {
        const int v = tid + it * 192;
        const int pix = (v * 3641) >> 16;
        const int c8 = v - pix * 18;
        const int gh = oh0 + hm * 2 + (pix >> 5);
        const int gw = ow0 + (pix & 31);
        const int gc8 = (oc0 >> 3) + c8;
        if (gh < H && gw < W && gc8 < c_out_u4) {
          const size_t goff = (static_cast<size_t>(gh) * W + gw) * c_out_u4 + gc8;
          const uint4 rv = res_u4[goff];
          const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&rv);
          const float* fp = &sm.s_out_f32[pix][c8 * 8];
          uint4 ov;
          __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 rf = __bfloat1622float2(rp[k]);
            op[k] = __floats2bfloat162_rn(fp[2 * k] + rf.x, fp[2 * k + 1] + rf.y);
          }
          out_u4[goff] = ov;
        }
      }
    }
  }
}
)cuda"
R"cuda(
__device__ __forceinline__ uint4 qi21_bf16_add_u4_2(uint4 a, uint4 b) {
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
  uint4 r;
  __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 af = __bfloat1622float2(ap[k]);
    const float2 bf = __bfloat1622float2(bp[k]);
    rp[k] = __floats2bfloat162_rn(af.x + bf.x, af.y + bf.y);
  }
  return r;
}

__device__ __forceinline__ uint4 qi21_bf16_add_u4_4(
    uint4 a, uint4 b, uint4 c, uint4 d) {
  const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&b);
  const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&c);
  const __nv_bfloat162* dp = reinterpret_cast<const __nv_bfloat162*>(&d);
  uint4 r;
  __nv_bfloat162* rp = reinterpret_cast<__nv_bfloat162*>(&r);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 af = __bfloat1622float2(ap[k]);
    const float2 bf = __bfloat1622float2(bp[k]);
    const float2 cf = __bfloat1622float2(cp[k]);
    const float2 df = __bfloat1622float2(dp[k]);
    rp[k] = __floats2bfloat162_rn(
        (af.x + bf.x) + (cf.x + df.x),
        (af.y + bf.y) + (cf.y + df.y));
  }
  return r;
}

template <bool HAS_BIAS>
__global__ __launch_bounds__(256, 2) void qi21_vae_upsample2x_conv2d_3x3_bf16(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    const nv_bfloat16* __restrict__ bias,
    nv_bfloat16* __restrict__ out,
    int B, int H_in, int W_in, int C_in, int C_out) {
  constexpr int BH_IN = 4;
  constexpr int BW_IN = 16;
  constexpr int HH = BH_IN + 2; // 6
  constexpr int HW = BW_IN + 2; // 18
  constexpr int HALO_PIX = HH * HW; // 108
  constexpr int BN = 64;

  const int oc0 = static_cast<int>(blockIdx.x) * BN;
  const int iw0 = static_cast<int>(blockIdx.y) * BW_IN;
  const int n_bh = (H_in + BH_IN - 1) / BH_IN;
  const int b = static_cast<int>(blockIdx.z) / n_bh;
  const int ih0 = (static_cast<int>(blockIdx.z) - b * n_bh) * BH_IN;
  if (b >= B || oc0 >= C_out || iw0 >= W_in || ih0 >= H_in) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;   // 0..7 (4 phases x 2 N-warps)
  const int lane = tid & 31;
  const int phase = warp >> 1; // 0..3
  const int wn = warp & 1;     // 0..1: 32 output channels each
  const int py = phase >> 1;
  const int px = phase & 1;
  const int g = lane >> 2;
  const int t = lane & 3;

  // 2 * 108 * 64 + 4 * 64 * 64 = 13,824 + 16,384 = 30,208 B (<= 48 KB)
  union Smem {
    struct {
      uint4 s_x[2][HALO_PIX][4];
      uint4 s_w[4][BN][4];
    } pipe;
    nv_bfloat16 s_out[BH_IN * 2 * BW_IN][BN + 8]; // 128 * 72 * 2 = 18,432 B
  };
  __shared__ Smem sm;

  const int c_in_u4 = C_in >> 3;
  const size_t x_b_off = static_cast<size_t>(b) * H_in * W_in * c_in_u4;
  const uint4* x_u4 = reinterpret_cast<const uint4*>(x) + x_b_off;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const size_t w_oc_stride_u4 = static_cast<size_t>(9) * c_in_u4;
  const int num_ci = (C_in + 31) >> 5;
  const bool interior =
      (ih0 >= 1) && (ih0 + BH_IN < H_in) && (iw0 >= 1) && (iw0 + BW_IN < W_in);

  auto cp_load_halo = [&](int st, int ci_blk) {
    const int ci_u4 = ci_blk * 4;
    const bool full_c = (ci_u4 + 4 <= c_in_u4);
    if (interior && full_c) {
      const uint4* x_top =
          x_u4 + (static_cast<size_t>(ih0 - 1) * W_in + (iw0 - 1)) * c_in_u4 + ci_u4;
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int v = tid + it * 256;
        if (v < HALO_PIX * 4) {
          const int p = v >> 2;
          const int c = v & 3;
          const int hy = (p * 3641) >> 16; // floor(p / 18) for p in [0, 107]
          const int hx = p - hy * HW;
          ptx_cp_async16_cg(
              &sm.pipe.s_x[st][p][c ^ ((p >> 1) & 3)],
              x_top + (static_cast<size_t>(hy) * W_in + hx) * c_in_u4 + c);
        }
      }
    } else {
#pragma unroll
      for (int it = 0; it < 2; ++it) {
        const int v = tid + it * 256;
        if (v < HALO_PIX * 4) {
          const int p = v >> 2;
          const int c = v & 3;
          const int hy = (p * 3641) >> 16;
          const int hx = p - hy * HW;
          const int ih = ih0 + hy - 1;
          const int iw = iw0 + hx - 1;
          const bool ok =
              (ih >= 0 && ih < H_in && iw >= 0 && iw < W_in && (ci_u4 + c < c_in_u4));
          const uint4* xp = ok
              ? (x_u4 + (static_cast<size_t>(ih) * W_in + iw) * c_in_u4 + ci_u4 + c)
              : x_u4;
          ptx_cp_async16_cg_zfill(&sm.pipe.s_x[st][p][c ^ ((p >> 1) & 3)], xp, ok);
        }
      }
    }
    ptx_cp_commit();
  };

  auto load_folded_w_tap = [&](int ci_blk, int tap4) {
    const int ci_u4 = ci_blk * 4;
    const int n = tid >> 2;
    const int c = tid & 3;
    const int gn = oc0 + n;
    const int c_swz = c ^ ((n >> 1) & 3);
    const uint4 z = make_uint4(0, 0, 0, 0);
    if (gn < C_out && ci_u4 + c < c_in_u4) {
      const uint4* wb = w_u4 + static_cast<size_t>(gn) * w_oc_stride_u4 + ci_u4 + c;
      if (tap4 == 0) {
        const uint4 w00 = wb[0 * c_in_u4];
        const uint4 w01 = wb[1 * c_in_u4];
        const uint4 w10 = wb[3 * c_in_u4];
        const uint4 w11 = wb[4 * c_in_u4];
        sm.pipe.s_w[0][n][c_swz] = w00;
        sm.pipe.s_w[1][n][c_swz] = qi21_bf16_add_u4_2(w00, w01);
        sm.pipe.s_w[2][n][c_swz] = qi21_bf16_add_u4_2(w00, w10);
        sm.pipe.s_w[3][n][c_swz] = qi21_bf16_add_u4_4(w00, w01, w10, w11);
      } else if (tap4 == 1) {
        const uint4 w01 = wb[1 * c_in_u4];
        const uint4 w02 = wb[2 * c_in_u4];
        const uint4 w11 = wb[4 * c_in_u4];
        const uint4 w12 = wb[5 * c_in_u4];
        sm.pipe.s_w[0][n][c_swz] = qi21_bf16_add_u4_2(w01, w02);
        sm.pipe.s_w[1][n][c_swz] = w02;
        sm.pipe.s_w[2][n][c_swz] = qi21_bf16_add_u4_4(w01, w02, w11, w12);
        sm.pipe.s_w[3][n][c_swz] = qi21_bf16_add_u4_2(w02, w12);
      } else if (tap4 == 2) {
        const uint4 w10 = wb[3 * c_in_u4];
        const uint4 w11 = wb[4 * c_in_u4];
        const uint4 w20 = wb[6 * c_in_u4];
        const uint4 w21 = wb[7 * c_in_u4];
        sm.pipe.s_w[0][n][c_swz] = qi21_bf16_add_u4_2(w10, w20);
        sm.pipe.s_w[1][n][c_swz] = qi21_bf16_add_u4_4(w10, w11, w20, w21);
        sm.pipe.s_w[2][n][c_swz] = w20;
        sm.pipe.s_w[3][n][c_swz] = qi21_bf16_add_u4_2(w20, w21);
      } else {
        const uint4 w11 = wb[4 * c_in_u4];
        const uint4 w12 = wb[5 * c_in_u4];
        const uint4 w21 = wb[7 * c_in_u4];
        const uint4 w22 = wb[8 * c_in_u4];
        sm.pipe.s_w[0][n][c_swz] = qi21_bf16_add_u4_4(w11, w12, w21, w22);
        sm.pipe.s_w[1][n][c_swz] = qi21_bf16_add_u4_2(w12, w22);
        sm.pipe.s_w[2][n][c_swz] = qi21_bf16_add_u4_2(w21, w22);
        sm.pipe.s_w[3][n][c_swz] = w22;
      }
    } else {
      sm.pipe.s_w[0][n][c_swz] = z;
      sm.pipe.s_w[1][n][c_swz] = z;
      sm.pipe.s_w[2][n][c_swz] = z;
      sm.pipe.s_w[3][n][c_swz] = z;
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

  cp_load_halo(0, 0);
)cuda"
R"cuda(
  const int ld_a_off = (lane & 7) + ((lane >> 3) & 1) * 8;
  const int ld_a_c = lane >> 4;
  const int ld_b_r0 = wn * 32 + (lane & 7) + (lane >> 4) * 8;
  const int ld_b_c = (lane >> 3) & 1;

  for (int ci = 0; ci < num_ci; ++ci) {
    const int x_cur = ci & 1;
    const int x_nxt = x_cur ^ 1;
    const bool has_ks1 = ((ci + 1) * 32 <= C_in);

    ptx_cp_wait<0>();
    __syncthreads();
    if (ci + 1 < num_ci) {
      cp_load_halo(x_nxt, ci + 1);
    }

#pragma unroll 1
    for (int tap4 = 0; tap4 < 4; ++tap4) {
      const int ty = tap4 >> 1;
      const int tx = tap4 & 1;
      if (tap4 > 0) {
        __syncthreads();
      }
      load_folded_w_tap(ci, tap4);
      __syncthreads();

      const int p_base = (py + ty) * HW + (px + tx) + ld_a_off;

      auto run_ks = [&](int ks) {
        unsigned int bf[4][2];
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
          const int br = ld_b_r0 + jp * 16;
          ptx_ldmatrix_x4(
              bf[2 * jp][0], bf[2 * jp][1],
              bf[2 * jp + 1][0], bf[2 * jp + 1][1],
              &sm.pipe.s_w[phase][br][(ks * 2 + ld_b_c) ^ ((br >> 1) & 3)]);
        }
        unsigned int af[2][4];
        ptx_ldmatrix_x4(
            af[0][0], af[0][1], af[0][2], af[0][3],
            &sm.pipe.s_x[x_cur][p_base][(ks * 2 + ld_a_c) ^ ((p_base >> 1) & 3)]);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (i + 1 < 4) {
            const int pn = p_base + (i + 1) * HW;
            ptx_ldmatrix_x4(
                af[(i + 1) & 1][0], af[(i + 1) & 1][1],
                af[(i + 1) & 1][2], af[(i + 1) & 1][3],
                &sm.pipe.s_x[x_cur][pn][(ks * 2 + ld_a_c) ^ ((pn >> 1) & 3)]);
          }
          const int ca = i & 1;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            ptx_mma_m16n8k16_bf16_v(
                acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3],
                af[ca][0], af[ca][1], af[ca][2], af[ca][3], bf[j][0], bf[j][1]);
          }
        }
      };

      run_ks(0);
      if (has_ks1) {
        run_ks(1);
      }
    }
  }
  ptx_cp_wait<0>();

  if constexpr (HAS_BIAS) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c0 = oc0 + wn * 32 + j * 8 + 2 * t;
      float b0 = 0.0f, b1 = 0.0f;
      if (c0 < C_out) {
        const float2 bf = __bfloat1622float2(
            *reinterpret_cast<const __nv_bfloat162*>(bias + c0));
        b0 = bf.x;
        b1 = bf.y;
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        acc[i][j][0] += b0;
        acc[i][j][1] += b1;
        acc[i][j][2] += b0;
        acc[i][j][3] += b1;
      }
    }
  }

  const int H_out = H_in * 2;
  const int W_out = W_in * 2;
  const int c_out_u4 = C_out >> 3;
  uint4* out_u4 = reinterpret_cast<uint4*>(out) +
      static_cast<size_t>(b) * H_out * W_out * c_out_u4;

#pragma unroll
  for (int py_pass = 0; py_pass < 2; ++py_pass) {
    __syncthreads();
    if (py == py_pass) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int pix0 = i * (BW_IN * 2) + g * 2 + px;
        const int pix1 = i * (BW_IN * 2) + (g + 8) * 2 + px;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int cl = wn * 32 + j * 8 + 2 * t;
          *reinterpret_cast<__nv_bfloat162*>(&sm.s_out[pix0][cl]) =
              __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
          *reinterpret_cast<__nv_bfloat162*>(&sm.s_out[pix1][cl]) =
              __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
        }
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int v = tid + it * 256;
      const int pix = v >> 3;
      const int c8 = v & 7;
      const int ry = pix >> 5;
      const int rx = pix & 31;
      const int gh = (ih0 + ry) * 2 + py_pass;
      const int gw = iw0 * 2 + rx;
      const int gc8 = (oc0 >> 3) + c8;
      if (gh < H_out && gw < W_out && gc8 < c_out_u4) {
        out_u4[(static_cast<size_t>(gh) * W_out + gw) * c_out_u4 + gc8] =
            *reinterpret_cast<const uint4*>(&sm.s_out[pix][c8 * 8]);
      }
    }
  }
}
)cuda"
R"cuda(
__device__ __forceinline__ float qi21_dot8_bf16_u4(uint4 xv, uint4 wv, float a) {
  const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
  const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 xf = __bfloat1622float2(xp[k]);
    const float2 wf = __bfloat1622float2(wp[k]);
    a = fmaf(xf.x, wf.x, a);
    a = fmaf(xf.y, wf.y, a);
  }
  return a;
}

template <bool HAS_BIAS>
__global__ __launch_bounds__(256, 3) void qi21_vae_conv2d_3x3_small_out_bf16(
    const nv_bfloat16* __restrict__ x,
    const nv_bfloat16* __restrict__ w,
    const nv_bfloat16* __restrict__ bias,
    nv_bfloat16* __restrict__ out,
    int B, int H, int W, int C_in, int C_out, int clamp_unit) {
  constexpr int BH = 8;
  constexpr int BW = 32;
  constexpr int HH = BH + 2; // 10
  constexpr int HW = BW + 2; // 34
  constexpr int HALO_PIX = HH * HW; // 340

  const int ow0 = static_cast<int>(blockIdx.x) * BW;
  const int oh0 = static_cast<int>(blockIdx.y) * BH;
  const int b = static_cast<int>(blockIdx.z);
  if (b >= B || ow0 >= W || oh0 >= H) {
    return;
  }

  const int tid = static_cast<int>(threadIdx.x);
  const int ly = tid >> 5;
  const int lx = tid & 31;

  __shared__ uint4 s_x[2][HALO_PIX][2]; // 21,760 B
  __shared__ uint4 s_w[16][9][2];       //  4,608 B

  const int c_in_u4 = C_in >> 3;
  const uint4* x_u4 =
      reinterpret_cast<const uint4*>(x) + static_cast<size_t>(b) * H * W * c_in_u4;
  const uint4* w_u4 = reinterpret_cast<const uint4*>(w);
  const size_t w_oc_stride_u4 = static_cast<size_t>(9) * c_in_u4;
  const int num_ci = (C_in + 15) >> 4;
  const bool interior =
      (oh0 >= 1) && (oh0 + BH < H) && (ow0 >= 1) && (ow0 + BW < W);

  auto cp_load_halo = [&](int st, int ci_blk) {
    const int ci_u4 = ci_blk * 2;
    const bool full_c = (ci_u4 + 2 <= c_in_u4);
    if (interior && full_c) {
      const uint4* x_top =
          x_u4 + (static_cast<size_t>(oh0 - 1) * W + (ow0 - 1)) * c_in_u4 + ci_u4;
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int v = tid + it * 256;
        if (v < HALO_PIX * 2) {
          const int p = v >> 1;
          const int c = v & 1;
          const int hy = (p * 1928) >> 16; // floor(p / 34) for p in [0, 339]
          const int hx = p - hy * HW;
          ptx_cp_async16_cg(
              &s_x[st][p][c],
              x_top + (static_cast<size_t>(hy) * W + hx) * c_in_u4 + c);
        }
      }
    } else {
#pragma unroll
      for (int it = 0; it < 3; ++it) {
        const int v = tid + it * 256;
        if (v < HALO_PIX * 2) {
          const int p = v >> 1;
          const int c = v & 1;
          const int hy = (p * 1928) >> 16;
          const int hx = p - hy * HW;
          const int ih = oh0 + hy - 1;
          const int iw = ow0 + hx - 1;
          const bool ok =
              (ih >= 0 && ih < H && iw >= 0 && iw < W && (ci_u4 + c < c_in_u4));
          const uint4* xp = ok
              ? (x_u4 + (static_cast<size_t>(ih) * W + iw) * c_in_u4 + ci_u4 + c)
              : x_u4;
          ptx_cp_async16_cg_zfill(&s_x[st][p][c], xp, ok);
        }
      }
    }
    ptx_cp_commit();
  };

  auto load_w = [&](int ci_blk) {
    const int ci_u4 = ci_blk * 2;
    const int total = C_out * 18;
    for (int v = tid; v < total; v += 256) {
      const int oc = v / 18;
      const int rem = v - oc * 18;
      const int tap = rem >> 1;
      const int c = rem & 1;
      s_w[oc][tap][c] = (ci_u4 + c < c_in_u4)
          ? w_u4[static_cast<size_t>(oc) * w_oc_stride_u4 +
                 static_cast<size_t>(tap) * c_in_u4 + ci_u4 + c]
          : make_uint4(0, 0, 0, 0);
    }
  };

  if (C_out == 4) {
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    cp_load_halo(0, 0);
    for (int ci = 0; ci < num_ci; ++ci) {
      const int cur = ci & 1;
      ptx_cp_wait<0>();
      load_w(ci);
      __syncthreads();
      if (ci + 1 < num_ci) {
        cp_load_halo(cur ^ 1, ci + 1);
      }
#pragma unroll
      for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
        for (int kx = 0; kx < 3; ++kx) {
          const int tap = ky * 3 + kx;
          const int p = (ly + ky) * HW + (lx + kx);
          const uint4 xv0 = s_x[cur][p][0];
          const uint4 xv1 = s_x[cur][p][1];
          acc0 = qi21_dot8_bf16_u4(xv0, s_w[0][tap][0], acc0);
          acc0 = qi21_dot8_bf16_u4(xv1, s_w[0][tap][1], acc0);
          acc1 = qi21_dot8_bf16_u4(xv0, s_w[1][tap][0], acc1);
          acc1 = qi21_dot8_bf16_u4(xv1, s_w[1][tap][1], acc1);
          acc2 = qi21_dot8_bf16_u4(xv0, s_w[2][tap][0], acc2);
          acc2 = qi21_dot8_bf16_u4(xv1, s_w[2][tap][1], acc2);
          acc3 = qi21_dot8_bf16_u4(xv0, s_w[3][tap][0], acc3);
          acc3 = qi21_dot8_bf16_u4(xv1, s_w[3][tap][1], acc3);
        }
      }
      __syncthreads();
    }
    ptx_cp_wait<0>();
    const int gh = oh0 + ly;
    const int gw = ow0 + lx;
    if (gh < H && gw < W) {
      if constexpr (HAS_BIAS) {
        const float2 b01 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias));
        const float2 b23 =
            __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + 2));
        acc0 += b01.x;
        acc1 += b01.y;
        acc2 += b23.x;
        acc3 += b23.y;
      }
      if (clamp_unit) {
        acc0 = fminf(fmaxf(acc0, -1.0f), 1.0f);
        acc1 = fminf(fmaxf(acc1, -1.0f), 1.0f);
        acc2 = fminf(fmaxf(acc2, -1.0f), 1.0f);
        acc3 = fminf(fmaxf(acc3, -1.0f), 1.0f);
      }
      const size_t goff = ((static_cast<size_t>(b) * H + gh) * W + gw) * 4;
      __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + goff);
      op[0] = __floats2bfloat162_rn(acc0, acc1);
      op[1] = __floats2bfloat162_rn(acc2, acc3);
    }
    return;
  }

  float acc[16];
#pragma unroll
  for (int oc = 0; oc < 16; ++oc) {
    acc[oc] = 0.0f;
  }
  cp_load_halo(0, 0);
  for (int ci = 0; ci < num_ci; ++ci) {
    const int cur = ci & 1;
    ptx_cp_wait<0>();
    load_w(ci);
    __syncthreads();
    if (ci + 1 < num_ci) {
      cp_load_halo(cur ^ 1, ci + 1);
    }
#pragma unroll 1
    for (int tap = 0; tap < 9; ++tap) {
      const int ky = (tap >= 6) ? 2 : ((tap >= 3) ? 1 : 0);
      const int kx = tap - ky * 3;
      const int p = (ly + ky) * HW + (lx + kx);
      const uint4 xv0 = s_x[cur][p][0];
      const uint4 xv1 = s_x[cur][p][1];
#pragma unroll
      for (int oc = 0; oc < 16; ++oc) {
        if (oc < C_out) {
          acc[oc] = qi21_dot8_bf16_u4(xv0, s_w[oc][tap][0], acc[oc]);
          acc[oc] = qi21_dot8_bf16_u4(xv1, s_w[oc][tap][1], acc[oc]);
        }
      }
    }
    __syncthreads();
  }
  ptx_cp_wait<0>();
  const int gh = oh0 + ly;
  const int gw = ow0 + lx;
  if (gh < H && gw < W) {
    const size_t goff = ((static_cast<size_t>(b) * H + gh) * W + gw) * C_out;
#pragma unroll
    for (int oc = 0; oc < 16; ++oc) {
      if (oc < C_out) {
        float v = acc[oc];
        if constexpr (HAS_BIAS) {
          v += __bfloat162float(bias[oc]);
        }
        if (clamp_unit) {
          v = fminf(fmaxf(v, -1.0f), 1.0f);
        }
        out[goff + oc] = __float2bfloat16_rn(v);
      }
    }
  }
}
)cuda"
