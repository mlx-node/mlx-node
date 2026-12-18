// AOT Metal 4 NAX Conv2d Kernels for Qwen-Image VAE (NHWC BF16, OHWI weights)
// Compiled into `paged_attn.metallib` with `-x metal -std=metal4.0 -O3 -mmacosx-version-min=<target>` (0 JIT).
// Standalone pure Metal 4 (zero MLX headers); gated on Apple10+ NAX at runtime.
//
// Kernels:
//   1. `qwen_image_conv2d_3x3_nax_bf16`:
//      NHWC BF16 3x3 Conv2d (stride=1, padding=1, dilation=1, groups=1) with optional
//      fused 1D bias `[C_out]` and optional fused NHWC residual add `[B, H, W, C_out]`:
//        out[b, oh, ow, oc] = sum_{ky,kx,ci} x[b, oh+ky-1, ow+kx-1, ci] * w[oc, ky, kx, ci]
//                             + (has_bias ? bias[oc] : 0)
//                             + (has_residual ? residual[b, oh, ow, oc] : 0)
//      Tile: 4x32 output pixels x BN=96, 6 SGs (2 sg_y x 3 sg_oc, 2 rows/SG),
//      6x34x32 BF16 cooperative halo (13,056 B TG mem), 64 floats/lane, 0 spills.
//      Preconditions: C_in >= 16, C_in % 16 == 0; C_out >= 16, C_out % 16 == 0.
//      Grid: (ceil(C_out / 96), ceil(W / 32), B * ceil(H / 4)), TG: (192, 1, 1).
//
//   1B. `qwen_image_conv2d_3x3_nax_c144_bf16`:
//      Single-tile BN=144 specialization for `C_out == 144` (all 6 full-res v2.1 VAE
//      `up_blocks[4]` convs: 288->144 and 144->144), eliminating `grid_x = 2` input re-reads,
//      idle simdgroups, and 16-col N-waste.
//      Tile: 4x16 output pixels x BN=144, 6 SGs (2 sg_y x 3 sg_oc, 2 rows/SG x 48 oc/SG = 32+16),
//      6x18x32 BF16 cooperative halo (6,912 B TG mem), 48 floats/lane, 0 spills.
//      Preconditions: C_in >= 16, C_in % 16 == 0; C_out == 144.
//      Grid: (1, ceil(W / 16), B * ceil(H / 4)), TG: (192, 1, 1).
//
//   2. `qwen_image_upsample2x_conv2d_3x3_nax_bf16`:
//      Exact algebraic 4-phase fused `Conv3x3(Nearest2x(x), W, pad=1) + optional bias`
//      on NHWC BF16 `x [B, H, W, C_in] -> out [B, 2*H, 2*W, C_out]`.
//      Uses pre-folded 4-phase 2x2 weights `w_phases [4, C_out, 2, 2, C_in]` BF16 (4 MMAs/pixel
//      instead of 9, zero intermediate 4x-larger upsampled tensor):
//        p=0 (py=0,px=0): [W00, W01+W02; W10+W20, W11+W12+W21+W22] on (iy-1..iy, ix-1..ix)
//        p=1 (py=0,px=1): [W00+W01, W02; W10+W11+W20+W21, W12+W22] on (iy-1..iy, ix..ix+1)
//        p=2 (py=1,px=0): [W00+W10, W01+W02+W11+W12; W20, W21+W22] on (iy..iy+1, ix-1..ix)
//        p=3 (py=1,px=1): [W00+W01+W10+W11, W02+W12; W20+W21, W22] on (iy..iy+1, ix..ix+1)
//      Layout C: 1x16 input pixels -> 2x32 output pixels x BN=96, 6 SGs (2 py x 3 sg_oc),
//      3x18x32 BF16 cooperative halo (3,456 B TG mem), 32 floats/lane, 0 spills.
//      Preconditions: C_in >= 32, C_in % 32 == 0; C_out >= 32, C_out % 32 == 0.
//      Grid: (ceil(C_out / 96), ceil(W / 16), B * H), TG: (192, 1, 1).
//
//   3. `qwen_image_conv2d_3x3_small_out_nax_bf16`:
//      NHWC BF16 3x3 Conv2d (stride=1, padding=1) for small output channels `1 <= C_out <= 32`
//      (VAE decoder `conv_out` 96->3 or v2.1 144->4) with optional fused bias and optional
//      fused `clamp(-1.0, 1.0)`.
//      Tile: 6x32 output pixels (6 SGs = 1 SG/row x 2 horizontal 16-pixel tiles),
//      8x34x32 BF16 cooperative halo (17,408 B TG mem), direct `dextents<int, 2>{c_rem, C_out}`
//      reads on `[C_out, 3, 3, C_in]` with zero load-time weight padding (zero-pads trailing
//      16 channels in halo when `C_in % 32 == 16`).
//      Preconditions: C_in >= 16, C_in % 16 == 0; 1 <= C_out <= 32.
//      Grid: (ceil(W / 32), ceil(H / 6), B), TG: (192, 1, 1).

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Parameter ABIs (sizeof = 32 bytes each; must match mlx_qwen_image_metal.cpp)
// ============================================================================

struct QwenImageConv3x3NaxParams {
  uint B;            // batch size (>= 1)
  uint H;            // height (>= 1)
  uint W;            // width (>= 1)
  uint C_in;         // input channels (C_in >= 16, C_in % 16 == 0)
  uint C_out;        // output channels (C_out >= 16, C_out % 16 == 0)
  uint has_bias;     // 0 = no bias, non-zero = add bias[oc]
  uint has_residual; // 0 = no residual, non-zero = add residual[b, oh, ow, oc]
  uint _pad0;        // reserved (0)
};

struct QwenImageUpsample2xConv3x3NaxParams {
  uint B;        // batch size (>= 1)
  uint H;        // input height (>= 1); output height = 2 * H
  uint W;        // input width (>= 1); output width = 2 * W
  uint C_in;     // input channels (C_in >= 32, C_in % 32 == 0)
  uint C_out;    // output channels (C_out >= 32, C_out % 32 == 0)
  uint has_bias; // 0 = no bias, non-zero = add bias[oc]
  uint _pad0;    // reserved (0)
  uint _pad1;    // reserved (0)
};

struct QwenImageConv3x3SmallOutNaxParams {
  uint B;          // batch size (>= 1)
  uint H;          // height (>= 1)
  uint W;          // width (>= 1)
  uint C_in;       // input channels (C_in >= 16, C_in % 16 == 0)
  uint C_out;      // output channels (1 <= C_out <= 32)
  uint has_bias;   // 0 = no bias, non-zero = add bias[oc]
  uint clamp_unit; // 0 = raw output, non-zero = clamp(v, -1.0f, 1.0f)
  uint _pad0;      // reserved (0)
};

namespace {

// Exact lane coordinate for 16x32 execution_simdgroup NAX output fragment.
__attribute__((always_inline)) inline ushort2 qwen_vae_nax_sc16(ushort lane) {
  return ushort2(
      ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
      ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
}

// Coalesced bfloat4 register-direct store for 16 pixels x (32 or 16) output channels.
template <bool kFullOc, typename AccCT>
__attribute__((always_inline)) inline void qwen_vae_store_row16_vec4(
    thread const AccCT& acc,
    device bfloat* out,
    const device bfloat* bias,
    const device bfloat* residual,
    constant QwenImageConv3x3NaxParams& p,
    uint b,
    uint oh,
    uint ow0,
    uint oc0,
    uint lane) {
  if (oh >= p.H) {
    return;
  }
  const ushort2 sc = qwen_vae_nax_sc16(ushort(lane));
  const ulong row_base = (ulong(b) * ulong(p.H) + ulong(oh)) * ulong(p.W);
  const bool has_b = (p.has_bias != 0u);
  const bool has_r = (p.has_residual != 0u);
  const ulong C_out = ulong(p.C_out);

  const uint c0 = oc0 + uint(sc.x);
  const uint c1 = c0 + 16u;
  const float4 b0 =
      has_b ? float4(*reinterpret_cast<const device bfloat4*>(bias + c0)) : float4(0.0f);
  float4 b1 = float4(0.0f);
  if constexpr (kFullOc) {
    b1 = has_b ? float4(*reinterpret_cast<const device bfloat4*>(bias + c1)) : float4(0.0f);
  }

  const uint ow_a = ow0 + uint(sc.y);
  if (ow_a < p.W) {
    const ulong off_a = (row_base + ulong(ow_a)) * C_out;
    float4 v0 = float4(acc[0], acc[1], acc[2], acc[3]) + b0;
    if (has_r) {
      v0 += float4(*reinterpret_cast<const device bfloat4*>(residual + off_a + ulong(c0)));
    }
    *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c0)) = bfloat4(v0);
    if constexpr (kFullOc) {
      float4 v1 = float4(acc[8], acc[9], acc[10], acc[11]) + b1;
      if (has_r) {
        v1 += float4(*reinterpret_cast<const device bfloat4*>(residual + off_a + ulong(c1)));
      }
      *reinterpret_cast<device bfloat4*>(out + off_a + ulong(c1)) = bfloat4(v1);
    }
  }
  const uint ow_b = ow_a + 8u;
  if (ow_b < p.W) {
    const ulong off_b = (row_base + ulong(ow_b)) * C_out;
    float4 v0 = float4(acc[4], acc[5], acc[6], acc[7]) + b0;
    if (has_r) {
      v0 += float4(*reinterpret_cast<const device bfloat4*>(residual + off_b + ulong(c0)));
    }
    *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c0)) = bfloat4(v0);
    if constexpr (kFullOc) {
      float4 v1 = float4(acc[12], acc[13], acc[14], acc[15]) + b1;
      if (has_r) {
        v1 += float4(*reinterpret_cast<const device bfloat4*>(residual + off_b + ulong(c1)));
      }
      *reinterpret_cast<device bfloat4*>(out + off_b + ulong(c1)) = bfloat4(v1);
    }
  }
}

// Cooperative 192-thread uint4 load of 6x34x32 BF16 halo (816 uint4s = 13,056 B) with zero-padding.
// Supports both full `c_rem == 32` blocks and trailing `c_rem == 16` blocks (zero-pads channels 16..31).
__attribute__((always_inline)) inline void qwen_vae_load_halo_6x34_c32(
    const device bfloat* x,
    threadgroup bfloat* tg_halo,
    constant QwenImageConv3x3NaxParams& p,
    uint b,
    int oh0,
    int ow0,
    uint ci,
    uint c_rem,
    uint tid) {
  constexpr uint kHW = 34u;
  constexpr uint kTotalVecs = 6u * kHW * 4u; // 816 uint4 vectors (32 bf16 = 4 uint4/pixel)
  const ulong b_off = ulong(b) * ulong(p.H) * ulong(p.W) * ulong(p.C_in);
  const ulong w_stride = ulong(p.C_in);
  const ulong h_stride = ulong(p.W) * w_stride;
  const device bfloat* x_b = x + b_off + ulong(ci);
  const bool interior =
      (oh0 >= 1) && (oh0 + 5 <= int(p.H)) && (ow0 >= 1) && (ow0 + 33 <= int(p.W));

  if (c_rem == 32u) {
    if (interior) {
      const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
      for (uint iter = 0u; iter < 5u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u; // 0..203
          const uint c_off = (v & 3u) << 3u;
          // Exact floor(pix / 34) for all pix in [0, 203] without integer division.
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) =
              *reinterpret_cast<const device uint4*>(
                  x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
      }
    } else {
#pragma unroll
      for (uint iter = 0u; iter < 5u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u;
          const uint c_off = (v & 3u) << 3u;
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          uint4 val = uint4(0u);
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
        }
      }
    }
    return;
  }

  // Trailing 16-channel tail (`c_rem == 16`, e.g. C_in = 144 -> 4*32 + 16):
  // load channels 0..15 with zero OOB reads, zero-pad channels 16..31.
  if (interior) {
    const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
    for (uint iter = 0u; iter < 5u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          val = *reinterpret_cast<const device uint4*>(
              x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  } else {
#pragma unroll
    for (uint iter = 0u; iter < 5u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  }
}

// Cooperative 192-thread uint4 load of 6x18x32 BF16 halo (432 uint4s = 6,912 B) with zero-padding.
// Supports both full `c_rem == 32` blocks and trailing `c_rem == 16` blocks (zero-pads channels 16..31).
__attribute__((always_inline)) inline void qwen_vae_load_halo_6x18_c32(
    const device bfloat* x,
    threadgroup bfloat* tg_halo,
    constant QwenImageConv3x3NaxParams& p,
    uint b,
    int oh0,
    int ow0,
    uint ci,
    uint c_rem,
    uint tid) {
  constexpr uint kHW = 18u;
  constexpr uint kTotalVecs = 6u * kHW * 4u; // 432 uint4 vectors (32 bf16 = 4 uint4/pixel)
  const ulong b_off = ulong(b) * ulong(p.H) * ulong(p.W) * ulong(p.C_in);
  const ulong w_stride = ulong(p.C_in);
  const ulong h_stride = ulong(p.W) * w_stride;
  const device bfloat* x_b = x + b_off + ulong(ci);
  const bool interior =
      (oh0 >= 1) && (oh0 + 5 <= int(p.H)) && (ow0 >= 1) && (ow0 + 17 <= int(p.W));

  if (c_rem == 32u) {
    if (interior) {
      const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
      for (uint iter = 0u; iter < 3u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u; // 0..107
          const uint c_off = (v & 3u) << 3u;
          // Exact floor(pix / 18) for all pix in [0, 107] without integer division.
          const uint hy = (pix * 3641u) >> 16u;
          const uint hx = pix - hy * kHW;
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) =
              *reinterpret_cast<const device uint4*>(
                  x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
      }
    } else {
#pragma unroll
      for (uint iter = 0u; iter < 3u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u;
          const uint c_off = (v & 3u) << 3u;
          const uint hy = (pix * 3641u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          uint4 val = uint4(0u);
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
        }
      }
    }
    return;
  }

  // Trailing 16-channel tail (`c_rem == 16`, e.g. C_in = 144 -> 4*32 + 16):
  // load channels 0..15 with zero OOB reads, zero-pad channels 16..31.
  if (interior) {
    const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
    for (uint iter = 0u; iter < 3u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 3641u) >> 16u;
          const uint hx = pix - hy * kHW;
          val = *reinterpret_cast<const device uint4*>(
              x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  } else {
#pragma unroll
    for (uint iter = 0u; iter < 3u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 3641u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  }
}

// Cooperative 192-thread uint4 load of 3x18x32 BF16 halo (216 uint4s = 3,456 B) with zero-padding.
__attribute__((always_inline)) inline void qwen_vae_load_halo_3x18_c32(
    const device bfloat* x,
    threadgroup bfloat* tg_halo,
    constant QwenImageUpsample2xConv3x3NaxParams& p,
    uint b,
    int ih,
    int iw0,
    uint ci,
    uint tid) {
  constexpr uint kHW = 18u;
  constexpr uint kTotalVecs = 3u * kHW * 4u; // 216 uint4 vectors (32 bf16 = 4 uint4/pixel)
  const ulong b_off = ulong(b) * ulong(p.H) * ulong(p.W) * ulong(p.C_in);
  const ulong w_stride = ulong(p.C_in);
  const ulong h_stride = ulong(p.W) * w_stride;
  const device bfloat* x_b = x + b_off + ulong(ci);
  const bool interior =
      (ih >= 1) && (ih + 2 <= int(p.H)) && (iw0 >= 1) && (iw0 + 17 <= int(p.W));

  if (interior) {
    const device bfloat* x_top = x_b + ulong(ih - 1) * h_stride + ulong(iw0 - 1) * w_stride;
#pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u; // 0..53
        const uint c_off = (v & 3u) << 3u;
        const uint hy = (pix >= 36u) ? 2u : ((pix >= 18u) ? 1u : 0u);
        const uint hx = pix - hy * kHW;
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) =
            *reinterpret_cast<const device uint4*>(
                x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
      }
    }
  } else {
#pragma unroll
    for (uint iter = 0u; iter < 2u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        const uint hy = (pix >= 36u) ? 2u : ((pix >= 18u) ? 1u : 0u);
        const uint hx = pix - hy * kHW;
        const int src_h = ih + int(hy) - 1;
        const int src_w = iw0 + int(hx) - 1;
        uint4 val = uint4(0u);
        if (src_h >= 0 && src_h < int(p.H) && src_w >= 0 && src_w < int(p.W)) {
          val = *reinterpret_cast<const device uint4*>(
              x_b + ulong(src_h) * h_stride + ulong(src_w) * w_stride + ulong(c_off));
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  }
}

// Coalesced bfloat4 register-direct store for 2x-upsampled 16 input pixels -> 32 output pixels x 32 channels.
template <typename AccCT>
__attribute__((always_inline)) inline void qwen_vae_store_upsample2x_row16_vec4(
    thread const AccCT& acc_px0,
    thread const AccCT& acc_px1,
    device bfloat* out,
    const device bfloat* bias,
    constant QwenImageUpsample2xConv3x3NaxParams& p,
    uint b,
    uint oh,
    uint iw0,
    uint oc0,
    uint lane) {
  const ushort2 sc = qwen_vae_nax_sc16(ushort(lane));
  const ulong OH = ulong(p.H) * 2ul;
  const ulong OW = ulong(p.W) * 2ul;
  const ulong C_out = ulong(p.C_out);
  const ulong row_base = (ulong(b) * OH + ulong(oh)) * OW;
  const bool has_b = (p.has_bias != 0u);

  const uint c0 = oc0 + uint(sc.x);
  const uint c1 = c0 + 16u;
  const float4 b0 =
      has_b ? float4(*reinterpret_cast<const device bfloat4*>(bias + c0)) : float4(0.0f);
  const float4 b1 =
      has_b ? float4(*reinterpret_cast<const device bfloat4*>(bias + c1)) : float4(0.0f);

  const uint iw_a = iw0 + uint(sc.y);
  if (iw_a < p.W) {
    const ulong off_a0 = (row_base + ulong(iw_a) * 2ul) * C_out;
    const ulong off_a1 = off_a0 + C_out;
    *reinterpret_cast<device bfloat4*>(out + off_a0 + ulong(c0)) =
        bfloat4(float4(acc_px0[0], acc_px0[1], acc_px0[2], acc_px0[3]) + b0);
    *reinterpret_cast<device bfloat4*>(out + off_a0 + ulong(c1)) =
        bfloat4(float4(acc_px0[8], acc_px0[9], acc_px0[10], acc_px0[11]) + b1);
    *reinterpret_cast<device bfloat4*>(out + off_a1 + ulong(c0)) =
        bfloat4(float4(acc_px1[0], acc_px1[1], acc_px1[2], acc_px1[3]) + b0);
    *reinterpret_cast<device bfloat4*>(out + off_a1 + ulong(c1)) =
        bfloat4(float4(acc_px1[8], acc_px1[9], acc_px1[10], acc_px1[11]) + b1);
  }
  const uint iw_b = iw_a + 8u;
  if (iw_b < p.W) {
    const ulong off_b0 = (row_base + ulong(iw_b) * 2ul) * C_out;
    const ulong off_b1 = off_b0 + C_out;
    *reinterpret_cast<device bfloat4*>(out + off_b0 + ulong(c0)) =
        bfloat4(float4(acc_px0[4], acc_px0[5], acc_px0[6], acc_px0[7]) + b0);
    *reinterpret_cast<device bfloat4*>(out + off_b0 + ulong(c1)) =
        bfloat4(float4(acc_px0[12], acc_px0[13], acc_px0[14], acc_px0[15]) + b1);
    *reinterpret_cast<device bfloat4*>(out + off_b1 + ulong(c0)) =
        bfloat4(float4(acc_px1[4], acc_px1[5], acc_px1[6], acc_px1[7]) + b0);
    *reinterpret_cast<device bfloat4*>(out + off_b1 + ulong(c1)) =
        bfloat4(float4(acc_px1[12], acc_px1[13], acc_px1[14], acc_px1[15]) + b1);
  }
}

// Cooperative 192-thread uint4 load of 8x34x32 BF16 halo (1,088 uint4s = 17,408 B) with zero-padding.
// Supports both full `c_rem == 32` blocks and trailing `c_rem == 16` blocks (zero-pads channels 16..31).
__attribute__((always_inline)) inline void qwen_vae_load_halo_8x34_c32(
    const device bfloat* x,
    threadgroup bfloat* tg_halo,
    constant QwenImageConv3x3SmallOutNaxParams& p,
    uint b,
    int oh0,
    int ow0,
    uint ci,
    uint c_rem,
    uint tid) {
  constexpr uint kHW = 34u;
  constexpr uint kTotalVecs = 8u * kHW * 4u; // 1,088 uint4 vectors (32 bf16 = 4 uint4/pixel)
  const ulong b_off = ulong(b) * ulong(p.H) * ulong(p.W) * ulong(p.C_in);
  const ulong w_stride = ulong(p.C_in);
  const ulong h_stride = ulong(p.W) * w_stride;
  const device bfloat* x_b = x + b_off + ulong(ci);
  const bool interior =
      (oh0 >= 1) && (oh0 + 7 <= int(p.H)) && (ow0 >= 1) && (ow0 + 33 <= int(p.W));

  if (c_rem == 32u) {
    if (interior) {
      const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
      for (uint iter = 0u; iter < 6u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u; // 0..271
          const uint c_off = (v & 3u) << 3u;
          // Exact floor(pix / 34) for all pix in [0, 271] without integer division.
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) =
              *reinterpret_cast<const device uint4*>(
                  x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
      }
    } else {
#pragma unroll
      for (uint iter = 0u; iter < 6u; ++iter) {
        const uint v = tid + iter * 192u;
        if (v < kTotalVecs) {
          const uint pix = v >> 2u;
          const uint c_off = (v & 3u) << 3u;
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          uint4 val = uint4(0u);
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
          *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
        }
      }
    }
    return;
  }

  // Trailing 16-channel tail (`c_rem == 16`, e.g. C_in = 144 -> 4*32 + 16):
  // load channels 0..15 with zero OOB reads, zero-pad channels 16..31.
  if (interior) {
    const device bfloat* x_top = x_b + ulong(oh0 - 1) * h_stride + ulong(ow0 - 1) * w_stride;
#pragma unroll
    for (uint iter = 0u; iter < 6u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          val = *reinterpret_cast<const device uint4*>(
              x_top + ulong(hy) * h_stride + ulong(hx) * w_stride + ulong(c_off));
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  } else {
#pragma unroll
    for (uint iter = 0u; iter < 6u; ++iter) {
      const uint v = tid + iter * 192u;
      if (v < kTotalVecs) {
        const uint pix = v >> 2u;
        const uint c_off = (v & 3u) << 3u;
        uint4 val = uint4(0u);
        if (c_off < c_rem) {
          const uint hy = (pix * 1928u) >> 16u;
          const uint hx = pix - hy * kHW;
          const int ih = oh0 + int(hy) - 1;
          const int iw = ow0 + int(hx) - 1;
          if (ih >= 0 && ih < int(p.H) && iw >= 0 && iw < int(p.W)) {
            val = *reinterpret_cast<const device uint4*>(
                x_b + ulong(ih) * h_stride + ulong(iw) * w_stride + ulong(c_off));
          }
        }
        *reinterpret_cast<threadgroup uint4*>(tg_halo + ulong(pix) * 32u + ulong(c_off)) = val;
      }
    }
  }
}

// Register-direct scalar epilogue for small C_out (1 <= C_out <= 32, incl. odd C_out = 3)
// with optional bias and optional clamp(-1.0f, 1.0f).
template <typename AccCT>
__attribute__((always_inline)) inline void qwen_vae_store_small_out_row16(
    thread const AccCT& acc,
    device bfloat* out,
    const device bfloat* bias,
    constant QwenImageConv3x3SmallOutNaxParams& p,
    uint b,
    uint oh,
    uint ow0,
    uint lane) {
  if (oh >= p.H) {
    return;
  }
  const ushort2 sc = qwen_vae_nax_sc16(ushort(lane));
  const uint c0 = uint(sc.x);
  if (c0 >= p.C_out) {
    return;
  }
  const bool has_b = (p.has_bias != 0u);
  const bool do_clamp = (p.clamp_unit != 0u);
  const ulong row_base = (ulong(b) * ulong(p.H) + ulong(oh)) * ulong(p.W);

  // Fast vectorized path for RGBA (`C_out == 4`): only `c0 == 0` lanes survive `c0 < p.C_out`,
  // `c1 >= 16` is unused, and `((row_base + ow) << 2)` is always 8-byte aligned for `bfloat4`.
  if (p.C_out == 4u) {
    const float4 b0 =
        has_b ? float4(*reinterpret_cast<const device bfloat4*>(bias)) : float4(0.0f);
    const uint ow_a = ow0 + uint(sc.y);
    if (ow_a < p.W) {
      float4 v0 = float4(acc[0], acc[1], acc[2], acc[3]) + b0;
      if (do_clamp) {
        v0 = clamp(v0, float4(-1.0f), float4(1.0f));
      }
      *reinterpret_cast<device bfloat4*>(out + ((row_base + ulong(ow_a)) << 2ul)) = bfloat4(v0);
    }
    const uint ow_b = ow_a + 8u;
    if (ow_b < p.W) {
      float4 v0 = float4(acc[4], acc[5], acc[6], acc[7]) + b0;
      if (do_clamp) {
        v0 = clamp(v0, float4(-1.0f), float4(1.0f));
      }
      *reinterpret_cast<device bfloat4*>(out + ((row_base + ulong(ow_b)) << 2ul)) = bfloat4(v0);
    }
    return;
  }

  const uint c1 = c0 + 16u;
  const ulong C_out = ulong(p.C_out);

  float b0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  float b1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (has_b) {
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      if (c0 + k < p.C_out) {
        b0[k] = float(bias[c0 + k]);
      }
      if (c1 + k < p.C_out) {
        b1[k] = float(bias[c1 + k]);
      }
    }
  }

  const uint ow_a = ow0 + uint(sc.y);
  if (ow_a < p.W) {
    const ulong off_a = (row_base + ulong(ow_a)) * C_out;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      if (c0 + k < p.C_out) {
        float v = acc[k] + b0[k];
        if (do_clamp) v = clamp(v, -1.0f, 1.0f);
        out[off_a + ulong(c0 + k)] = bfloat(v);
      }
    }
    if (c1 < p.C_out) {
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        if (c1 + k < p.C_out) {
          float v = acc[8u + k] + b1[k];
          if (do_clamp) v = clamp(v, -1.0f, 1.0f);
          out[off_a + ulong(c1 + k)] = bfloat(v);
        }
      }
    }
  }

  const uint ow_b = ow_a + 8u;
  if (ow_b < p.W) {
    const ulong off_b = (row_base + ulong(ow_b)) * C_out;
#pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
      if (c0 + k < p.C_out) {
        float v = acc[4u + k] + b0[k];
        if (do_clamp) v = clamp(v, -1.0f, 1.0f);
        out[off_b + ulong(c0 + k)] = bfloat(v);
      }
    }
    if (c1 < p.C_out) {
#pragma unroll
      for (uint k = 0u; k < 4u; ++k) {
        if (c1 + k < p.C_out) {
          float v = acc[12u + k] + b1[k];
          if (do_clamp) v = clamp(v, -1.0f, 1.0f);
          out[off_b + ulong(c1 + k)] = bfloat(v);
        }
      }
    }
  }
}

} // namespace

// ============================================================================
// Metal 4 NAX 3x3 Conv2d (NHWC BF16, OHWI weights, stride=1, padding=1)
// Grid: (ceil(C_out / 96), ceil(W / 32), B * ceil(H / 4)), TG: (192, 1, 1)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_conv2d_3x3_nax_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* residual [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImageConv3x3NaxParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kBH = 4u;
  constexpr uint kBW = 32u;
  constexpr uint kHW = 34u;

  if (p.B == 0u || p.H == 0u || p.W == 0u || p.C_in == 0u || p.C_out == 0u) {
    return;
  }

  const uint oc_base = tgid.x * 96u;
  const uint ow0 = tgid.y * kBW;
  const uint n_bh = (p.H + kBH - 1u) / kBH;
  const uint b = tgid.z / n_bh;
  const uint oh0 = (tgid.z - b * n_bh) * kBH;
  if (b >= p.B || oc_base >= p.C_out || ow0 >= p.W || oh0 >= p.H) {
    return;
  }

  threadgroup bfloat tg_halo[(kBH + 2u) * kHW * 32u]; // 13,056 B

  const uint sg_y = sg / 3u;         // 0 or 1 (2 rows per SG)
  const uint sg_oc = sg - sg_y * 3u; // 0, 1, or 2
  const uint oc0 = oc_base + sg_oc * 32u;
  const uint hy0 = sg_y * 2u;
  const uint oh_a = oh0 + hy0;
  const uint oh_b = oh_a + 1u;
  const bool has_row0 = (oh_a < p.H);
  const bool has_row1 = (oh_b < p.H);
  const bool active = (oc0 < p.C_out) && has_row0;
  const uint oc_rem = active ? min(32u, p.C_out - oc0) : 0u;
  const bool full_oc = (oc_rem == 32u);
  const bool has_right = (ow0 + 16u < p.W);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const int w_row_stride = int(9u * p.C_in);
  auto a_proto = tensor(tg_halo, extents<int, 32, 16>(), array<int, 2>{1, 32});
  auto b_proto =
      tensor(const_cast<device bfloat*>(w), extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
  auto acc00 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc01 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc10 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc11 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    acc00[i] = 0.0f;
    acc01[i] = 0.0f;
    acc10[i] = 0.0f;
    acc11[i] = 0.0f;
  }

  device bfloat* w_base =
      const_cast<device bfloat*>(w) + ulong(active ? oc0 : 0u) * ulong(9u * p.C_in);

  for (uint ci = 0u; ci < p.C_in; ci += 32u) {
    const uint c_rem = min(32u, p.C_in - ci);
    qwen_vae_load_halo_6x34_c32(x, tg_halo, p, b, int(oh0), int(ow0), ci, c_rem, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      if (c_rem == 32u && full_oc) {
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr00 = tg_halo + ((hy0 + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr01 = a_ptr00 + 16u * 32u;
            threadgroup bfloat* a_ptr10 = a_ptr00 + kHW * 32u;
            threadgroup bfloat* a_ptr11 = a_ptr10 + 16u * 32u;
            device bfloat* b_ptr = w_base + ulong((ky * 3u + kx) * p.C_in + ci);
            auto tA00 = tensor(a_ptr00, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB = tensor(b_ptr, extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
            op.run(tA00, tB, acc00);
            if (has_right) {
              auto tA01 = tensor(a_ptr01, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA01, tB, acc01);
            }
            if (has_row1) {
              auto tA10 = tensor(a_ptr10, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA10, tB, acc10);
              if (has_right) {
                auto tA11 = tensor(a_ptr11, extents<int, 32, 16>(), array<int, 2>{1, 32});
                op.run(tA11, tB, acc11);
              }
            }
          }
        }
      } else {
        const int c_rem_i = int(c_rem);
        const int oc_rem_i = int(oc_rem);
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr00 = tg_halo + ((hy0 + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr01 = a_ptr00 + 16u * 32u;
            threadgroup bfloat* a_ptr10 = a_ptr00 + kHW * 32u;
            threadgroup bfloat* a_ptr11 = a_ptr10 + 16u * 32u;
            device bfloat* b_ptr = w_base + ulong((ky * 3u + kx) * p.C_in + ci);
            // `qwen_vae_load_halo_6x34_c32` already zero-pads channels 16..31 in `tg_halo`,
            // so `tA*` use static `extents<int, 32, 16>()` (dextents only needed on `tB`).
            auto tA00 = tensor(a_ptr00, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                b_ptr, dextents<int, 2>{c_rem_i, oc_rem_i}, array<int, 2>{1, w_row_stride});
            op.run(tA00, tB, acc00);
            if (has_right) {
              auto tA01 = tensor(a_ptr01, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA01, tB, acc01);
            }
            if (has_row1) {
              auto tA10 = tensor(a_ptr10, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA10, tB, acc10);
              if (has_right) {
                auto tA11 = tensor(a_ptr11, extents<int, 32, 16>(), array<int, 2>{1, 32});
                op.run(tA11, tB, acc11);
              }
            }
          }
        }
      }
    }
    if (ci + 32u < p.C_in) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (active) {
    if (full_oc) {
      qwen_vae_store_row16_vec4<true>(acc00, out, bias, residual, p, b, oh_a, ow0, oc0, lane);
      if (has_right) {
        qwen_vae_store_row16_vec4<true>(
            acc01, out, bias, residual, p, b, oh_a, ow0 + 16u, oc0, lane);
      }
      if (has_row1) {
        qwen_vae_store_row16_vec4<true>(acc10, out, bias, residual, p, b, oh_b, ow0, oc0, lane);
        if (has_right) {
          qwen_vae_store_row16_vec4<true>(
              acc11, out, bias, residual, p, b, oh_b, ow0 + 16u, oc0, lane);
        }
      }
    } else {
      qwen_vae_store_row16_vec4<false>(acc00, out, bias, residual, p, b, oh_a, ow0, oc0, lane);
      if (has_right) {
        qwen_vae_store_row16_vec4<false>(
            acc01, out, bias, residual, p, b, oh_a, ow0 + 16u, oc0, lane);
      }
      if (has_row1) {
        qwen_vae_store_row16_vec4<false>(acc10, out, bias, residual, p, b, oh_b, ow0, oc0, lane);
        if (has_right) {
          qwen_vae_store_row16_vec4<false>(
              acc11, out, bias, residual, p, b, oh_b, ow0 + 16u, oc0, lane);
        }
      }
    }
  }
}

// ============================================================================
// 1B. Metal 4 NAX 3x3 Conv2d — Single-Tile BN = 144 (`C_out == 144`)
//     Grid: (1, ceil(W / 16), B * ceil(H / 4)), TG: (192, 1, 1)
//     6 SGs = 2 sg_y (2 rows/SG) x 3 sg_oc (48 oc/SG = 32 + 16), 6,912 B TG SRAM.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_conv2d_3x3_nax_c144_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    const device bfloat* residual [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant QwenImageConv3x3NaxParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kBH = 4u;
  constexpr uint kBW = 16u;
  constexpr uint kHW = 18u;

  if (p.B == 0u || p.H == 0u || p.W == 0u || p.C_in == 0u || p.C_out != 144u) {
    return;
  }

  const uint ow0 = tgid.y * kBW;
  const uint n_bh = (p.H + kBH - 1u) / kBH;
  const uint b = tgid.z / n_bh;
  const uint oh0 = (tgid.z - b * n_bh) * kBH;
  if (b >= p.B || ow0 >= p.W || oh0 >= p.H) {
    return;
  }

  threadgroup bfloat tg_halo[(kBH + 2u) * kHW * 32u]; // 6,912 B

  const uint sg_y = sg / 3u;         // 0 or 1 (2 rows per SG)
  const uint sg_oc = sg - sg_y * 3u; // 0, 1, or 2 (48 output channels per SG)
  const uint oc0 = sg_oc * 48u;      // 0, 48, or 96 (all 3 SGs cover [0..144) in grid_x=1)
  const uint hy0 = sg_y * 2u;
  const uint oh_a = oh0 + hy0;
  const uint oh_b = oh_a + 1u;
  const bool has_row0 = (oh_a < p.H);
  const bool has_row1 = (oh_b < p.H);

  constexpr auto desc32 = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto desc16 = matmul2d_descriptor(
      16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc32, execution_simdgroup> op32;
  matmul2d<desc16, execution_simdgroup> op16;

  const int w_row_stride = int(9u * p.C_in);
  auto a_proto = tensor(tg_halo, extents<int, 32, 16>(), array<int, 2>{1, 32});
  auto b32_proto =
      tensor(const_cast<device bfloat*>(w), extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
  auto b16_proto =
      tensor(const_cast<device bfloat*>(w), extents<int, 32, 16>(), array<int, 2>{1, w_row_stride});
  auto acc0_32 = op32.template get_destination_cooperative_tensor<
      decltype(a_proto),
      decltype(b32_proto),
      float>();
  auto acc1_32 = op32.template get_destination_cooperative_tensor<
      decltype(a_proto),
      decltype(b32_proto),
      float>();
  auto acc0_16 = op16.template get_destination_cooperative_tensor<
      decltype(a_proto),
      decltype(b16_proto),
      float>();
  auto acc1_16 = op16.template get_destination_cooperative_tensor<
      decltype(a_proto),
      decltype(b16_proto),
      float>();
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    acc0_32[i] = 0.0f;
    acc1_32[i] = 0.0f;
  }
#pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    acc0_16[i] = 0.0f;
    acc1_16[i] = 0.0f;
  }

  device bfloat* w_base32 =
      const_cast<device bfloat*>(w) + ulong(oc0) * ulong(9u * p.C_in);
  device bfloat* w_base16 = w_base32 + 32ul * ulong(9u * p.C_in);

  for (uint ci = 0u; ci < p.C_in; ci += 32u) {
    const uint c_rem = min(32u, p.C_in - ci);
    qwen_vae_load_halo_6x18_c32(x, tg_halo, p, b, int(oh0), int(ow0), ci, c_rem, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (has_row0) {
      if (c_rem == 32u) {
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr0 = tg_halo + ((hy0 + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr1 = a_ptr0 + kHW * 32u;
            const ulong w_tap = ulong((ky * 3u + kx) * p.C_in + ci);
            auto tA0 = tensor(a_ptr0, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB32 =
                tensor(w_base32 + w_tap, extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
            auto tB16 =
                tensor(w_base16 + w_tap, extents<int, 32, 16>(), array<int, 2>{1, w_row_stride});
            op32.run(tA0, tB32, acc0_32);
            op16.run(tA0, tB16, acc0_16);
            if (has_row1) {
              auto tA1 = tensor(a_ptr1, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op32.run(tA1, tB32, acc1_32);
              op16.run(tA1, tB16, acc1_16);
            }
          }
        }
      } else {
        const int c_rem_i = int(c_rem);
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr0 = tg_halo + ((hy0 + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr1 = a_ptr0 + kHW * 32u;
            const ulong w_tap = ulong((ky * 3u + kx) * p.C_in + ci);
            // `qwen_vae_load_halo_6x18_c32` already zero-pads channels 16..31 in `tg_halo`.
            auto tA0 = tensor(a_ptr0, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB32 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                w_base32 + w_tap, dextents<int, 2>{c_rem_i, 32}, array<int, 2>{1, w_row_stride});
            auto tB16 = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                w_base16 + w_tap, dextents<int, 2>{c_rem_i, 16}, array<int, 2>{1, w_row_stride});
            op32.run(tA0, tB32, acc0_32);
            op16.run(tA0, tB16, acc0_16);
            if (has_row1) {
              auto tA1 = tensor(a_ptr1, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op32.run(tA1, tB32, acc1_32);
              op16.run(tA1, tB16, acc1_16);
            }
          }
        }
      }
    }
    if (ci + 32u < p.C_in) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (has_row0) {
    qwen_vae_store_row16_vec4<true>(acc0_32, out, bias, residual, p, b, oh_a, ow0, oc0, lane);
    qwen_vae_store_row16_vec4<false>(
        acc0_16, out, bias, residual, p, b, oh_a, ow0, oc0 + 32u, lane);
    if (has_row1) {
      qwen_vae_store_row16_vec4<true>(acc1_32, out, bias, residual, p, b, oh_b, ow0, oc0, lane);
      qwen_vae_store_row16_vec4<false>(
          acc1_16, out, bias, residual, p, b, oh_b, ow0, oc0 + 32u, lane);
    }
  }
}

// ============================================================================
// 2. Metal 4 NAX Fused Nearest2x Upsample + 3x3 Conv2d (4-Phase Algebraic Identity)
//    Grid: (ceil(C_out / 96), ceil(W / 16), B * H), TG: (192, 1, 1)
//    Layout C: 1x16 input -> 2x32 output x BN=96, 6 SGs (2 py x 3 sg_oc), 3,456 B TG SRAM.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_upsample2x_conv2d_3x3_nax_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_phases [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageUpsample2xConv3x3NaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kBW = 16u;
  constexpr uint kHW = 18u;

  if (p.B == 0u || p.H == 0u || p.W == 0u || p.C_in == 0u || p.C_out == 0u) {
    return;
  }

  const uint oc_base = tgid.x * 96u;
  const uint iw0 = tgid.y * kBW;
  const uint b = tgid.z / p.H;
  const uint ih = tgid.z - b * p.H;
  if (b >= p.B || oc_base >= p.C_out || iw0 >= p.W || ih >= p.H) {
    return;
  }

  threadgroup bfloat tg_halo[3u * kHW * 32u]; // 3,456 B

  const uint sg_py = sg / 3u;         // 0 or 1 (output row phase oh = 2*ih + sg_py)
  const uint sg_oc = sg - sg_py * 3u; // 0, 1, or 2
  const uint oc0 = oc_base + sg_oc * 32u;
  const bool active = (oc0 < p.C_out);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const int w_row_stride = int(4u * p.C_in);
  auto a_proto = tensor(tg_halo, extents<int, 32, 16>(), array<int, 2>{1, 32});
  auto b_proto = tensor(
      const_cast<device bfloat*>(w_phases),
      extents<int, 32, 32>(),
      array<int, 2>{1, w_row_stride});
  auto acc_px0 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc_px1 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    acc_px0[i] = 0.0f;
    acc_px1[i] = 0.0f;
  }

  const ulong phase_stride = ulong(p.C_out) * ulong(4u * p.C_in);
  const ulong oc_off = ulong(active ? oc0 : 0u) * ulong(4u * p.C_in);
  device bfloat* w_base_p0 =
      const_cast<device bfloat*>(w_phases) + ulong(sg_py * 2u) * phase_stride + oc_off;
  device bfloat* w_base_p1 = w_base_p0 + phase_stride;

  for (uint ci = 0u; ci < p.C_in; ci += 32u) {
    qwen_vae_load_halo_3x18_c32(x, tg_halo, p, b, int(ih), int(iw0), ci, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
#pragma unroll
      for (uint dy = 0u; dy < 2u; ++dy) {
#pragma unroll
        for (uint dx = 0u; dx < 2u; ++dx) {
          threadgroup bfloat* a_ptr0 = tg_halo + ((sg_py + dy) * kHW + dx) * 32u;
          threadgroup bfloat* a_ptr1 = a_ptr0 + 32u;
          const ulong tap_off = ulong((dy * 2u + dx) * p.C_in + ci);
          auto tA0 = tensor(a_ptr0, extents<int, 32, 16>(), array<int, 2>{1, 32});
          auto tA1 = tensor(a_ptr1, extents<int, 32, 16>(), array<int, 2>{1, 32});
          auto tB0 = tensor(w_base_p0 + tap_off, extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
          auto tB1 = tensor(w_base_p1 + tap_off, extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
          op.run(tA0, tB0, acc_px0);
          op.run(tA1, tB1, acc_px1);
        }
      }
    }
    if (ci + 32u < p.C_in) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (active) {
    qwen_vae_store_upsample2x_row16_vec4(
        acc_px0, acc_px1, out, bias, p, b, ih * 2u + sg_py, iw0, oc0, lane);
  }
}

// ============================================================================
// 3. Metal 4 NAX Small-Out 3x3 Conv2d (1 <= C_out <= 32, e.g. VAE conv_out 96->3)
//    Grid: (ceil(W / 32), ceil(H / 6), B), TG: (192, 1, 1) (6 SGs = 1 SG/row)
//    Fuses optional 1D bias + optional clamp(-1.0f, 1.0f) in register epilogue.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(192)]] void
qwen_image_conv2d_3x3_small_out_nax_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w [[buffer(1)]],
    const device bfloat* bias [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant QwenImageConv3x3SmallOutNaxParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint kBH = 6u;
  constexpr uint kBW = 32u;
  constexpr uint kHW = 34u;

  if (p.B == 0u || p.H == 0u || p.W == 0u || p.C_in == 0u || p.C_out == 0u || p.C_out > 32u) {
    return;
  }

  const uint ow0 = tgid.x * kBW;
  const uint oh0 = tgid.y * kBH;
  const uint b = tgid.z;
  if (b >= p.B || ow0 >= p.W || oh0 >= p.H) {
    return;
  }

  threadgroup bfloat tg_halo[(kBH + 2u) * kHW * 32u]; // 17,408 B

  const uint oh = oh0 + sg;
  const bool active = (oh < p.H);
  const bool has_right = (ow0 + 16u < p.W);

  constexpr auto desc = matmul2d_descriptor(
      16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;

  const int w_row_stride = int(9u * p.C_in);
  const int c_out_i = int(p.C_out);
  device bfloat* w_base = const_cast<device bfloat*>(w);
  auto a_proto = tensor(tg_halo, extents<int, 32, 16>(), array<int, 2>{1, 32});
  auto b_proto = tensor(w_base, extents<int, 32, 32>(), array<int, 2>{1, w_row_stride});
  auto acc0 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
  auto acc1 =
      op.template get_destination_cooperative_tensor<decltype(a_proto), decltype(b_proto), float>();
#pragma unroll
  for (ushort i = 0; i < 16; ++i) {
    acc0[i] = 0.0f;
    acc1[i] = 0.0f;
  }

  for (uint ci = 0u; ci < p.C_in; ci += 32u) {
    const uint c_rem = min(32u, p.C_in - ci);
    qwen_vae_load_halo_8x34_c32(x, tg_halo, p, b, int(oh0), int(ow0), ci, c_rem, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      if (c_rem == 32u) {
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr0 = tg_halo + ((sg + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr1 = a_ptr0 + 16u * 32u;
            device bfloat* b_ptr = w_base + ulong((ky * 3u + kx) * p.C_in + ci);
            auto tA0 = tensor(a_ptr0, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                b_ptr, dextents<int, 2>{32, c_out_i}, array<int, 2>{1, w_row_stride});
            op.run(tA0, tB, acc0);
            if (has_right) {
              auto tA1 = tensor(a_ptr1, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA1, tB, acc1);
            }
          }
        }
      } else {
        const int c_rem_i = int(c_rem);
#pragma unroll
        for (uint ky = 0u; ky < 3u; ++ky) {
#pragma unroll
          for (uint kx = 0u; kx < 3u; ++kx) {
            threadgroup bfloat* a_ptr0 = tg_halo + ((sg + ky) * kHW + kx) * 32u;
            threadgroup bfloat* a_ptr1 = a_ptr0 + 16u * 32u;
            device bfloat* b_ptr = w_base + ulong((ky * 3u + kx) * p.C_in + ci);
            // `qwen_vae_load_halo_8x34_c32` already zero-pads channels 16..31 in `tg_halo`.
            auto tA0 = tensor(a_ptr0, extents<int, 32, 16>(), array<int, 2>{1, 32});
            auto tB = tensor<device bfloat, dextents<int, 2>, tensor_inline>(
                b_ptr, dextents<int, 2>{c_rem_i, c_out_i}, array<int, 2>{1, w_row_stride});
            op.run(tA0, tB, acc0);
            if (has_right) {
              auto tA1 = tensor(a_ptr1, extents<int, 32, 16>(), array<int, 2>{1, 32});
              op.run(tA1, tB, acc1);
            }
          }
        }
      }
    }
    if (ci + 32u < p.C_in) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (active) {
    qwen_vae_store_small_out_row16(acc0, out, bias, p, b, oh, ow0, lane);
    if (has_right) {
      qwen_vae_store_small_out_row16(acc1, out, bias, p, b, oh, ow0 + 16u, lane);
    }
  }
}
