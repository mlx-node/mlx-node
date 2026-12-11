R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

// Register-resident single-block-per-head GDN prefill recurrence with optional
// fused strided-z RMSNormGated epilogue (supports both SiLU and Qwen4 Sigmoid gates,
// BF16 or FP32 norm_weight, and BF16 or FP32 beta):
// Holds 64 FP32 state elements per thread across the entire chunk (1 float4
// state read + 1 float4 state write per chunk), software-pipelining STEPS=32
// tokens of q/k/v/g/beta into shared memory with 1-hop warp shuffle reductions.
// When FUSE_GATED_NORM=true, each token's BF16 recurrence output y_bf is staged
// in-place into vs[tt][row] (0 syncs inside the recurrence loop), then all 8
// warps process the chunk's 32 tokens in parallel using pure warp-shuffle
// RMSNorm + strided-z gating and coalesced writes to [B, T, hv * 128].
//
// Shapes (row-contiguous except z which may be strided along B/T with stride(-1)==1,
// B>=1, DK=DV=128):
//   q, k:        [B, T, hk, 128] bf16
//   v:           [B, T, hv, 128] bf16
//   g:           [B, T, hv]      f32
//   beta:        [B, T, hv]      bf16 or f32 (template BETA_BF16)
//   state_in:    [B, hv, 128, 128] f32
//   z:           [B, T, hv * 128] bf16 (used when FUSE_GATED_NORM=true)
//   norm_weight: [128] bf16 or f32 (w_is_f32 flag, used when FUSE_GATED_NORM=true)
//   y_out:       [B, T, hv * 128] (or [B, T, hv, 128]) bf16
//   state_out:   [B, hv, 128, 128] f32
// Grid: dim3(hv, B, 1), Block: dim3(256, 1, 1) -> 128 dv rows/block, 2 threads/row.
namespace gdn_pf {

constexpr int DK = 128;
constexpr int DV = 128;
constexpr int ROWS = 128;
constexpr int STEPS = 32;

__device__ __forceinline__ float4 widen_bf16x4(uint2 w) {
  const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  return make_float4(
      __low2float(a), __high2float(a), __low2float(b), __high2float(b));
}

template <bool SIGMOID_GATE>
__device__ __forceinline__ nv_bfloat16 gate_norm_elem(
    float yv, float wv, float zval, float rms_factor) {
  if constexpr (SIGMOID_GATE) {
    // rms_factor is denom = sqrtf(mean_sq + eps); matches qwen4_exp exact boundary.
    const nv_bfloat16 normed = __float2bfloat16_rn((yv / rms_factor) * wv);
    const float sig_y = 1.0f / (1.0f + expf(fabsf(zval)));
    const float sig = (zval < 0.0f) ? sig_y : (1.0f - sig_y);
    return __float2bfloat16_rn(sig * __bfloat162float(normed));
  } else {
    // rms_factor is inv_rms = rsqrtf(mean_sq + eps); matches qwen3.5 SiLU boundary.
    const nv_bfloat16 sc = __float2bfloat16_rn(yv * rms_factor);
    const nv_bfloat16 normed = __float2bfloat16_rn(wv * __bfloat162float(sc));
    const float sig_y = 1.0f / (1.0f + expf(fabsf(zval)));
    const nv_bfloat16 sig =
        __float2bfloat16_rn(zval < 0.0f ? sig_y : (1.0f - sig_y));
    const nv_bfloat16 silu =
        __float2bfloat16_rn(zval * __bfloat162float(sig));
    return __float2bfloat16_rn(
        __bfloat162float(silu) * __bfloat162float(normed));
  }
}

template <bool BETA_BF16, int R = ROWS>
struct Prefetch {
  static constexpr int THR = 2 * R;
  static constexpr int KQ = STEPS * (DK / 4) / THR;      // 4 (R=128) or 8 (R=64)
  static constexpr int V_COLS = R / 8;                   // 16 (R=128) or 8 (R=64)
  static constexpr int V_SHIFT = (R == 128) ? 4 : 3;
  static constexpr int VV = STEPS * V_COLS / THR;        // 2 for both R=128 and R=64
  uint2 kr[KQ];
  uint2 qr[KQ];
  uint4 vr[VV];
  float gr;
  float br;

  __device__ __forceinline__ void fetch(
      const nv_bfloat16* __restrict__ q,
      const nv_bfloat16* __restrict__ k,
      const nv_bfloat16* __restrict__ v,
      const float* __restrict__ g,
      const void* __restrict__ beta,
      int t0, int W, int hk, int hv, int head, int key_head, int row_base = 0) {
    const int tid = threadIdx.x;
#pragma unroll
    for (int it = 0; it < KQ; ++it) {
      const int i = tid + it * THR;
      const int st = i >> 5;
      const int c = i & 31;
      const int t = min(t0 + st, W - 1);
      const size_t at = ((size_t)t * hk + key_head) * DK + 4 * c;
      kr[it] = *reinterpret_cast<const uint2*>(k + at);
      qr[it] = *reinterpret_cast<const uint2*>(q + at);
    }
#pragma unroll
    for (int it = 0; it < VV; ++it) {
      const int i = tid + it * THR;
      const int st = i >> V_SHIFT;
      const int c = i & (V_COLS - 1);
      const int t = min(t0 + st, W - 1);
      const size_t at = ((size_t)t * hv + head) * DV + row_base + 8 * c;
      vr[it] = *reinterpret_cast<const uint4*>(v + at);
    }
    if (tid < STEPS) {
      const size_t at = (size_t)min(t0 + tid, W - 1) * hv + head;
      gr = g[at];
      if constexpr (BETA_BF16) {
        br = __bfloat162float(reinterpret_cast<const nv_bfloat16*>(beta)[at]);
      } else {
        br = reinterpret_cast<const float*>(beta)[at];
      }
    }
  }

  __device__ __forceinline__ void store(
      float4 (*ks)[DK / 4], float4 (*qs)[DK / 4],
      float* gs, float* bs, nv_bfloat16 (*vs)[R]) const {
    const int tid = threadIdx.x;
#pragma unroll
    for (int it = 0; it < KQ; ++it) {
      const int i = tid + it * THR;
      ks[i >> 5][i & 31] = widen_bf16x4(kr[it]);
      qs[i >> 5][i & 31] = widen_bf16x4(qr[it]);
    }
#pragma unroll
    for (int it = 0; it < VV; ++it) {
      const int i = tid + it * THR;
      *reinterpret_cast<uint4*>(&vs[i >> V_SHIFT][8 * (i & (V_COLS - 1))]) = vr[it];
    }
    if (tid < STEPS) {
      gs[tid] = gr;
      bs[tid] = br;
    }
  }
};

} // namespace gdn_pf
)cuda"
R"cuda(
template <bool BETA_BF16, bool FUSE_GATED_NORM, bool SIGMOID_GATE = false, bool HAS_CAPTURE = false>
__global__ __launch_bounds__(256) void mlx_gdn_prefill_chain_cuda_kernel(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const void* __restrict__ beta,
    const float* state_in,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_weight,
    nv_bfloat16* __restrict__ y_out,
    float* state_out,
    int W, int hk, int hv, int tiled_heads,
    long long z_stride_b, long long z_stride_t, float eps, int w_is_f32 = 0,
    int capture_step = 0, float* state_cap_out = nullptr) {
  using namespace gdn_pf;
  // Static SMEM: 16384 + 16384 + 128 + 128 + 8192 + 512 = 41728 bytes (<= 48 KB).
  __shared__ float4 ks[STEPS][DK / 4];
  __shared__ float4 qs[STEPS][DK / 4];
  __shared__ float gs[STEPS];
  __shared__ float bs[STEPS];
  __shared__ __align__(16) nv_bfloat16 vs[STEPS][ROWS];
  [[maybe_unused]] __shared__ __align__(16) float ws[DV];

  const int head = blockIdx.x;
  const int b = blockIdx.y;
  const int row = threadIdx.x >> 1;
  const int half = threadIdx.x & 1;
  const int key_head = tiled_heads ? (head % hk) : (head / (hv / hk));

  const size_t qk_b_off = static_cast<size_t>(b) * W * hk * DK;
  const size_t v_b_off = static_cast<size_t>(b) * W * hv * DV;
  const size_t gb_b_off = static_cast<size_t>(b) * W * hv;
  q += qk_b_off;
  k += qk_b_off;
  v += v_b_off;
  g += gb_b_off;
  if constexpr (BETA_BF16) {
    beta = reinterpret_cast<const nv_bfloat16*>(beta) + gb_b_off;
  } else {
    beta = reinterpret_cast<const float*>(beta) + gb_b_off;
  }
  y_out += v_b_off;

  if constexpr (FUSE_GATED_NORM) {
    if (threadIdx.x < DV) {
      ws[threadIdx.x] = w_is_f32
          ? reinterpret_cast<const float*>(norm_weight)[threadIdx.x]
          : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(norm_weight)[threadIdx.x]);
    }
  }

  float s[64];
  const float* s0 = state_in + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float4 t = *reinterpret_cast<const float4*>(s0 + 8 * j + 4 * half);
    s[4 * j + 0] = t.x;
    s[4 * j + 1] = t.y;
    s[4 * j + 2] = t.z;
    s[4 * j + 3] = t.w;
  }

  Prefetch<BETA_BF16> pf;
  pf.fetch(q, k, v, g, beta, 0, W, hk, hv, head, key_head);
  for (int t0 = 0; t0 < W; t0 += STEPS) {
    const int n = min(STEPS, W - t0);
    __syncthreads();
    pf.store(ks, qs, gs, bs, vs);
    __syncthreads();
    if (t0 + STEPS < W) {
      pf.fetch(q, k, v, g, beta, t0 + STEPS, W, hk, hv, head, key_head);
    }
    for (int tt = 0; tt < n; ++tt) {
      const float gt = gs[tt];
      const float bt = bs[tt];
      const float vt = __bfloat162float(vs[tt][row]);
      float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float4 kk = ks[tt][2 * j + half];
        s[4 * j + 0] *= gt;
        s[4 * j + 1] *= gt;
        s[4 * j + 2] *= gt;
        s[4 * j + 3] *= gt;
        m0 = __fmaf_rn(s[4 * j + 0], kk.x, m0);
        m1 = __fmaf_rn(s[4 * j + 1], kk.y, m1);
        m2 = __fmaf_rn(s[4 * j + 2], kk.z, m2);
        m3 = __fmaf_rn(s[4 * j + 3], kk.w, m3);
      }
      float mem = (m0 + m1) + (m2 + m3);
      mem += __shfl_xor_sync(0xffffffffu, mem, 1);
      const float delta = (vt - mem) * bt;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float4 kk = ks[tt][2 * j + half];
        const float4 qq = qs[tt][2 * j + half];
        s[4 * j + 0] = __fmaf_rn(kk.x, delta, s[4 * j + 0]);
        s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
        s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
        s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
        o0 = __fmaf_rn(s[4 * j + 0], qq.x, o0);
        o1 = __fmaf_rn(s[4 * j + 1], qq.y, o1);
        o2 = __fmaf_rn(s[4 * j + 2], qq.z, o2);
        o3 = __fmaf_rn(s[4 * j + 3], qq.w, o3);
      }
      float out = (o0 + o1) + (o2 + o3);
      out += __shfl_xor_sync(0xffffffffu, out, 1);
      if (half == 0) {
        const nv_bfloat16 y_bf = __float2bfloat16_rn(out);
        if constexpr (FUSE_GATED_NORM) {
          // Reuse vs[tt][row] in place: both half=0 and half=1 in this warp
          // have already consumed vs[tt][row] before the shuffle above.
          vs[tt][row] = y_bf;
        } else {
          const size_t yat = ((size_t)(t0 + tt) * hv + head) * DV + row;
          y_out[yat] = y_bf;
        }
      }
      if constexpr (HAS_CAPTURE) {
        if (t0 + tt + 1 == capture_step) {
          float* sc = state_cap_out + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float4*>(sc + 8 * j + 4 * half) =
                make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
          }
        }
      }
    }
    if constexpr (FUSE_GATED_NORM) {
      __syncthreads();
      const int warp = threadIdx.x >> 5;
      const int lane = threadIdx.x & 31;
      const nv_bfloat16* const z_b = z + static_cast<long long>(b) * z_stride_b;
      const bool z_vec4 =
          (((reinterpret_cast<unsigned long long>(z_b) |
             (unsigned long long)(z_stride_t * 2)) & 7ull) == 0);
      // Issue all 4 tokens' z loads for this warp up front (4x MLP) while
      // keeping ws[4*lane..4*lane+3] in registers.
      uint2 zv[4];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int tt = warp + m * 8;
        if (tt < n) {
          const long long z_row =
              (long long)(t0 + tt) * z_stride_t + (long long)head * DV;
          if (z_vec4) {
            zv[m] = reinterpret_cast<const uint2*>(z_b + z_row)[lane];
          } else {
            nv_bfloat16 tmp[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              tmp[k] = z_b[z_row + 4 * lane + k];
            }
            zv[m] = *reinterpret_cast<const uint2*>(tmp);
          }
        }
      }
      const float4 wf = reinterpret_cast<const float4*>(ws)[lane];
#pragma unroll
      for (int m = 0; m < 4; ++m) {
        const int tt = warp + m * 8;
        if (tt < n) {
          const float4 yf = widen_bf16x4(reinterpret_cast<const uint2*>(vs[tt])[lane]);
          float sq = (yf.x * yf.x + yf.y * yf.y) + (yf.z * yf.z + yf.w * yf.w);
#pragma unroll
          for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
          }
          const float rms_factor = SIGMOID_GATE
              ? sqrtf(sq * (1.0f / 128.0f) + eps)
              : rsqrtf(sq * (1.0f / 128.0f) + eps);
          const float4 zf = widen_bf16x4(zv[m]);
          nv_bfloat16 out4[4];
          out4[0] = gate_norm_elem<SIGMOID_GATE>(yf.x, wf.x, zf.x, rms_factor);
          out4[1] = gate_norm_elem<SIGMOID_GATE>(yf.y, wf.y, zf.y, rms_factor);
          out4[2] = gate_norm_elem<SIGMOID_GATE>(yf.z, wf.z, zf.z, rms_factor);
          out4[3] = gate_norm_elem<SIGMOID_GATE>(yf.w, wf.w, zf.w, rms_factor);
          const size_t y_row = ((size_t)(t0 + tt) * hv + head) * DV;
          reinterpret_cast<uint2*>(y_out + y_row)[lane] =
              *reinterpret_cast<const uint2*>(out4);
        }
      }
    }
  }

  float* s1 = state_out + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    *reinterpret_cast<float4*>(s1 + 8 * j + 4 * half) =
        make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
  }
}
)cuda"
R"cuda(
// 64-row split GDN prefill recurrence (2 CTAs per head, 128 threads/CTA):
// Doubles CTA count (e.g. 32 -> 64 CTAs on Qwen3.5 hv=32, B=1) to saturate all
// 48 SMs on GB10 in a single wave! Static SMEM = 37,120 B (2 CTAs/SM <= 99 KB).
// Bit-for-bit identical recurrence math to the 128-row kernel.
// Grid: dim3(hv, 2, B), Block: dim3(128, 1, 1).
template <bool BETA_BF16, bool HAS_CAPTURE = false>
__global__ __launch_bounds__(128) void mlx_gdn_prefill_chain_split64_cuda_kernel(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const void* __restrict__ beta,
    const float* state_in,
    nv_bfloat16* __restrict__ y_out,
    float* state_out,
    int W, int hk, int hv, int tiled_heads,
    int capture_step = 0, float* state_cap_out = nullptr) {
  using namespace gdn_pf;
  constexpr int R = 64;
  __shared__ float4 ks[STEPS][DK / 4];
  __shared__ float4 qs[STEPS][DK / 4];
  __shared__ float gs[STEPS];
  __shared__ float bs[STEPS];
  __shared__ __align__(16) nv_bfloat16 vs[STEPS][R];

  const int head = blockIdx.x;
  const int row_base = static_cast<int>(blockIdx.y) * R;
  const int b = blockIdx.z;
  const int row_loc = threadIdx.x >> 1;
  const int row = row_base + row_loc;
  const int half = threadIdx.x & 1;
  const int key_head = tiled_heads ? (head % hk) : (head / (hv / hk));

  const size_t qk_b_off = static_cast<size_t>(b) * W * hk * DK;
  const size_t v_b_off = static_cast<size_t>(b) * W * hv * DV;
  const size_t gb_b_off = static_cast<size_t>(b) * W * hv;
  q += qk_b_off;
  k += qk_b_off;
  v += v_b_off;
  g += gb_b_off;
  if constexpr (BETA_BF16) {
    beta = reinterpret_cast<const nv_bfloat16*>(beta) + gb_b_off;
  } else {
    beta = reinterpret_cast<const float*>(beta) + gb_b_off;
  }
  y_out += v_b_off;

  float s[64];
  const float* s0 = state_in + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float4 t = *reinterpret_cast<const float4*>(s0 + 8 * j + 4 * half);
    s[4 * j + 0] = t.x;
    s[4 * j + 1] = t.y;
    s[4 * j + 2] = t.z;
    s[4 * j + 3] = t.w;
  }

  Prefetch<BETA_BF16, R> pf;
  pf.fetch(q, k, v, g, beta, 0, W, hk, hv, head, key_head, row_base);
  for (int t0 = 0; t0 < W; t0 += STEPS) {
    const int n = min(STEPS, W - t0);
    __syncthreads();
    pf.store(ks, qs, gs, bs, vs);
    __syncthreads();
    if (t0 + STEPS < W) {
      pf.fetch(q, k, v, g, beta, t0 + STEPS, W, hk, hv, head, key_head, row_base);
    }
    for (int tt = 0; tt < n; ++tt) {
      const float gt = gs[tt];
      const float bt = bs[tt];
      const float vt = __bfloat162float(vs[tt][row_loc]);
      float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float4 kk = ks[tt][2 * j + half];
        s[4 * j + 0] *= gt;
        s[4 * j + 1] *= gt;
        s[4 * j + 2] *= gt;
        s[4 * j + 3] *= gt;
        m0 = __fmaf_rn(s[4 * j + 0], kk.x, m0);
        m1 = __fmaf_rn(s[4 * j + 1], kk.y, m1);
        m2 = __fmaf_rn(s[4 * j + 2], kk.z, m2);
        m3 = __fmaf_rn(s[4 * j + 3], kk.w, m3);
      }
      float mem = (m0 + m1) + (m2 + m3);
      mem += __shfl_xor_sync(0xffffffffu, mem, 1);
      const float delta = (vt - mem) * bt;
      float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        const float4 kk = ks[tt][2 * j + half];
        const float4 qq = qs[tt][2 * j + half];
        s[4 * j + 0] = __fmaf_rn(kk.x, delta, s[4 * j + 0]);
        s[4 * j + 1] = __fmaf_rn(kk.y, delta, s[4 * j + 1]);
        s[4 * j + 2] = __fmaf_rn(kk.z, delta, s[4 * j + 2]);
        s[4 * j + 3] = __fmaf_rn(kk.w, delta, s[4 * j + 3]);
        o0 = __fmaf_rn(s[4 * j + 0], qq.x, o0);
        o1 = __fmaf_rn(s[4 * j + 1], qq.y, o1);
        o2 = __fmaf_rn(s[4 * j + 2], qq.z, o2);
        o3 = __fmaf_rn(s[4 * j + 3], qq.w, o3);
      }
      float out = (o0 + o1) + (o2 + o3);
      out += __shfl_xor_sync(0xffffffffu, out, 1);
      if (half == 0) {
        const size_t yat = ((size_t)(t0 + tt) * hv + head) * DV + row;
        y_out[yat] = __float2bfloat16_rn(out);
      }
      if constexpr (HAS_CAPTURE) {
        if (t0 + tt + 1 == capture_step) {
          float* sc = state_cap_out + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            *reinterpret_cast<float4*>(sc + 8 * j + 4 * half) =
                make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
          }
        }
      }
    }
  }

  float* s1 = state_out + (((size_t)b * hv + head) * DV + row) * DK;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    *reinterpret_cast<float4*>(s1 + 8 * j + 4 * half) =
        make_float4(s[4 * j + 0], s[4 * j + 1], s[4 * j + 2], s[4 * j + 3]);
  }
}

// Lightweight post-recurrence RMSNormGated epilogue paired with split64.
// 1 warp per (b, t, head), 8 warps/CTA; bit-exact with fused gate_norm_elem.
// Grid: dim3((W * hv + 7) / 8, B, 1), Block: dim3(32, 8, 1).
template <bool SIGMOID_GATE>
__global__ __launch_bounds__(256) void mlx_gdn_post_gated_norm_cuda_kernel(
    const nv_bfloat16* __restrict__ y_in,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_weight,
    nv_bfloat16* __restrict__ y_out,
    int W, int hv, long long z_stride_b, long long z_stride_t,
    float eps, int w_is_f32) {
  using namespace gdn_pf;
  __shared__ __align__(16) float ws[DV];
  const int tid = threadIdx.y * 32 + threadIdx.x;
  if (tid < DV) {
    ws[tid] = w_is_f32
        ? reinterpret_cast<const float*>(norm_weight)[tid]
        : __bfloat162float(reinterpret_cast<const nv_bfloat16*>(norm_weight)[tid]);
  }
  __syncthreads();

  const int idx = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.y);
  const int total = W * hv;
  if (idx >= total) return;

  const int b = static_cast<int>(blockIdx.y);
  const int t = idx / hv;
  const int head = idx - t * hv;
  const int lane = static_cast<int>(threadIdx.x);

  const size_t y_row = (static_cast<size_t>(b) * total + idx) * DV;
  const float4 yf = widen_bf16x4(reinterpret_cast<const uint2*>(y_in + y_row)[lane]);
  const float4 wf = reinterpret_cast<const float4*>(ws)[lane];

  const nv_bfloat16* const z_b = z + static_cast<long long>(b) * z_stride_b;
  const bool z_vec4 =
      (((reinterpret_cast<unsigned long long>(z_b) |
         static_cast<unsigned long long>(z_stride_t * 2)) & 7ull) == 0);
  const long long z_row =
      static_cast<long long>(t) * z_stride_t + static_cast<long long>(head) * DV;
  uint2 zv;
  if (z_vec4) {
    zv = reinterpret_cast<const uint2*>(z_b + z_row)[lane];
  } else {
    nv_bfloat16 tmp[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      tmp[k] = z_b[z_row + 4 * lane + k];
    }
    zv = *reinterpret_cast<const uint2*>(tmp);
  }

  float sq = (yf.x * yf.x + yf.y * yf.y) + (yf.z * yf.z + yf.w * yf.w);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sq += __shfl_xor_sync(0xffffffffu, sq, off);
  }
  const float rms_factor = SIGMOID_GATE
      ? sqrtf(sq * (1.0f / 128.0f) + eps)
      : rsqrtf(sq * (1.0f / 128.0f) + eps);
  const float4 zf = widen_bf16x4(zv);

  nv_bfloat16 out4[4];
  out4[0] = gate_norm_elem<SIGMOID_GATE>(yf.x, wf.x, zf.x, rms_factor);
  out4[1] = gate_norm_elem<SIGMOID_GATE>(yf.y, wf.y, zf.y, rms_factor);
  out4[2] = gate_norm_elem<SIGMOID_GATE>(yf.z, wf.z, zf.z, rms_factor);
  out4[3] = gate_norm_elem<SIGMOID_GATE>(yf.w, wf.w, zf.w, rms_factor);
  reinterpret_cast<uint2*>(y_out + y_row)[lane] =
      *reinterpret_cast<const uint2*>(out4);
}
)cuda"
R"cuda(
// 3-Stage BT=64 FlashLinearAttention (FLA) Tensor-Core GDN prefill pipeline.
// Stage 1 (prep_wu):   100% parallel across all (chunk, head, B) CTAs.
//                      Forms K@K^T, exact FP32 M=(I+A)^-1, W=M@(diag(beta*g_cum)*K),
//                      U=M@(diag(beta)*V), chunk decay metadata, and K_suf scale.
// Stage 2 (state_scan): 4 CTAs/head (V=32), 30.4 KB SMEM (3 CTAs/SM -> 1 wave on
//                      48 SMs!), FP32 state in registers across only ceil(W/64)
//                      sequential steps; overwrites u_buf with u_corr and writes o_inter.
// Stage 3 (intra_out): 100% parallel across all (chunk, head, B) CTAs; computes
//                      P@u_corr + o_inter and fuses strided-z RMSNormGated directly.
namespace gdn_fla {

constexpr int D = 128;
constexpr int BT = 64;
constexpr int V = 32;
constexpr int WARPS = 8;

__device__ __forceinline__ int lane_id() {
  return threadIdx.x;
}

__device__ __forceinline__ int acc_row(int i) {
  return (i / 2) * 8 + lane_id() / 4;
}

__device__ __forceinline__ int acc_col(int i) {
  return 2 * (lane_id() % 4) + (i & 1);
}

struct Acc {
  float x[4];
};

struct AFrag {
  unsigned int x[4];
};

struct BFrag {
  unsigned int x[2];
};

__device__ __forceinline__ void make_f16_scale(
    float amax, float& scale, float& inv_scale) {
  if (amax > 1e-32f) {
    scale = amax * (1.0f / 32768.0f);
    inv_scale = 32768.0f / amax;
  } else {
    scale = 0.0f;
    inv_scale = 0.0f;
  }
}

__device__ __forceinline__ float clamp_f16_range(float x) {
  return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

// STRIDE is measured in 32-bit packed 16-bit pairs (128-byte swizzle).
template <int STRIDE>
__device__ __forceinline__ int swizzle_pair(int offset, int row) {
  constexpr int BYTES = STRIDE * 4;
  static_assert(BYTES % 16 == 0, "ldmatrix row must be 16-byte aligned");
  if constexpr (BYTES % 32 != 0) {
    return offset;
  } else if constexpr (BYTES % 64 != 0) {
    return offset ^ (((row / 4) % 2) << 2);
  } else if constexpr (BYTES % 128 != 0) {
    return offset ^ (((row / 2) % 4) << 2);
  } else {
    return offset ^ ((row % 8) << 2);
  }
}

template <typename T, int R, int COLS>
struct alignas(16) Tile16 {
  T data[R * COLS];

  static __device__ __forceinline__ int index(int r, int c) {
    return 2 * swizzle_pair<COLS / 2>(r * (COLS / 2) + c / 2, r) + (c & 1);
  }

  __device__ __forceinline__ void store(int r, int c, T x) {
    data[index(r, c)] = x;
  }

  // Store 2 consecutive __half elements at (r, c) where c % 2 == 0.
  __device__ __forceinline__ void store2_f2(int r, int c, float2 x) {
    *reinterpret_cast<__half2*>(data + index(r, c)) = __float22half2_rn(x);
  }

  // Store 2 consecutive __half elements (pre-packed __half2) at (r, c), c % 2 == 0.
  __device__ __forceinline__ void store2_h2(int r, int c, __half2 x) {
    *reinterpret_cast<__half2*>(data + index(r, c)) = x;
  }

  // Load 2 consecutive __half elements at (r, c) where c % 2 == 0.
  __device__ __forceinline__ __half2 load2_h2(int r, int c) const {
    return *reinterpret_cast<const __half2*>(data + index(r, c));
  }

  // Store 4 consecutive 16-bit elements at (r, c) where c % 4 == 0.
  __device__ __forceinline__ void store4(int r, int c, uint2 x) {
    *reinterpret_cast<uint2*>(data + index(r, c)) = x;
  }

  // Store 8 consecutive 16-bit elements at (r, c) where c % 8 == 0.
  // swizzle_pair operates at 16-byte granularity, so index(r, c) is 16B-aligned
  // and contiguous for all 8 elements.
  __device__ __forceinline__ void store8(int r, int c, uint4 x) {
    *reinterpret_cast<uint4*>(data + index(r, c)) = x;
  }

  // Load 8 consecutive 16-bit elements at (r, c) where c % 8 == 0.
  __device__ __forceinline__ uint4 load8(int r, int c) const {
    return *reinterpret_cast<const uint4*>(data + index(r, c));
  }
};

template <int R, int COLS>
struct alignas(16) MatrixHiLo {
  nv_bfloat16 hi[R * COLS];
  nv_bfloat16 lo[R * COLS];

  static __device__ __forceinline__ int index(int r, int c) {
    return 2 * swizzle_pair<COLS / 2>(r * (COLS / 2) + c / 2, r) + (c & 1);
  }

  __device__ __forceinline__ void store(int r, int c, float x) {
    const int i = index(r, c);
    const nv_bfloat16 h = __float2bfloat16_rn(x);
    hi[i] = h;
    lo[i] = __float2bfloat16_rn(x - __bfloat162float(h));
  }
};

template <typename SharedT>
__device__ __forceinline__ float decay_prod(
    const SharedT& s, int lo, int hi) {
  if (lo > hi) {
    return 1.0f;
  }
  if (!s.extreme) {
    return expf(lo == 0 ? s.pref[hi] : (s.pref[hi] - s.pref[lo - 1]));
  }
  const int len = hi - lo + 1;
  const unsigned long long range_mask =
      (len >= 64) ? ~0ull : (((1ull << len) - 1ull) << lo);
  if (s.zmask & range_mask) {
    return 0.0f;
  }
  float sum = 0.0f;
  for (int m = lo; m <= hi; ++m) {
    sum += s.log_g[m];
  }
  return expf(sum);
}

template <int STRIDE, bool TRANS>
__device__ __forceinline__ AFrag load_a_packed(
    const unsigned int* base, int offset) {
  AFrag a = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = lane_id();
  const int i = lane % 16;
  const int j = (lane / 16) * 4;
  const int ij = swizzle_pair<STRIDE>(offset + i * STRIDE + j, i);
  const unsigned int addr =
      static_cast<unsigned int>(__cvta_generic_to_shared(base + ij));
  if constexpr (TRANS) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x[0]), "=r"(a.x[2]), "=r"(a.x[1]), "=r"(a.x[3])
        : "r"(addr));
  } else {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(a.x[0]), "=r"(a.x[1]), "=r"(a.x[2]), "=r"(a.x[3])
        : "r"(addr));
  }
#else
  (void)base;
  (void)offset;
#endif
  return a;
}

template <int STRIDE, bool TRANS>
__device__ __forceinline__ BFrag load_b_packed(
    const unsigned int* base, int offset) {
  BFrag b = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = lane_id();
  if constexpr (TRANS) {
    const int i = lane % 16;
    const int ij = swizzle_pair<STRIDE>(offset + i * STRIDE, i);
    const unsigned int addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(base + ij));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x[0]), "=r"(b.x[1])
        : "r"(addr));
  } else {
    const int i = lane % 8;
    const int j = ((lane / 8) * 4) % 8;
    const int ij = swizzle_pair<STRIDE>(offset + i * STRIDE + j, i);
    const unsigned int addr =
        static_cast<unsigned int>(__cvta_generic_to_shared(base + ij));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(b.x[0]), "=r"(b.x[1])
        : "r"(addr));
  }
#else
  (void)base;
  (void)offset;
#endif
  return b;
}

template <bool TRANS, typename T, int R, int COLS>
__device__ __forceinline__ AFrag load_a(
    const Tile16<T, R, COLS>& m, int row, int col) {
  const auto* packed = reinterpret_cast<const unsigned int*>(m.data);
  const int offset = TRANS ? col * (COLS / 2) + row / 2
                           : row * (COLS / 2) + col / 2;
  return load_a_packed<COLS / 2, TRANS>(packed, offset);
}

template <bool TRANS, typename T, int R, int COLS>
__device__ __forceinline__ BFrag load_b(
    const Tile16<T, R, COLS>& m, int row, int col) {
  const auto* packed = reinterpret_cast<const unsigned int*>(m.data);
  const int offset = TRANS ? col * (COLS / 2) + row / 2
                           : row * (COLS / 2) + col / 2;
  return load_b_packed<COLS / 2, TRANS>(packed, offset);
}

template <bool TRANS, int R, int COLS>
__device__ __forceinline__ AFrag load_a(
    const MatrixHiLo<R, COLS>& m, int row, int col, bool low) {
  const auto* packed =
      reinterpret_cast<const unsigned int*>(low ? m.lo : m.hi);
  const int offset = TRANS ? col * (COLS / 2) + row / 2
                           : row * (COLS / 2) + col / 2;
  return load_a_packed<COLS / 2, TRANS>(packed, offset);
}

__device__ __forceinline__ void mma_bf16(
    Acc& c, const AFrag& a, const BFrag& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]),
        "r"(b.x[0]), "r"(b.x[1]));
#else
  (void)c; (void)a; (void)b;
#endif
}

__device__ __forceinline__ void mma_f16(
    Acc& c, const AFrag& a, const BFrag& b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]),
        "r"(b.x[0]), "r"(b.x[1]));
#else
  (void)c; (void)a; (void)b;
#endif
}

template <int K, bool TA, bool TB, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_bf16(
    Acc& c, const Tile16<nv_bfloat16, AR, AC>& a,
    const Tile16<nv_bfloat16, BR, BC>& b, int row, int col) {
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    const AFrag af = load_a<TA>(a, row, k);
    const BFrag bf = load_b<TB>(b, col, k);
    mma_bf16(c, af, bf);
  }
}

template <int K, bool TA, bool TB, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_hilo_bf16(
    Acc& c, const MatrixHiLo<AR, AC>& a,
    const Tile16<nv_bfloat16, BR, BC>& b, int row, int col) {
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    const AFrag ah = load_a<TA>(a, row, k, false);
    const AFrag al = load_a<TA>(a, row, k, true);
    const BFrag bf = load_b<TB>(b, col, k);
    mma_bf16(c, al, bf);
    mma_bf16(c, ah, bf);
  }
}

template <int K, bool TA, bool TB, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product_f16(
    Acc& c, const Tile16<__half, AR, AC>& a,
    const Tile16<__half, BR, BC>& b, int row, int col) {
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    const AFrag af = load_a<TA>(a, row, k);
    const BFrag bf = load_b<TB>(b, col, k);
    mma_f16(c, af, bf);
  }
}

struct alignas(128) SharedStage1 {
  union {
    Tile16<nv_bfloat16, BT, D> kv;     // 16,384 B (holds K, then V)
    Tile16<__half, BT, D> w_tile;      // 16,384 B (staged W for coalesced uint4 flush)
    Tile16<__half, BT, V> u_tiles[4];  // 16,384 B (staged v-tile-major U for uint4 flush)
  } buf;                               // 16,384 B
  union {
    float lower[BT * BT];            // 16,384 B (strictly lower A in FP32)
    MatrixHiLo<BT, BT> m_hilo;       // 16,384 B (M^W, then M^U in bf16 hi+lo)
  } mat;                             // 16,384 B
  float pref[BT];                    //    256 B
  float log_g[BT];                   //    256 B
  float beta[BT];                    //    256 B
  float k_row_max[BT];               //    256 B
  float row_max[2][BT];              //    512 B
  unsigned long long zmask;          //      8 B
  int extreme;                       //      4 B
};
static_assert(sizeof(SharedStage1) <= 48 * 1024, "Stage 1 SMEM <= 48 KB");

struct alignas(128) SharedStage2 {
  union {
    Tile16<__half, D, V> s_S;        //  8,192 B (quantized state S)
    Tile16<__half, BT, V> o_stage;   //  4,096 B (staged o_inter after Q @ S)
  } sv;                              //  8,192 B
  Tile16<__half, BT, D> x_tile;      // 16,384 B (W, then Q, then K_suf)
  Tile16<__half, BT, V> s_u_corr;    //  4,096 B (U loaded via cp.async, then col-scaled u_corr)
  float s_max[8][V];                 //  1,024 B
  float pref[BT];                    //    256 B
  float log_g[BT];                   //    256 B
  float w_scale[BT];                 //    256 B (W row scale, then Q row scale)
  float u_scale[BT];                 //    256 B
  float s_col_scale[V];              //    128 B
  float s_col_inv_scale[V];          //    128 B
  float uc_col_scale[V];             //    128 B
  unsigned long long zmask;          //      8 B
  int extreme;                       //      4 B
  float k_suf_scale;                 //      4 B
};
static_assert(sizeof(SharedStage2) <= 32 * 1024, "Stage 2 SMEM <= 32 KB for 3 CTAs/SM");

struct alignas(128) SharedStage3 {
  union {
    struct {
      Tile16<nv_bfloat16, BT, D> q;  // 16,384 B
      Tile16<nv_bfloat16, BT, D> k;  // 16,384 B
    } qk;                            // 32,768 B
    struct {
      Tile16<__half, BT, BT> p;      //  8,192 B
      Tile16<__half, BT, D> u;       // 16,384 B
    } pu;                            // 24,576 B
    nv_bfloat16 y_stage[BT][D];      // 16,384 B (for fused RMSNormGated)
  } buf;                             // 32,768 B
  float pref[BT];                    //    256 B
  float log_g[BT];                   //    256 B
  float p_scale[BT];                 //    256 B
  float p_half_max[2][BT];           //    512 B
  float u_col_scale[D];              //    512 B
  float o_row_scale[4][BT];          //  1,024 B
  float ws[D];                       //    512 B
  unsigned long long zmask;          //      8 B
  int extreme;                       //      4 B
};
static_assert(sizeof(SharedStage3) <= 48 * 1024, "Stage 3 SMEM <= 48 KB");

}  // namespace gdn_fla
)cuda"
R"cuda(
// Stage 1: Parallel BT=64 WY preparation across all (chunk, head, B) CTAs.
// Grid: dim3(num_chunks, hv, B), Block: dim3(32, 8, 1).
template <bool BETA_BF16>
__global__ __launch_bounds__(256, 2) void mlx_gdn_fla_prep_wu_cuda_kernel(
    const nv_bfloat16* __restrict__ k,
    const nv_bfloat16* __restrict__ v,
    const float* __restrict__ g,
    const void* __restrict__ beta,
    __half* __restrict__ w_buf,
    float* __restrict__ w_scale,
    __half* __restrict__ u_buf,
    float* __restrict__ u_scale,
    float* __restrict__ g_cum_out,
    float* __restrict__ log_g_out,
    unsigned long long* __restrict__ chunk_zmask,
    unsigned char* __restrict__ chunk_flags,
    float* __restrict__ chunk_k_scale,
    int W, int hk, int hv, int tiled_heads, int num_chunks) {
  using namespace gdn_fla;
  __shared__ SharedStage1 s;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int half_w = lane >> 4;
  const int c8 = lane & 15;
  const int cidx = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int t0 = cidx * BT;
  const int valid = min(BT, W - t0);
  const int key_head = tiled_heads ? (head % hk) : (head / (hv / hk));

  const size_t bh = static_cast<size_t>(b) * hv + head;
  const nv_bfloat16* k_b = k + static_cast<size_t>(b) * W * hk * D;
  const nv_bfloat16* v_b = v + static_cast<size_t>(b) * W * hv * D;
  const size_t gb_off = static_cast<size_t>(b) * W * hv;
  const float* g_b = g + gb_off;

  const size_t meta_idx = bh * num_chunks + cidx;
  __half* w_chunk = w_buf + meta_idx * (BT * D);
  float* wsc_head = w_scale + bh * W;
  __half* u_chunk = u_buf + meta_idx * (BT * D);
  float* usc_head = u_scale + bh * 4 * W;
  float* gcum_head = g_cum_out + bh * W;
  float* lgg_head = log_g_out + bh * W;

  // 1A. Load K[t0..t0+valid, 0..127] via 16B uint4 into s.buf.kv and compute per-row max(|K|).
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = (warp * 2 + half_w) + j * 16;
    uint4 k8 = make_uint4(0u, 0u, 0u, 0u);
    float rm = 0.0f;
    if (r < valid) {
      const size_t off =
          (static_cast<size_t>(t0 + r) * hk + key_head) * D + 8 * c8;
      k8 = *reinterpret_cast<const uint4*>(k_b + off);
      const float4 kf0 = gdn_pf::widen_bf16x4(make_uint2(k8.x, k8.y));
      const float4 kf1 = gdn_pf::widen_bf16x4(make_uint2(k8.z, k8.w));
      const float rm0 = fmaxf(fmaxf(fabsf(kf0.x), fabsf(kf0.y)),
                              fmaxf(fabsf(kf0.z), fabsf(kf0.w)));
      const float rm1 = fmaxf(fmaxf(fabsf(kf1.x), fabsf(kf1.y)),
                              fmaxf(fabsf(kf1.z), fabsf(kf1.w)));
      rm = fmaxf(rm0, rm1);
    }
    s.buf.kv.store8(r, 8 * c8, k8);
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
      rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, off));
    }
    if (c8 == 0) {
      s.k_row_max[r] = rm;
    }
  }

  // 1B. Warp 0 computes 64-element log_g, prefix sum, zmask, extreme flag.
  if (warp == 0) {
    auto load_gb = [&](int r, float& lg, float& bt, bool& iz, bool& it) {
      lg = 0.0f;
      bt = 0.0f;
      iz = false;
      it = false;
      if (r < valid) {
        const size_t goff = static_cast<size_t>(t0 + r) * hv + head;
        const float gate = g_b[goff];
        if (gate <= 0.0f) {
          iz = true;
          it = true;
          lg = -104.0f;
        } else {
          if (gate <= 1e-30f) it = true;
          lg = logf(gate);
        }
        if constexpr (BETA_BF16) {
          bt = __bfloat162float(
              (reinterpret_cast<const nv_bfloat16*>(beta) + gb_off)[goff]);
        } else {
          bt = (reinterpret_cast<const float*>(beta) + gb_off)[goff];
        }
      }
    };
    float lg0, bt0, lg1, bt1;
    bool z0, ti0, z1, ti1;
    load_gb(lane, lg0, bt0, z0, ti0);
    load_gb(lane + 32, lg1, bt1, z1, ti1);

    const unsigned long long zm =
        static_cast<unsigned long long>(__ballot_sync(0xffffffffu, z0)) |
        (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, z1)) << 32);
    const unsigned long long tm =
        static_cast<unsigned long long>(__ballot_sync(0xffffffffu, ti0)) |
        (static_cast<unsigned long long>(__ballot_sync(0xffffffffu, ti1)) << 32);

    float p0 = lg0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, p0, off);
      if (lane >= off) p0 += prev;
    }
    const float sum0 = __shfl_sync(0xffffffffu, p0, 31);
    float p1 = lg1;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float prev = __shfl_up_sync(0xffffffffu, p1, off);
      if (lane >= off) p1 += prev;
    }
    p1 += sum0;

    const float last_p = (valid <= 32)
        ? __shfl_sync(0xffffffffu, p0, valid - 1)
        : __shfl_sync(0xffffffffu, p1, valid - 33);
    s.log_g[lane] = lg0;
    s.log_g[lane + 32] = lg1;
    s.pref[lane] = p0;
    s.pref[lane + 32] = p1;
    s.beta[lane] = bt0;
    s.beta[lane + 32] = bt1;
    if (lane < valid) {
      gcum_head[t0 + lane] = p0;
      lgg_head[t0 + lane] = lg0;
    }
    if (lane + 32 < valid) {
      gcum_head[t0 + lane + 32] = p1;
      lgg_head[t0 + lane + 32] = lg1;
    }
    if (lane == 0) {
      const int ex = (zm != 0ull || tm != 0ull || last_p <= -512.0f) ? 1 : 0;
      s.zmask = zm;
      s.extreme = ex;
      chunk_zmask[meta_idx] = zm;
      chunk_flags[meta_idx] = static_cast<unsigned char>(ex);
    }
  }
  __syncthreads();

  // 1C. Warp 0 computes exact K_suf tile scale for Stage 2.
  if (warp == 0) {
    const int r0 = lane;
    const int r1 = lane + 32;
    const float ks0 = (r0 < valid)
        ? s.k_row_max[r0] * decay_prod(s, r0 + 1, valid - 1) : 0.0f;
    const float ks1 = (r1 < valid)
        ? s.k_row_max[r1] * decay_prod(s, r1 + 1, valid - 1) : 0.0f;
    float km = fmaxf(ks0, ks1);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      km = fmaxf(km, __shfl_xor_sync(0xffffffffu, km, off));
    }
    if (lane == 0) {
      float sc, inv;
      make_f16_scale(km, sc, inv);
      chunk_k_scale[meta_idx] = sc;
    }
  }

  // 1D. Compute strictly lower A = diag(beta) * causal_strict(K @ K^T * decay).
  const int rb = warp >> 1;
  const int ch = warp & 1;
  const int r0 = rb * 16;
  const int c0_64 = ch * 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = c0_64 + j * 8;
    Acc acc = {};
    product_bf16<D, false, false>(acc, s.buf.kv, s.buf.kv, r0, c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = r0 + acc_row(i);
      const int cc = c + acc_col(i);
      const float val = (rr < valid && cc < rr)
          ? acc.x[i] * s.beta[rr] * decay_prod(s, cc + 1, rr)
          : 0.0f;
      s.mat.lower[rr * BT + cc] = val;
    }
  }
  __syncthreads();

  // 1E. Exact FP32 inversion M = (I + A)^-1 kept in 16 registers/thread.
  float m0[8], m1[8];
  const int col0 = lane;
  const int col1 = lane + 32;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = warp + r * WARPS;
    float x0 = (col0 == row) ? 1.0f
        : ((col0 < row) ? -s.mat.lower[row * BT + col0] : 0.0f);
    float x1 = (col1 == row) ? 1.0f
        : ((col1 < row) ? -s.mat.lower[row * BT + col1] : 0.0f);
    for (int pivot = row - 1; pivot > 0; --pivot) {
      const float xp = __shfl_sync(
          0xffffffffu, (pivot < 32) ? x0 : x1, pivot & 31);
      if (col0 < pivot) x0 -= xp * s.mat.lower[pivot * BT + col0];
      if (col1 < pivot) x1 -= xp * s.mat.lower[pivot * BT + col1];
    }
    m0[r] = x0;
    m1[r] = x1;
  }
  __syncthreads();

  // 1F. Materialize M^W = M * diag(beta * gamma_pref) in bf16 hi+lo.
  const float gw0 = (col0 < valid)
      ? (s.beta[col0] * decay_prod(s, 0, col0)) : 0.0f;
  const float gw1 = (col1 < valid)
      ? (s.beta[col1] * decay_prod(s, 0, col1)) : 0.0f;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = warp + r * WARPS;
    s.mat.m_hilo.store(row, col0, (row < valid && col0 <= row) ? (m0[r] * gw0) : 0.0f);
    s.mat.m_hilo.store(row, col1, (row < valid && col1 <= row) ? (m1[r] * gw1) : 0.0f);
  }
  __syncthreads();

  // 1G. W = M^W @ K (64x64 @ 64x128) -> stage in dead s.buf.w_tile, flush coalesced uint4 to w_chunk.
  const int c0_128 = ch * 64;
  const int row_lo = r0 + acc_row(0);
  const int row_hi = r0 + acc_row(2);
  Acc w_acc[8];
  float rmax0 = 0.0f;
  float rmax1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    w_acc[j] = {};
    product_hilo_bf16<BT, false, true>(
        w_acc[j], s.mat.m_hilo, s.buf.kv, r0, c0_128 + j * 8);
    rmax0 = fmaxf(rmax0, fmaxf(fabsf(w_acc[j].x[0]), fabsf(w_acc[j].x[1])));
    rmax1 = fmaxf(rmax1, fmaxf(fabsf(w_acc[j].x[2]), fabsf(w_acc[j].x[3])));
  }
  rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 1));
  rmax0 = fmaxf(rmax0, __shfl_xor_sync(0xffffffffu, rmax0, 2));
  rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 1));
  rmax1 = fmaxf(rmax1, __shfl_xor_sync(0xffffffffu, rmax1, 2));
  if ((lane & 3) == 0) {
    s.row_max[ch][row_lo] = rmax0;
    s.row_max[ch][row_hi] = rmax1;
  }
  __syncthreads();

  {
    float sc0, inv0, sc1, inv1;
    make_f16_scale(fmaxf(s.row_max[0][row_lo], s.row_max[1][row_lo]), sc0, inv0);
    make_f16_scale(fmaxf(s.row_max[0][row_hi], s.row_max[1][row_hi]), sc1, inv1);
    if (ch == 0 && (lane & 3) == 0) {
      if (row_lo < valid) wsc_head[t0 + row_lo] = sc0;
      if (row_hi < valid) wsc_head[t0 + row_hi] = sc1;
    }
    const int ac0 = acc_col(0);
    const __half2 zero2 = __float2half2_rn(0.0f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = c0_128 + j * 8 + ac0;
      s.buf.w_tile.store2_h2(
          row_lo, col,
          (row_lo < valid) ? __float22half2_rn(make_float2(
                                 clamp_f16_range(w_acc[j].x[0] * inv0),
                                 clamp_f16_range(w_acc[j].x[1] * inv0)))
                           : zero2);
      s.buf.w_tile.store2_h2(
          row_hi, col,
          (row_hi < valid) ? __float22half2_rn(make_float2(
                                 clamp_f16_range(w_acc[j].x[2] * inv1),
                                 clamp_f16_range(w_acc[j].x[3] * inv1)))
                           : zero2);
    }
  }
  __syncthreads();

#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 4;
    const int c8_w = idx & 15;
    reinterpret_cast<uint4*>(w_chunk)[idx] = s.buf.w_tile.load8(r, 8 * c8_w);
  }
  __syncthreads();

  // 1H. cp.async V into s.buf.kv overlapped with materializing M^U = M * diag(beta).
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 4;
    const int c8_v = idx & 15;
    const bool in_bounds = (r < valid);
    const size_t off =
        (static_cast<size_t>(t0 + (in_bounds ? r : 0)) * hv + head) * D + 8 * c8_v;
    ptx_cp_async16_cg_zfill(
        &s.buf.kv.data[Tile16<nv_bfloat16, BT, D>::index(r, 8 * c8_v)],
        v_b + off, in_bounds);
  }
  ptx_cp_commit();
  const float gu0 = (col0 < valid) ? s.beta[col0] : 0.0f;
  const float gu1 = (col1 < valid) ? s.beta[col1] : 0.0f;
#pragma unroll
  for (int r = 0; r < 8; ++r) {
    const int row = warp + r * WARPS;
    s.mat.m_hilo.store(row, col0, (row < valid && col0 <= row) ? (m0[r] * gu0) : 0.0f);
    s.mat.m_hilo.store(row, col1, (row < valid && col1 <= row) ? (m1[r] * gu1) : 0.0f);
  }
  ptx_cp_wait<0>();
  __syncthreads();

  // 1I. U = M^U @ V (64x64 @ 64x128) -> stage all 4 v-tiles in dead s.buf.u_tiles,
  //     flush coalesced uint4 to v-tile-major u_chunk.
  const int ac0 = acc_col(0);
  const __half2 zero2 = __float2half2_rn(0.0f);
  __half2 u_lo_q[2][4];
  __half2 u_hi_q[2][4];
#pragma unroll
  for (int vt_loc = 0; vt_loc < 2; ++vt_loc) {
    const int v_tile = ch * 2 + vt_loc;
    const int vc0 = c0_128 + vt_loc * V;
    Acc u_acc[4];
    float um0 = 0.0f;
    float um1 = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u_acc[j] = {};
      product_hilo_bf16<BT, false, true>(
          u_acc[j], s.mat.m_hilo, s.buf.kv, r0, vc0 + j * 8);
      um0 = fmaxf(um0, fmaxf(fabsf(u_acc[j].x[0]), fabsf(u_acc[j].x[1])));
      um1 = fmaxf(um1, fmaxf(fabsf(u_acc[j].x[2]), fabsf(u_acc[j].x[3])));
    }
    um0 = fmaxf(um0, __shfl_xor_sync(0xffffffffu, um0, 1));
    um0 = fmaxf(um0, __shfl_xor_sync(0xffffffffu, um0, 2));
    um1 = fmaxf(um1, __shfl_xor_sync(0xffffffffu, um1, 1));
    um1 = fmaxf(um1, __shfl_xor_sync(0xffffffffu, um1, 2));
    float sc0, inv0, sc1, inv1;
    make_f16_scale(um0, sc0, inv0);
    make_f16_scale(um1, sc1, inv1);
    if ((lane & 3) == 0) {
      if (row_lo < valid) usc_head[static_cast<size_t>(v_tile) * W + t0 + row_lo] = sc0;
      if (row_hi < valid) usc_head[static_cast<size_t>(v_tile) * W + t0 + row_hi] = sc1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      u_lo_q[vt_loc][j] = (row_lo < valid)
          ? __float22half2_rn(make_float2(
                clamp_f16_range(u_acc[j].x[0] * inv0),
                clamp_f16_range(u_acc[j].x[1] * inv0)))
          : zero2;
      u_hi_q[vt_loc][j] = (row_hi < valid)
          ? __float22half2_rn(make_float2(
                clamp_f16_range(u_acc[j].x[2] * inv1),
                clamp_f16_range(u_acc[j].x[3] * inv1)))
          : zero2;
    }
  }
  __syncthreads();

#pragma unroll
  for (int vt_loc = 0; vt_loc < 2; ++vt_loc) {
    const int v_tile = ch * 2 + vt_loc;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int vc = j * 8 + ac0;
      s.buf.u_tiles[v_tile].store2_h2(row_lo, vc, u_lo_q[vt_loc][j]);
      s.buf.u_tiles[v_tile].store2_h2(row_hi, vc, u_hi_q[vt_loc][j]);
    }
  }
  __syncthreads();

  {
    const int r = tid >> 2;
    const int c8_u = tid & 3;
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
      reinterpret_cast<uint4*>(
          u_chunk + static_cast<size_t>(vt) * (BT * V))[tid] =
          s.buf.u_tiles[vt].load8(r, 8 * c8_u);
    }
  }
}
)cuda"
R"cuda(
// Stage 2: BT=64 state recurrence scan across ceil(W/64) sequential chunks.
// Keeps H = S^T [128, 32] in FP32 registers (16 floats/thread) across all chunks;
// SMEM = 30.4 KB -> 3 CTAs/SM (128 CTAs fit in 1 wave on 48 SMs!).
// Grid: dim3(4, hv, B), Block: dim3(32, 8, 1).
template <bool HAS_CAPTURE>
__global__ __launch_bounds__(256, 3) void mlx_gdn_fla_state_scan_cuda_kernel(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const float* state_in,
    const __half* __restrict__ w_buf,
    const float* __restrict__ w_scale,
    __half* __restrict__ u_buf,
    const float* __restrict__ u_scale,
    float* __restrict__ u_col_scale,
    __half* __restrict__ o_inter_buf,
    float* __restrict__ o_inter_scale,
    const float* __restrict__ g_cum,
    const float* __restrict__ log_g,
    const unsigned long long* __restrict__ chunk_zmask,
    const unsigned char* __restrict__ chunk_flags,
    const float* __restrict__ chunk_k_scale,
    float* state_out,
    int W, int hk, int hv, int tiled_heads, int num_chunks,
    int capture_step, float* state_cap_out) {
  using namespace gdn_fla;
  __shared__ SharedStage2 s;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int half_w = lane >> 4;
  const int c8 = lane & 15;
  const int v_tile = static_cast<int>(blockIdx.x);
  const int v0 = v_tile * V;
  const int head = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int key_head = tiled_heads ? (head % hk) : (head / (hv / hk));

  const size_t bh = static_cast<size_t>(b) * hv + head;
  const nv_bfloat16* q_b = q + static_cast<size_t>(b) * W * hk * D;
  const nv_bfloat16* k_b = k + static_cast<size_t>(b) * W * hk * D;
  const size_t soff = bh * D * D;
  const float* wsc_head = w_scale + bh * W;
  const float* usc_vt = u_scale + (bh * 4 + v_tile) * W;
  float* oisc_vt = o_inter_scale + (bh * 4 + v_tile) * W;
  const float* gcum_head = g_cum + bh * W;
  const float* lgg_head = log_g + bh * W;
  const size_t meta_base = bh * num_chunks;

  // Warp w owns dk in [16*w, 16*w+15] and all dv in [0, 31] (4 tiles of 16x8).
  Acc s_reg[4];
  const float* s_in_head = state_in + soff;
  const int dk_r0 = warp * 16;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = j * 8;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      s_reg[j].x[i] =
          s_in_head[(v0 + c + acc_col(i)) * D + dk_r0 + acc_row(i)];
    }
  }

  auto store_state = [&](float* dst) {
    float* dst_head = dst + soff;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int c = j * 8;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        dst_head[(v0 + c + acc_col(i)) * D + dk_r0 + acc_row(i)] =
            s_reg[j].x[i];
      }
    }
  };

  auto write_s_max = [&]() {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      float m0 = fmaxf(fabsf(s_reg[j].x[0]), fabsf(s_reg[j].x[2]));
      float m1 = fmaxf(fabsf(s_reg[j].x[1]), fabsf(s_reg[j].x[3]));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 4));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 8));
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 16));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 4));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 8));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 16));
      if (lane < 4) {
        s.s_max[warp][8 * j + 2 * lane + 0] = m0;
        s.s_max[warp][8 * j + 2 * lane + 1] = m1;
      }
    }
  };

  write_s_max();
  __syncthreads();

  const int rb = warp >> 1;
  const int ch = warp & 1;
  const int r0 = rb * 16;
  const int c0 = ch * 16;
  const int row_lo = r0 + acc_row(0);
  const int row_hi = r0 + acc_row(2);
  const int ac0 = acc_col(0);

  for (int cidx = 0; cidx < num_chunks; ++cidx) {
    const int t0 = cidx * BT;
    const int valid = min(BT, W - t0);
    const size_t meta_idx = meta_base + cidx;
    const __half* w_chunk = w_buf + meta_idx * (BT * D);
    __half* u_vt = u_buf + meta_idx * (BT * D) + static_cast<size_t>(v_tile) * (BT * V);
    __half* oi_vt = o_inter_buf + meta_idx * (BT * D) + static_cast<size_t>(v_tile) * (BT * V);
    float* ucs_vt = u_col_scale + meta_idx * D + v_tile * V;

    // Phase 1 Prep: issue 16B cp.async for W (16 KiB -> x_tile) and v-tile U (4 KiB -> s_u_corr)
    // overlapped with warp-0 scale compute, S_reg -> s_S quantization, and metadata loads.
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = tid + it * 256;
      const int r = idx >> 4;
      const int c8_w = idx & 15;
      ptx_cp_async16_cg(
          &s.x_tile.data[Tile16<__half, BT, D>::index(r, 8 * c8_w)],
          reinterpret_cast<const uint4*>(w_chunk) + idx);
    }
    {
      const int r = tid >> 2;
      const int c8_u = tid & 3;
      ptx_cp_async16_cg(
          &s.s_u_corr.data[Tile16<__half, BT, V>::index(r, 8 * c8_u)],
          reinterpret_cast<const uint4*>(u_vt) + tid);
    }
    ptx_cp_commit();

    if (warp == 0) {
      float cm = 0.0f;
#pragma unroll
      for (int k_w = 0; k_w < 8; ++k_w) {
        cm = fmaxf(cm, s.s_max[k_w][lane]);
      }
      float sc, inv;
      make_f16_scale(cm, sc, inv);
      s.s_col_scale[lane] = sc;
      s.s_col_inv_scale[lane] = inv;
    }
    __syncthreads();

    {
      const int dk_lo = dk_r0 + acc_row(0);
      const int dk_hi = dk_r0 + acc_row(2);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int col = j * 8 + ac0;
        const float inv0 = s.s_col_inv_scale[col];
        const float inv1 = s.s_col_inv_scale[col + 1];
        s.sv.s_S.store2_f2(dk_lo, col, make_float2(
            clamp_f16_range(s_reg[j].x[0] * inv0),
            clamp_f16_range(s_reg[j].x[1] * inv1)));
        s.sv.s_S.store2_f2(dk_hi, col, make_float2(
            clamp_f16_range(s_reg[j].x[2] * inv0),
            clamp_f16_range(s_reg[j].x[3] * inv1)));
      }
    }
    if (tid < BT) {
      s.pref[tid] = (tid < valid) ? gcum_head[t0 + tid] : 0.0f;
      s.log_g[tid] = (tid < valid) ? lgg_head[t0 + tid] : 0.0f;
      s.w_scale[tid] = (tid < valid) ? wsc_head[t0 + tid] : 0.0f;
      s.u_scale[tid] = (tid < valid) ? usc_vt[t0 + tid] : 0.0f;
    }
    if (tid == 0) {
      s.zmask = chunk_zmask[meta_idx];
      s.extreme = static_cast<int>(chunk_flags[meta_idx]);
      s.k_suf_scale = chunk_k_scale[meta_idx];
    }
    ptx_cp_wait<0>();
    __syncthreads();

    // Phase 1 Compute: u_corr = U (from SMEM s_u_corr) - W @ S; column-max only.
    Acc uc[2];
    const float wsc_lo = s.w_scale[row_lo];
    const float wsc_hi = s.w_scale[row_hi];
    const float usc_lo = s.u_scale[row_lo];
    const float usc_hi = s.u_scale[row_hi];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = c0 + j * 8;
      const int col = c + ac0;
      Acc ws = {};
      product_f16<D, false, true>(ws, s.x_tile, s.sv.s_S, r0, c);
      const float sc0 = s.s_col_scale[col];
      const float sc1 = s.s_col_scale[col + 1];
      if (row_lo < valid) {
        const float2 uf = __half22float2(s.s_u_corr.load2_h2(row_lo, col));
        uc[j].x[0] = uf.x * usc_lo - ws.x[0] * wsc_lo * sc0;
        uc[j].x[1] = uf.y * usc_lo - ws.x[1] * wsc_lo * sc1;
      } else {
        uc[j].x[0] = 0.0f;
        uc[j].x[1] = 0.0f;
      }
      if (row_hi < valid) {
        const float2 uf = __half22float2(s.s_u_corr.load2_h2(row_hi, col));
        uc[j].x[2] = uf.x * usc_hi - ws.x[2] * wsc_hi * sc0;
        uc[j].x[3] = uf.y * usc_hi - ws.x[3] * wsc_hi * sc1;
      } else {
        uc[j].x[2] = 0.0f;
        uc[j].x[3] = 0.0f;
      }
      float cm0 = fmaxf(fabsf(uc[j].x[0]), fabsf(uc[j].x[2]));
      float cm1 = fmaxf(fabsf(uc[j].x[1]), fabsf(uc[j].x[3]));
      cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 4));
      cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 8));
      cm0 = fmaxf(cm0, __shfl_xor_sync(0xffffffffu, cm0, 16));
      cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 4));
      cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 8));
      cm1 = fmaxf(cm1, __shfl_xor_sync(0xffffffffu, cm1, 16));
      if (lane < 4) {
        s.s_max[rb][col] = cm0;
        s.s_max[rb][col + 1] = cm1;
      }
    }
    __syncthreads();
)cuda"
R"cuda(
    // Phase 2 Prep: write col-scaled u_corr into s_u_corr, and load Q via 16B uint4 -> x_tile.
    {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = c0 + j * 8 + ac0;
        const float cm0 = fmaxf(fmaxf(s.s_max[0][col], s.s_max[1][col]),
                                fmaxf(s.s_max[2][col], s.s_max[3][col]));
        const float cm1 = fmaxf(fmaxf(s.s_max[0][col + 1], s.s_max[1][col + 1]),
                                fmaxf(s.s_max[2][col + 1], s.s_max[3][col + 1]));
        float csc0, cinv0, csc1, cinv1;
        make_f16_scale(cm0, csc0, cinv0);
        make_f16_scale(cm1, csc1, cinv1);
        if (rb == 0 && lane < 4) {
          s.uc_col_scale[col] = csc0;
          s.uc_col_scale[col + 1] = csc1;
        }
        s.s_u_corr.store2_f2(row_lo, col, (row_lo < valid) ? make_float2(
            clamp_f16_range(uc[j].x[0] * cinv0),
            clamp_f16_range(uc[j].x[1] * cinv1)) : make_float2(0.0f, 0.0f));
        s.s_u_corr.store2_f2(row_hi, col, (row_hi < valid) ? make_float2(
            clamp_f16_range(uc[j].x[2] * cinv0),
            clamp_f16_range(uc[j].x[3] * cinv1)) : make_float2(0.0f, 0.0f));
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = (warp * 2 + half_w) + j * 16;
      float4 qf0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float4 qf1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float rm = 0.0f;
      if (r < valid) {
        const size_t off =
            (static_cast<size_t>(t0 + r) * hk + key_head) * D + 8 * c8;
        const uint4 q8 = *reinterpret_cast<const uint4*>(q_b + off);
        qf0 = gdn_pf::widen_bf16x4(make_uint2(q8.x, q8.y));
        qf1 = gdn_pf::widen_bf16x4(make_uint2(q8.z, q8.w));
        const float rm0 = fmaxf(fmaxf(fabsf(qf0.x), fabsf(qf0.y)),
                                fmaxf(fabsf(qf0.z), fabsf(qf0.w)));
        const float rm1 = fmaxf(fmaxf(fabsf(qf1.x), fabsf(qf1.y)),
                                fmaxf(fabsf(qf1.z), fabsf(qf1.w)));
        rm = fmaxf(rm0, rm1);
      }
#pragma unroll
      for (int off = 8; off > 0; off >>= 1) {
        rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, off));
      }
      float qsc, qinv;
      make_f16_scale(rm, qsc, qinv);
      if (c8 == 0) {
        s.w_scale[r] = qsc;
      }
      __half2 h0 = __float22half2_rn(make_float2(
          clamp_f16_range(qf0.x * qinv), clamp_f16_range(qf0.y * qinv)));
      __half2 h1 = __float22half2_rn(make_float2(
          clamp_f16_range(qf0.z * qinv), clamp_f16_range(qf0.w * qinv)));
      __half2 h2 = __float22half2_rn(make_float2(
          clamp_f16_range(qf1.x * qinv), clamp_f16_range(qf1.y * qinv)));
      __half2 h3 = __float22half2_rn(make_float2(
          clamp_f16_range(qf1.z * qinv), clamp_f16_range(qf1.w * qinv)));
      uint4 packed;
      packed.x = *reinterpret_cast<unsigned int*>(&h0);
      packed.y = *reinterpret_cast<unsigned int*>(&h1);
      packed.z = *reinterpret_cast<unsigned int*>(&h2);
      packed.w = *reinterpret_cast<unsigned int*>(&h3);
      s.x_tile.store8(r, 8 * c8, packed);
    }
    __syncthreads();

    // Flush col-scaled u_corr (4 KiB) to v-tile-major u_buf (1 uint4/thr) + u_col_scale (0 extra barriers).
    {
      const int r = tid >> 2;
      const int c8_u = tid & 3;
      reinterpret_cast<uint4*>(u_vt)[tid] = s.s_u_corr.load8(r, 8 * c8_u);
    }
    if (warp == 0) {
      ucs_vt[lane] = s.uc_col_scale[lane];
    }

    // Phase 2 Compute: o_inter = diag(gamma_pref) * (Q @ S).
    Acc oi[2];
    float om0 = 0.0f, om1 = 0.0f;
    const float qg_lo = (row_lo < valid)
        ? (s.w_scale[row_lo] * decay_prod(s, 0, row_lo)) : 0.0f;
    const float qg_hi = (row_hi < valid)
        ? (s.w_scale[row_hi] * decay_prod(s, 0, row_hi)) : 0.0f;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int c = c0 + j * 8;
      const int col = c + ac0;
      Acc qs = {};
      product_f16<D, false, true>(qs, s.x_tile, s.sv.s_S, r0, c);
      const float sc0 = s.s_col_scale[col];
      const float sc1 = s.s_col_scale[col + 1];
      oi[j].x[0] = qs.x[0] * qg_lo * sc0;
      oi[j].x[1] = qs.x[1] * qg_lo * sc1;
      oi[j].x[2] = qs.x[2] * qg_hi * sc0;
      oi[j].x[3] = qs.x[3] * qg_hi * sc1;
      om0 = fmaxf(om0, fmaxf(fabsf(oi[j].x[0]), fabsf(oi[j].x[1])));
      om1 = fmaxf(om1, fmaxf(fabsf(oi[j].x[2]), fabsf(oi[j].x[3])));
    }
    om0 = fmaxf(om0, __shfl_xor_sync(0xffffffffu, om0, 1));
    om0 = fmaxf(om0, __shfl_xor_sync(0xffffffffu, om0, 2));
    om1 = fmaxf(om1, __shfl_xor_sync(0xffffffffu, om1, 1));
    om1 = fmaxf(om1, __shfl_xor_sync(0xffffffffu, om1, 2));
    if ((lane & 3) == 0) {
      s.s_max[ch * 2 + (row_lo >> 5)][row_lo & 31] = om0;
      s.s_max[ch * 2 + (row_hi >> 5)][row_hi & 31] = om1;
    }
    __syncthreads();

    // Phase 3 Prep: stage o_inter (4 KiB) into dead s.sv.o_stage and load K_suf via 16B uint4 -> x_tile.
    {
      float osc0, oinv0, osc1, oinv1;
      make_f16_scale(fmaxf(s.s_max[row_lo >> 5][row_lo & 31],
                           s.s_max[2 + (row_lo >> 5)][row_lo & 31]),
                     osc0, oinv0);
      make_f16_scale(fmaxf(s.s_max[row_hi >> 5][row_hi & 31],
                           s.s_max[2 + (row_hi >> 5)][row_hi & 31]),
                     osc1, oinv1);
      if (ch == 0 && (lane & 3) == 0) {
        if (row_lo < valid) oisc_vt[t0 + row_lo] = osc0;
        if (row_hi < valid) oisc_vt[t0 + row_hi] = osc1;
      }
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const int col = c0 + j * 8 + ac0;
        s.sv.o_stage.store2_f2(row_lo, col, (row_lo < valid) ? make_float2(
            clamp_f16_range(oi[j].x[0] * oinv0),
            clamp_f16_range(oi[j].x[1] * oinv0)) : make_float2(0.0f, 0.0f));
        s.sv.o_stage.store2_f2(row_hi, col, (row_hi < valid) ? make_float2(
            clamp_f16_range(oi[j].x[2] * oinv1),
            clamp_f16_range(oi[j].x[3] * oinv1)) : make_float2(0.0f, 0.0f));
      }
    }
    const float k_sc = s.k_suf_scale;
    const float inv_k_sc = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int r = (warp * 2 + half_w) + j * 16;
      uint4 packed = make_uint4(0u, 0u, 0u, 0u);
      if (r < valid && inv_k_sc > 0.0f) {
        const size_t off =
            (static_cast<size_t>(t0 + r) * hk + key_head) * D + 8 * c8;
        const uint4 k8 = *reinterpret_cast<const uint4*>(k_b + off);
        const float4 kf0 = gdn_pf::widen_bf16x4(make_uint2(k8.x, k8.y));
        const float4 kf1 = gdn_pf::widen_bf16x4(make_uint2(k8.z, k8.w));
        const float mul = decay_prod(s, r + 1, valid - 1) * inv_k_sc;
        __half2 h0 = __float22half2_rn(make_float2(
            clamp_f16_range(kf0.x * mul), clamp_f16_range(kf0.y * mul)));
        __half2 h1 = __float22half2_rn(make_float2(
            clamp_f16_range(kf0.z * mul), clamp_f16_range(kf0.w * mul)));
        __half2 h2 = __float22half2_rn(make_float2(
            clamp_f16_range(kf1.x * mul), clamp_f16_range(kf1.y * mul)));
        __half2 h3 = __float22half2_rn(make_float2(
            clamp_f16_range(kf1.z * mul), clamp_f16_range(kf1.w * mul)));
        packed.x = *reinterpret_cast<unsigned int*>(&h0);
        packed.y = *reinterpret_cast<unsigned int*>(&h1);
        packed.z = *reinterpret_cast<unsigned int*>(&h2);
        packed.w = *reinterpret_cast<unsigned int*>(&h3);
      }
      s.x_tile.store8(r, 8 * c8, packed);
    }
    __syncthreads();

    // Flush staged o_inter (4 KiB) to v-tile-major o_inter_buf (1 uint4/thr, 0 extra barriers).
    {
      const int r = tid >> 2;
      const int c8_o = tid & 3;
      reinterpret_cast<uint4*>(oi_vt)[tid] = s.sv.o_stage.load8(r, 8 * c8_o);
    }

    // Phase 3 Compute: S_reg = chunk_decay * S_reg + K_suf^T @ u_corr.
    const float chunk_decay = decay_prod(s, 0, valid - 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      Acc upd = {};
      product_f16<BT, true, true>(upd, s.x_tile, s.s_u_corr, dk_r0, j * 8);
      const int col = j * 8 + ac0;
      const float m0 = k_sc * s.uc_col_scale[col];
      const float m1 = k_sc * s.uc_col_scale[col + 1];
      s_reg[j].x[0] = __fmaf_rn(upd.x[0], m0, s_reg[j].x[0] * chunk_decay);
      s_reg[j].x[1] = __fmaf_rn(upd.x[1], m1, s_reg[j].x[1] * chunk_decay);
      s_reg[j].x[2] = __fmaf_rn(upd.x[2], m0, s_reg[j].x[2] * chunk_decay);
      s_reg[j].x[3] = __fmaf_rn(upd.x[3], m1, s_reg[j].x[3] * chunk_decay);
    }

    if constexpr (HAS_CAPTURE) {
      if (t0 + valid == capture_step) {
        store_state(state_cap_out);
      }
    }

    if (cidx + 1 < num_chunks) {
      write_s_max();
      __syncthreads();
    }
  }

  store_state(state_out);
}
)cuda"
R"cuda(
// Stage 3: Parallel BT=64 intra-chunk output + optional fused RMSNormGated epilogue.
// Grid: dim3(num_chunks, hv, B), Block: dim3(32, 8, 1).
template <bool FUSE_GATED_NORM, bool SIGMOID_GATE>
__global__ __launch_bounds__(256, 2) void mlx_gdn_fla_intra_out_cuda_kernel(
    const nv_bfloat16* __restrict__ q,
    const nv_bfloat16* __restrict__ k,
    const __half* __restrict__ u_buf,
    const float* __restrict__ u_col_scale,
    const __half* __restrict__ o_inter_buf,
    const float* __restrict__ o_inter_scale,
    const float* __restrict__ g_cum,
    const float* __restrict__ log_g,
    const unsigned long long* __restrict__ chunk_zmask,
    const unsigned char* __restrict__ chunk_flags,
    const nv_bfloat16* __restrict__ z,
    const void* __restrict__ norm_weight,
    nv_bfloat16* __restrict__ y_out,
    int W, int hk, int hv, int tiled_heads, int num_chunks,
    long long z_stride_b, long long z_stride_t, float eps, int w_is_f32) {
  using namespace gdn_fla;
  __shared__ SharedStage3 s;

  const int lane = threadIdx.x;
  const int warp = threadIdx.y;
  const int tid = warp * 32 + lane;
  const int cidx = static_cast<int>(blockIdx.x);
  const int head = static_cast<int>(blockIdx.y);
  const int b = static_cast<int>(blockIdx.z);
  const int t0 = cidx * BT;
  const int valid = min(BT, W - t0);
  const int key_head = tiled_heads ? (head % hk) : (head / (hv / hk));

  const size_t bh = static_cast<size_t>(b) * hv + head;
  const nv_bfloat16* q_b = q + static_cast<size_t>(b) * W * hk * D;
  const nv_bfloat16* k_b = k + static_cast<size_t>(b) * W * hk * D;
  const size_t meta_idx = bh * num_chunks + cidx;
  const __half* u_chunk = u_buf + meta_idx * (BT * D);
  const float* ucs_chunk = u_col_scale + meta_idx * D;
  const __half* oi_chunk = o_inter_buf + meta_idx * (BT * D);
  const float* oisc_head = o_inter_scale + bh * 4 * W;
  const float* gcum_head = g_cum + bh * W;
  const float* lgg_head = log_g + bh * W;
  nv_bfloat16* y_b = y_out + static_cast<size_t>(b) * W * hv * D;

  // 3A. cp.async Q and K (16B) into swizzled s.buf.qk overlapped with metadata loads.
#pragma unroll
  for (int it = 0; it < 4; ++it) {
    const int idx = tid + it * 256;
    const int r = idx >> 4;
    const int c8 = idx & 15;
    const bool in_bounds = (r < valid);
    const size_t off =
        (static_cast<size_t>(t0 + (in_bounds ? r : 0)) * hk + key_head) * D + 8 * c8;
    const int smem_idx = Tile16<nv_bfloat16, BT, D>::index(r, 8 * c8);
    ptx_cp_async16_cg_zfill(&s.buf.qk.q.data[smem_idx], q_b + off, in_bounds);
    ptx_cp_async16_cg_zfill(&s.buf.qk.k.data[smem_idx], k_b + off, in_bounds);
  }
  ptx_cp_commit();
  {
    const int vt = tid >> 6;
    const int r = tid & 63;
    s.o_row_scale[vt][r] = (r < valid)
        ? oisc_head[static_cast<size_t>(vt) * W + t0 + r] : 0.0f;
  }
  if (tid < D) {
    s.u_col_scale[tid] = ucs_chunk[tid];
  }
  if (tid < BT) {
    s.pref[tid] = (tid < valid) ? gcum_head[t0 + tid] : 0.0f;
    s.log_g[tid] = (tid < valid) ? lgg_head[t0 + tid] : 0.0f;
  }
  if (tid == 0) {
    s.zmask = chunk_zmask[meta_idx];
    s.extreme = static_cast<int>(chunk_flags[meta_idx]);
  }
  if constexpr (FUSE_GATED_NORM) {
    if (tid < D) {
      s.ws[tid] = w_is_f32
          ? reinterpret_cast<const float*>(norm_weight)[tid]
          : __bfloat162float(
                reinterpret_cast<const nv_bfloat16*>(norm_weight)[tid]);
    }
  }
  ptx_cp_wait<0>();
  __syncthreads();

  // 3B. Compute P = causal(Q @ K^T) * decay (exact BF16 inputs -> 1 MMA/k).
  const int rb = warp >> 1;
  const int ch = warp & 1;
  const int r0 = rb * 16;
  const int c0_64 = ch * 32;
  const int row_lo = r0 + acc_row(0);
  const int row_hi = r0 + acc_row(2);
  const int ac0 = acc_col(0);

  Acc p_acc[4];
  float pm0 = 0.0f, pm1 = 0.0f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int c = c0_64 + j * 8;
    p_acc[j] = {};
    product_bf16<D, false, false>(p_acc[j], s.buf.qk.q, s.buf.qk.k, r0, c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rr = r0 + acc_row(i);
      const int cc = c + acc_col(i);
      p_acc[j].x[i] = (rr < valid && cc <= rr)
          ? (p_acc[j].x[i] * decay_prod(s, cc + 1, rr))
          : 0.0f;
    }
    pm0 = fmaxf(pm0, fmaxf(fabsf(p_acc[j].x[0]), fabsf(p_acc[j].x[1])));
    pm1 = fmaxf(pm1, fmaxf(fabsf(p_acc[j].x[2]), fabsf(p_acc[j].x[3])));
  }
  pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 1));
  pm0 = fmaxf(pm0, __shfl_xor_sync(0xffffffffu, pm0, 2));
  pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 1));
  pm1 = fmaxf(pm1, __shfl_xor_sync(0xffffffffu, pm1, 2));
  if ((lane & 3) == 0) {
    s.p_half_max[ch][row_lo] = pm0;
    s.p_half_max[ch][row_hi] = pm1;
  }
  __syncthreads();

  // 3C. cp.async pre-col-scaled u_corr (16 KiB) from v-tile-major u_chunk into swizzled
  //     s.buf.pu.u overlapped with P quantization into s.buf.pu.p.
  {
    const int r = tid >> 2;
    const int c8_u = tid & 3;
#pragma unroll
    for (int vt = 0; vt < 4; ++vt) {
      ptx_cp_async16_cg(
          &s.buf.pu.u.data[Tile16<__half, BT, D>::index(r, vt * V + 8 * c8_u)],
          reinterpret_cast<const uint4*>(
              u_chunk + static_cast<size_t>(vt) * (BT * V)) + tid);
    }
    ptx_cp_commit();
  }
  {
    float psc0, pinv0, psc1, pinv1;
    make_f16_scale(fmaxf(s.p_half_max[0][row_lo], s.p_half_max[1][row_lo]),
                   psc0, pinv0);
    make_f16_scale(fmaxf(s.p_half_max[0][row_hi], s.p_half_max[1][row_hi]),
                   psc1, pinv1);
    if (ch == 0 && (lane & 3) == 0) {
      s.p_scale[row_lo] = psc0;
      s.p_scale[row_hi] = psc1;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int col = c0_64 + j * 8 + ac0;
      s.buf.pu.p.store2_f2(row_lo, col, make_float2(
          clamp_f16_range(p_acc[j].x[0] * pinv0),
          clamp_f16_range(p_acc[j].x[1] * pinv0)));
      s.buf.pu.p.store2_f2(row_hi, col, make_float2(
          clamp_f16_range(p_acc[j].x[2] * pinv1),
          clamp_f16_range(p_acc[j].x[3] * pinv1)));
    }
  }
  ptx_cp_wait<0>();
  __syncthreads();

  // 3D. Compute O_intra = P @ u_corr, add o_inter (v-tile-major), and emit output (or stage for norm).
  const int c0_128 = ch * 64;
  const float psc_lo = s.p_scale[row_lo];
  const float psc_hi = s.p_scale[row_hi];

  if constexpr (!FUSE_GATED_NORM) {
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = c0_128 + j * 8;
      const int col = c + ac0;
      const int vt = col >> 5;
      const int vc = col & 31;
      const __half* oi_vt = oi_chunk + static_cast<size_t>(vt) * (BT * V);
      Acc o_acc = {};
      product_f16<BT, false, true>(o_acc, s.buf.pu.p, s.buf.pu.u, r0, c);
      const float uc0 = s.u_col_scale[col];
      const float uc1 = s.u_col_scale[col + 1];
      if (row_lo < valid) {
        const float2 oif = __half22float2(*reinterpret_cast<const __half2*>(
            oi_vt + row_lo * V + vc));
        const float osc = s.o_row_scale[vt][row_lo];
        *reinterpret_cast<nv_bfloat162*>(
            y_b + (static_cast<size_t>(t0 + row_lo) * hv + head) * D + col) =
            __float22bfloat162_rn(make_float2(
                oif.x * osc + o_acc.x[0] * psc_lo * uc0,
                oif.y * osc + o_acc.x[1] * psc_lo * uc1));
      }
      if (row_hi < valid) {
        const float2 oif = __half22float2(*reinterpret_cast<const __half2*>(
            oi_vt + row_hi * V + vc));
        const float osc = s.o_row_scale[vt][row_hi];
        *reinterpret_cast<nv_bfloat162*>(
            y_b + (static_cast<size_t>(t0 + row_hi) * hv + head) * D + col) =
            __float22bfloat162_rn(make_float2(
                oif.x * osc + o_acc.x[2] * psc_hi * uc0,
                oif.y * osc + o_acc.x[3] * psc_hi * uc1));
      }
    }
    return;
  } else {
    nv_bfloat162 y_lo[8], y_hi[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int c = c0_128 + j * 8;
      const int col = c + ac0;
      const int vt = col >> 5;
      const int vc = col & 31;
      const __half* oi_vt = oi_chunk + static_cast<size_t>(vt) * (BT * V);
      Acc o_acc = {};
      product_f16<BT, false, true>(o_acc, s.buf.pu.p, s.buf.pu.u, r0, c);
      const float uc0 = s.u_col_scale[col];
      const float uc1 = s.u_col_scale[col + 1];
      if (row_lo < valid) {
        const float2 oif = __half22float2(*reinterpret_cast<const __half2*>(
            oi_vt + row_lo * V + vc));
        const float osc = s.o_row_scale[vt][row_lo];
        y_lo[j] = __float22bfloat162_rn(make_float2(
            oif.x * osc + o_acc.x[0] * psc_lo * uc0,
            oif.y * osc + o_acc.x[1] * psc_lo * uc1));
      }
      if (row_hi < valid) {
        const float2 oif = __half22float2(*reinterpret_cast<const __half2*>(
            oi_vt + row_hi * V + vc));
        const float osc = s.o_row_scale[vt][row_hi];
        y_hi[j] = __float22bfloat162_rn(make_float2(
            oif.x * osc + o_acc.x[2] * psc_hi * uc0,
            oif.y * osc + o_acc.x[3] * psc_hi * uc1));
      }
    }
    __syncthreads();

#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = c0_128 + j * 8 + ac0;
      if (row_lo < valid) {
        *reinterpret_cast<nv_bfloat162*>(&s.buf.y_stage[row_lo][col]) = y_lo[j];
      }
      if (row_hi < valid) {
        *reinterpret_cast<nv_bfloat162*>(&s.buf.y_stage[row_hi][col]) = y_hi[j];
      }
    }
    __syncthreads();

    // 3E. Fused strided-z RMSNormGated epilogue (8 tokens/warp, bit-exact).
    const nv_bfloat16* const z_b = z + static_cast<long long>(b) * z_stride_b;
    const bool z_vec4 =
        (((reinterpret_cast<unsigned long long>(z_b) |
           static_cast<unsigned long long>(z_stride_t * 2)) & 7ull) == 0);
    const float4 wf = reinterpret_cast<const float4*>(s.ws)[lane];
#pragma unroll
    for (int m = 0; m < BT / WARPS; ++m) {
      const int tt = warp + m * WARPS;
      if (tt < valid) {
        const long long z_row =
            static_cast<long long>(t0 + tt) * z_stride_t +
            static_cast<long long>(head) * D;
        uint2 zv;
        if (z_vec4) {
          zv = reinterpret_cast<const uint2*>(z_b + z_row)[lane];
        } else {
          nv_bfloat16 tmp[4];
#pragma unroll
          for (int qk = 0; qk < 4; ++qk) {
            tmp[qk] = z_b[z_row + 4 * lane + qk];
          }
          zv = *reinterpret_cast<const uint2*>(tmp);
        }
        const float4 yf = gdn_pf::widen_bf16x4(
            reinterpret_cast<const uint2*>(s.buf.y_stage[tt])[lane]);
        float sq = (yf.x * yf.x + yf.y * yf.y) + (yf.z * yf.z + yf.w * yf.w);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        const float rms_factor = SIGMOID_GATE
            ? sqrtf(sq * (1.0f / 128.0f) + eps)
            : rsqrtf(sq * (1.0f / 128.0f) + eps);
        const float4 zf = gdn_pf::widen_bf16x4(zv);
        nv_bfloat16 out4[4];
        out4[0] = gdn_pf::gate_norm_elem<SIGMOID_GATE>(yf.x, wf.x, zf.x, rms_factor);
        out4[1] = gdn_pf::gate_norm_elem<SIGMOID_GATE>(yf.y, wf.y, zf.y, rms_factor);
        out4[2] = gdn_pf::gate_norm_elem<SIGMOID_GATE>(yf.z, wf.z, zf.z, rms_factor);
        out4[3] = gdn_pf::gate_norm_elem<SIGMOID_GATE>(yf.w, wf.w, zf.w, rms_factor);
        const size_t y_row = (static_cast<size_t>(t0 + tt) * hv + head) * D;
        reinterpret_cast<uint2*>(y_b + y_row)[lane] =
            *reinterpret_cast<const uint2*>(out4);
      }
    }
  }
}
)cuda"
