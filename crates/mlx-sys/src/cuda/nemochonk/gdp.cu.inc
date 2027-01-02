R"cuda(
#include <cuda_bf16.h>
#include <cuda_fp16.h>

struct PtrArray8 {
  unsigned long long p[8];
};

struct U32Array8 {
  unsigned int v[8];
};

namespace nc_gdp {

constexpr unsigned int kDk = 128u;
constexpr unsigned int kDv = 64u;
constexpr unsigned int kMaxNH = 8u;
constexpr float kInvSqrtDk = 0.08838834764831845f;  // 1 / sqrt(128)
constexpr unsigned int kPrefillTileT = 32u;

__device__ __forceinline__ float sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + expf(fabsf(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

__device__ __forceinline__ float silu_f32(float x) {
  return x * sigmoid_f32(x);
}

__device__ __forceinline__ float softplus_f32(float u) {
  if (u > 20.0f) return u;
  return logf(1.0f + expf(u));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, off);
  }
  return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
  }
  return v;
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ float ld_cg_f32(const float* ptr) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(ptr) : "memory");
  return v;
}

__device__ __forceinline__ float read_scalar(
    const unsigned char* ptr, size_t idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const float*>(ptr)[idx];
  }
  return __bfloat162float(reinterpret_cast<const nv_bfloat16*>(ptr)[idx]);
}

__device__ __forceinline__ float4 unpack_bf16x4(uint2 w) {
  const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162*>(&w.x);
  const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162*>(&w.y);
  return make_float4(
      __low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
}

__device__ __forceinline__ float2 unpack_bf16x2(unsigned int w) {
  const __nv_bfloat162 p = *reinterpret_cast<const __nv_bfloat162*>(&w);
  return make_float2(__low2float(p), __high2float(p));
}

__device__ __forceinline__ uint2 pack_f16x4(float4 v) {
  const __half2 p0 = __floats2half2_rn(v.x, v.y);
  const __half2 p1 = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&p0);
  out.y = *reinterpret_cast<const unsigned int*>(&p1);
  return out;
}

__device__ __forceinline__ float4 unpack_f16x4(uint2 w) {
  const __half2 p0 = *reinterpret_cast<const __half2*>(&w.x);
  const __half2 p1 = *reinterpret_cast<const __half2*>(&w.y);
  return make_float4(
      __low2float(p0), __high2float(p0), __low2float(p1), __high2float(p1));
}

__device__ __forceinline__ float4 load_conv_w4(
    const unsigned char* conv_w_raw, size_t c, bool is_f32) {
  if (is_f32) {
    return *reinterpret_cast<const float4*>(conv_w_raw + c * 4u * sizeof(float));
  }
  return unpack_bf16x4(
      *reinterpret_cast<const uint2*>(conv_w_raw + c * 4u * sizeof(nv_bfloat16)));
}

__device__ __forceinline__ float4 conv4_silu_bf16x4(
    uint2 x0, uint2 x1, uint2 x2, uint2 x3,
    const unsigned char* conv_w_raw, size_t c0, bool cw_is_f32) {
  const float4 f0 = unpack_bf16x4(x0);
  const float4 f1 = unpack_bf16x4(x1);
  const float4 f2 = unpack_bf16x4(x2);
  const float4 f3 = unpack_bf16x4(x3);
  const float4 w0 = load_conv_w4(conv_w_raw, c0 + 0u, cw_is_f32);
  const float4 w1 = load_conv_w4(conv_w_raw, c0 + 1u, cw_is_f32);
  const float4 w2 = load_conv_w4(conv_w_raw, c0 + 2u, cw_is_f32);
  const float4 w3 = load_conv_w4(conv_w_raw, c0 + 3u, cw_is_f32);
  return make_float4(
      silu_f32(f0.x * w0.x + f1.x * w0.y + f2.x * w0.z + f3.x * w0.w),
      silu_f32(f0.y * w1.x + f1.y * w1.y + f2.y * w1.z + f3.y * w1.w),
      silu_f32(f0.z * w2.x + f1.z * w2.y + f2.z * w2.z + f3.z * w2.w),
      silu_f32(f0.w * w3.x + f1.w * w3.y + f2.w * w3.z + f3.w * w3.w));
}

struct GdpDecodeShared {
  alignas(16) float q[kDk];
  alignas(16) float k[kMaxNH * kDk];
  alignas(16) float v[kMaxNH * kDv];
  alignas(16) float y[kDv];
  float sg_sq[8];
};

struct GdpVsplit4Shared {
  alignas(16) float q[kDk];
  alignas(16) float k[kMaxNH * kDk];
  alignas(16) float v[kMaxNH * 16u];
};

}  // namespace nc_gdp

// ============================================================================
// 1. Decode Fast Path (K == 1, !save_tape, v_splits = 4, fused last-split gate+norm)
//    Grid: (H * 4, B, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_decode_vsplit4(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const unsigned char* __restrict__ o_norm_w_raw,
    const nv_bfloat16* __restrict__ conv_state_in,
    const float* rec_state_in,
    float* __restrict__ o_tmp,
    int* __restrict__ done_cnt,
    nv_bfloat16* __restrict__ out,
    nv_bfloat16* __restrict__ conv_state_out,
    float* rec_state_out,
    unsigned int B,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int ld_qkv,
    unsigned int ld_db,
    float decay_lower_bound,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int v_base = v_split * 16u;
  const unsigned int v_row0 = v_base + warp * 4u;

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t bh = static_cast<size_t>(b) * H + h;
  const size_t state_bh_base = bh * (kDv * kDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t row_off = state_bh_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpVsplit4Shared sh;

  const size_t qkv_b_base = static_cast<size_t>(b) * ld_qkv;
  const size_t db_b_base = static_cast<size_t>(b) * ld_db;
  const size_t cin_b_base = static_cast<size_t>(b) * 3u * C_conv;
  const size_t cout_b_base = static_cast<size_t>(b) * 3u * C_conv;

  auto load_tap4 = [&](int tap, size_t c0) -> uint2 {
    if (tap < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + cin_b_base + static_cast<size_t>(tap + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(qkv_gate + qkv_b_base + c0);
  };

  const unsigned int qk_vecs = 1u + n_H;
  for (unsigned int vec = warp; vec < qk_vecs; vec += 4u) {
    const size_t c0 = (vec == 0u)
        ? (static_cast<size_t>(h) * kDk + lane * 4u)
        : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
    const uint2 x0 = load_tap4(-3, c0);
    const uint2 x1 = load_tap4(-2, c0);
    const uint2 x2 = load_tap4(-1, c0);
    const uint2 x3 = load_tap4(0, c0);
    const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
    if (v_split == 0u) {
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + 2u * static_cast<size_t>(C_conv) + c0) = x3;
    }
    const float sum_sq = warp_sum(dot4(act, act));
    if (vec == 0u) {
      const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
      *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
          make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
    } else {
      const unsigned int m = vec - 1u;
      const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
      *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) =
          make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
    }
  }

  for (unsigned int m = warp; m < n_H; m += 4u) {
    if (lane < 4u) {
      const size_t c0 = static_cast<size_t>(C_q + C_k) +
          static_cast<size_t>(h * n_H + m) * kDv + v_base + lane * 4u;
      const uint2 x0 = load_tap4(-3, c0);
      const uint2 x1 = load_tap4(-2, c0);
      const uint2 x2 = load_tap4(-1, c0);
      const uint2 x3 = load_tap4(0, c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      *reinterpret_cast<float4*>(&sh.v[m * 16u + lane * 4u]) = act;
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + cout_b_base + 2u * static_cast<size_t>(C_conv) + c0) = x3;
    }
  }
  __syncthreads();

  const float a_val = read_scalar(decay_beta_raw, db_b_base + h, db_is_f32);
  const float g = fmaxf(-expf(A_log[h]) * softplus_f32(a_val + dt_bias[h]), decay_lower_bound);
  const float decay = expf(g);
#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    st[r].x *= decay;
    st[r].y *= decay;
    st[r].z *= decay;
    st[r].w *= decay;
  }

  for (unsigned int m = 0u; m < n_H; ++m) {
    const float b_val = read_scalar(decay_beta_raw, db_b_base + H + h * n_H + m, db_is_f32);
    const float beta_m = sigmoid_f32(b_val);
    const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
    const unsigned int v_off = m * 16u + warp * 4u;
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const float kv_mem = warp_sum(dot4(st[r], km));
      const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
      st[r].x += delta * km.x;
      st[r].y += delta * km.y;
      st[r].z += delta * km.z;
      st[r].w += delta * km.w;
    }
  }

  const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
  const size_t o_base = bh * kDv + v_row0;
#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    const float o_val = warp_sum(dot4(st[r], qm));
    if (lane == 0u) {
      o_tmp[o_base + r] = o_val;
    }
    const size_t row_off = state_bh_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(rec_state_out + row_off) = st[r];
  }

  // Fused atomic last-split epilogue: every o_tmp writer fences to L2, then thread 0
  // signals arrival. Only the 4th (last) CTA resets done_cnt[bh] = 0 and runs gate+norm.
  if (lane == 0u) {
    __threadfence();
  }
  __syncthreads();
  __shared__ unsigned int s_is_last;
  if (threadIdx.x == 0u) {
    const int arrived = atomicAdd(done_cnt + bh, 1) + 1;
    if (arrived == 4) {
      done_cnt[bh] = 0;
      s_is_last = 1u;
    } else {
      s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  if (warp == 0u) {
    const size_t o_head_base = bh * kDv;
    const size_t z_base = qkv_b_base + C_conv + static_cast<size_t>(h) * kDv;
    const size_t out_base = bh * kDv;
    const float o0 = ld_cg_f32(o_tmp + o_head_base + lane);
    const float o1 = ld_cg_f32(o_tmp + o_head_base + lane + 32u);
    const float z0 = __bfloat162float(qkv_gate[z_base + lane]);
    const float z1 = __bfloat162float(qkv_gate[z_base + lane + 32u]);
    const float y0 = o0 * silu_f32(z0);
    const float y1 = o1 * silu_f32(z1);

    const float sq0 = warp_sum(y0 * y0);
    const float sq1 = warp_sum(y1 * y1);
    const float mean_sq = (sq0 + sq1) * (1.0f / static_cast<float>(kDv));
    const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);

    const size_t w_base = norm_shared ? 0u : static_cast<size_t>(h * kDv);
    const float w0 = read_scalar(o_norm_w_raw, w_base + lane, norm_is_f32);
    const float w1 = read_scalar(o_norm_w_raw, w_base + lane + 32u, norm_is_f32);

    out[out_base + lane] = __float2bfloat16_rn(y0 * inv_rms * w0);
    out[out_base + lane + 32u] = __float2bfloat16_rn(y1 * inv_rms * w1);
  }
}

)cuda"
R"cuda(
// ============================================================================
// 1b. Zero-Copy Multi-Lane Decode Fast Path (L <= 8 lanes per launch, v_splits = 4,
//     fused atomic last-split gate+norm)
//     Grid: (H * 4, L, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_decode_lanes_vsplit4(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const unsigned char* __restrict__ o_norm_w_raw,
    float* __restrict__ o_tmp,
    int* __restrict__ done_cnt,
    nv_bfloat16* __restrict__ out,
    PtrArray8 conv_in_ptrs,
    PtrArray8 rec_in_ptrs,
    PtrArray8 conv_out_ptrs,
    PtrArray8 rec_out_ptrs,
    unsigned int L,
    unsigned int b0,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all,
    float decay_lower_bound,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int local_b = blockIdx.y;
  if (h >= H || local_b >= L) return;

  const nv_bfloat16* conv_state_in =
      reinterpret_cast<const nv_bfloat16*>(conv_in_ptrs.p[local_b]);
  const float* rec_state_in =
      reinterpret_cast<const float*>(rec_in_ptrs.p[local_b]);
  nv_bfloat16* conv_state_out =
      reinterpret_cast<nv_bfloat16*>(conv_out_ptrs.p[local_b]);
  float* rec_state_out =
      reinterpret_cast<float*>(rec_out_ptrs.p[local_b]);

  const unsigned int global_b = b0 + local_b;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int db_stride = H * (1u + n_H);
  const unsigned int v_base = v_split * 16u;
  const unsigned int v_row0 = v_base + warp * 4u;

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t bh = static_cast<size_t>(global_b) * H + h;
  const size_t state_h_base = static_cast<size_t>(h) * (kDv * kDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t row_off = state_h_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpVsplit4Shared sh;

  const size_t qkv_b_base = static_cast<size_t>(global_b) * C_all;
  const size_t db_b_base = static_cast<size_t>(global_b) * db_stride;

  auto load_tap4 = [&](int tap, size_t c0) -> uint2 {
    if (tap < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + static_cast<size_t>(tap + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(qkv_gate + qkv_b_base + c0);
  };

  const unsigned int qk_vecs = 1u + n_H;
  for (unsigned int vec = warp; vec < qk_vecs; vec += 4u) {
    const size_t c0 = (vec == 0u)
        ? (static_cast<size_t>(h) * kDk + lane * 4u)
        : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
    const uint2 x0 = load_tap4(-3, c0);
    const uint2 x1 = load_tap4(-2, c0);
    const uint2 x2 = load_tap4(-1, c0);
    const uint2 x3 = load_tap4(0, c0);
    const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
    if (v_split == 0u) {
      *reinterpret_cast<uint2*>(conv_state_out + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + 2u * static_cast<size_t>(C_conv) + c0) = x3;
    }
    const float sum_sq = warp_sum(dot4(act, act));
    if (vec == 0u) {
      const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
      *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
          make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
    } else {
      const unsigned int m = vec - 1u;
      const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
      *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) =
          make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
    }
  }

  for (unsigned int m = warp; m < n_H; m += 4u) {
    if (lane < 4u) {
      const size_t c0 = static_cast<size_t>(C_q + C_k) +
          static_cast<size_t>(h * n_H + m) * kDv + v_base + lane * 4u;
      const uint2 x0 = load_tap4(-3, c0);
      const uint2 x1 = load_tap4(-2, c0);
      const uint2 x2 = load_tap4(-1, c0);
      const uint2 x3 = load_tap4(0, c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      *reinterpret_cast<float4*>(&sh.v[m * 16u + lane * 4u]) = act;
      *reinterpret_cast<uint2*>(conv_state_out + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + 2u * static_cast<size_t>(C_conv) + c0) = x3;
    }
  }
  __syncthreads();

  const float a_val = read_scalar(decay_beta_raw, db_b_base + h, db_is_f32);
  const float g = fmaxf(-expf(A_log[h]) * softplus_f32(a_val + dt_bias[h]), decay_lower_bound);
  const float decay = expf(g);
#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    st[r].x *= decay;
    st[r].y *= decay;
    st[r].z *= decay;
    st[r].w *= decay;
  }

  for (unsigned int m = 0u; m < n_H; ++m) {
    const float b_val = read_scalar(decay_beta_raw, db_b_base + H + h * n_H + m, db_is_f32);
    const float beta_m = sigmoid_f32(b_val);
    const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
    const unsigned int v_off = m * 16u + warp * 4u;
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const float kv_mem = warp_sum(dot4(st[r], km));
      const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
      st[r].x += delta * km.x;
      st[r].y += delta * km.y;
      st[r].z += delta * km.z;
      st[r].w += delta * km.w;
    }
  }

  const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
  const size_t o_base = bh * kDv + v_row0;
#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    const float o_val = warp_sum(dot4(st[r], qm));
    if (lane == 0u) {
      o_tmp[o_base + r] = o_val;
    }
    const size_t row_off = state_h_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(rec_state_out + row_off) = st[r];
  }

  if (lane == 0u) {
    __threadfence();
  }
  __syncthreads();
  __shared__ unsigned int s_is_last;
  if (threadIdx.x == 0u) {
    const int arrived = atomicAdd(done_cnt + bh, 1) + 1;
    if (arrived == 4) {
      done_cnt[bh] = 0;
      s_is_last = 1u;
    } else {
      s_is_last = 0u;
    }
  }
  __syncthreads();
  if (!s_is_last) {
    return;
  }

  if (warp == 0u) {
    const size_t o_head_base = bh * kDv;
    const size_t z_base = qkv_b_base + C_conv + static_cast<size_t>(h) * kDv;
    const size_t out_base = bh * kDv;
    const float o0 = ld_cg_f32(o_tmp + o_head_base + lane);
    const float o1 = ld_cg_f32(o_tmp + o_head_base + lane + 32u);
    const float z0 = __bfloat162float(qkv_gate[z_base + lane]);
    const float z1 = __bfloat162float(qkv_gate[z_base + lane + 32u]);
    const float y0 = o0 * silu_f32(z0);
    const float y1 = o1 * silu_f32(z1);

    const float sq0 = warp_sum(y0 * y0);
    const float sq1 = warp_sum(y1 * y1);
    const float mean_sq = (sq0 + sq1) * (1.0f / static_cast<float>(kDv));
    const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);

    const size_t w_base = norm_shared ? 0u : static_cast<size_t>(h * kDv);
    const float w0 = read_scalar(o_norm_w_raw, w_base + lane, norm_is_f32);
    const float w1 = read_scalar(o_norm_w_raw, w_base + lane + 32u, norm_is_f32);

    out[out_base + lane] = __float2bfloat16_rn(y0 * inv_rms * w0);
    out[out_base + lane + 32u] = __float2bfloat16_rn(y1 * inv_rms * w1);
  }
}

)cuda"
R"cuda(
// ============================================================================
// 1c. Zero-Copy Multi-Lane Decode Fast Path (v_splits = 1, fused gate+norm)
//     Grid: (H, L, 1), Block: (256, 1, 1), L <= 8 lanes per launch
//     Used when H * B >= sm_count: 1x conv4+silu+L2-norm, 0 o_tmp round-trip,
//     safe for in-place rec_state and conv_state donation.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_decode_lanes_fused(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const unsigned char* __restrict__ o_norm_w_raw,
    PtrArray8 conv_in_ptrs,
    PtrArray8 rec_in_ptrs,
    nv_bfloat16* __restrict__ out,
    PtrArray8 conv_out_ptrs,
    PtrArray8 rec_out_ptrs,
    unsigned int L,
    unsigned int b0,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all,
    float decay_lower_bound,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x;
  const unsigned int local_b = blockIdx.y;
  if (h >= H || local_b >= L) return;

  const nv_bfloat16* conv_state_in =
      reinterpret_cast<const nv_bfloat16*>(conv_in_ptrs.p[local_b]);
  const float* rec_state_in =
      reinterpret_cast<const float*>(rec_in_ptrs.p[local_b]);
  nv_bfloat16* conv_state_out =
      reinterpret_cast<nv_bfloat16*>(conv_out_ptrs.p[local_b]);
  float* rec_state_out =
      reinterpret_cast<float*>(rec_out_ptrs.p[local_b]);

  const unsigned int global_b = b0 + local_b;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int db_stride = H * (1u + n_H);

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t state_h_base = static_cast<size_t>(h) * (kDv * kDk);
  float4 st[8];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      const size_t row_off = state_h_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpDecodeShared sh;

  const size_t qkv_b_base = static_cast<size_t>(global_b) * C_all;
  const size_t db_b_base = static_cast<size_t>(global_b) * db_stride;

  auto load_tap4 = [&](int tap, size_t c0) -> uint2 {
    if (tap < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + static_cast<size_t>(tap + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(qkv_gate + qkv_b_base + c0);
  };

  const unsigned int total_vecs = 1u + 2u * n_H;
  for (unsigned int vec = warp; vec < total_vecs; vec += 8u) {
    if (vec <= n_H) {
      const size_t c0 = (vec == 0u)
          ? (static_cast<size_t>(h) * kDk + lane * 4u)
          : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
      const uint2 x0 = load_tap4(-3, c0);
      const uint2 x1 = load_tap4(-2, c0);
      const uint2 x2 = load_tap4(-1, c0);
      const uint2 x3 = load_tap4(0, c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      *reinterpret_cast<uint2*>(conv_state_out + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + 2u * static_cast<size_t>(C_conv) + c0) = x3;
      const float sum_sq = warp_sum(dot4(act, act));
      if (vec == 0u) {
        const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
        *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
            make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
      } else {
        const unsigned int m = vec - 1u;
        const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
        *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) =
            make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
      }
    } else if (lane < 16u) {
      const unsigned int m = vec - 1u - n_H;
      const size_t c0 = static_cast<size_t>(C_q + C_k) +
          static_cast<size_t>(h * n_H + m) * kDv + lane * 4u;
      const uint2 x0 = load_tap4(-3, c0);
      const uint2 x1 = load_tap4(-2, c0);
      const uint2 x2 = load_tap4(-1, c0);
      const uint2 x3 = load_tap4(0, c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      *reinterpret_cast<float4*>(&sh.v[m * kDv + lane * 4u]) = act;
      *reinterpret_cast<uint2*>(conv_state_out + c0) = x1;
      *reinterpret_cast<uint2*>(conv_state_out + C_conv + c0) = x2;
      *reinterpret_cast<uint2*>(conv_state_out + 2u * static_cast<size_t>(C_conv) + c0) = x3;
    }
  }
  __syncthreads();

  const float a_val = read_scalar(decay_beta_raw, db_b_base + h, db_is_f32);
  const float g = fmaxf(-expf(A_log[h]) * softplus_f32(a_val + dt_bias[h]), decay_lower_bound);
  const float decay = expf(g);
#pragma unroll
  for (unsigned int r = 0u; r < 8u; ++r) {
    st[r].x *= decay;
    st[r].y *= decay;
    st[r].z *= decay;
    st[r].w *= decay;
  }

  for (unsigned int m = 0u; m < n_H; ++m) {
    const float b_val = read_scalar(decay_beta_raw, db_b_base + H + h * n_H + m, db_is_f32);
    const float beta_m = sigmoid_f32(b_val);
    const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
    const unsigned int v_off = m * kDv + warp * 8u;
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      const float kv_mem = warp_sum(dot4(st[r], km));
      const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
      st[r].x += delta * km.x;
      st[r].y += delta * km.y;
      st[r].z += delta * km.z;
      st[r].w += delta * km.w;
    }
  }

  const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
#pragma unroll
  for (unsigned int r = 0u; r < 8u; ++r) {
    const float o_val = warp_sum(dot4(st[r], qm));
    if (lane == 0u) {
      sh.y[warp * 8u + r] = o_val;
    }
    const size_t row_off = state_h_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(rec_state_out + row_off) = st[r];
  }
  __syncthreads();

  if (warp == 0u) {
    const size_t z_base = qkv_b_base + C_conv + static_cast<size_t>(h) * kDv;
    const size_t out_base = (static_cast<size_t>(global_b) * H + h) * kDv;
    const float o0 = sh.y[lane];
    const float o1 = sh.y[lane + 32u];
    const float z0 = __bfloat162float(qkv_gate[z_base + lane]);
    const float z1 = __bfloat162float(qkv_gate[z_base + lane + 32u]);
    const float y0 = o0 * silu_f32(z0);
    const float y1 = o1 * silu_f32(z1);

    const float sq0 = warp_sum(y0 * y0);
    const float sq1 = warp_sum(y1 * y1);
    const float mean_sq = (sq0 + sq1) * (1.0f / static_cast<float>(kDv));
    const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);

    const size_t w_base = norm_shared ? 0u : static_cast<size_t>(h * kDv);
    const float w0 = read_scalar(o_norm_w_raw, w_base + lane, norm_is_f32);
    const float w1 = read_scalar(o_norm_w_raw, w_base + lane + 32u, norm_is_f32);

    out[out_base + lane] = __float2bfloat16_rn(y0 * inv_rms * w0);
    out[out_base + lane + 32u] = __float2bfloat16_rn(y1 * inv_rms * w1);
  }
}
)cuda"
R"cuda(
// ============================================================================
// 2. General Decode / Legacy-Tape Batch (K >= 1, optional save_tape)
//    Grid: (H, B, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_decode_batch(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const unsigned char* __restrict__ o_norm_w_raw,
    const nv_bfloat16* conv_state_in,
    const float* rec_state_in,
    nv_bfloat16* __restrict__ out,
    nv_bfloat16* conv_state_out,
    float* rec_state_out,
    float* __restrict__ rec_state_tape,
    nv_bfloat16* __restrict__ conv_state_tape,
    unsigned int B,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int ld_qkv,
    unsigned int ld_db,
    float decay_lower_bound,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x;
  const unsigned int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;

  const bool save_tape = (flags & 1u) != 0u;
  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t state_bh_base = (static_cast<size_t>(b) * H + h) * (kDv * kDk);
  float4 st[8];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      const size_t row_off = state_bh_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpDecodeShared sh;

  const float neg_exp_A = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const size_t qkv_b_base = static_cast<size_t>(b) * K * ld_qkv;
  const size_t db_b_base = static_cast<size_t>(b) * K * ld_db;
  const size_t cin_b_base = static_cast<size_t>(b) * 3u * C_conv;
  const size_t cout_b_base = static_cast<size_t>(b) * 3u * C_conv;
  const size_t out_b_base = static_cast<size_t>(b) * K * (H * kDv);

  auto load_tap4 = [&](int step_pos, size_t c0) -> uint2 {
    if (step_pos < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + cin_b_base + static_cast<size_t>(step_pos + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(step_pos) * ld_qkv + c0);
  };

  auto load_tap2 = [&](int step_pos, size_t c0) -> unsigned int {
    if (step_pos < 0) {
      if (!has_conv_in) return 0u;
      return *reinterpret_cast<const unsigned int*>(
          conv_state_in + cin_b_base + static_cast<size_t>(step_pos + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const unsigned int*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(step_pos) * ld_qkv + c0);
  };

  const unsigned int total_vecs = 1u + 2u * n_H;

  for (unsigned int t = 0u; t < K; ++t) {
    for (unsigned int vec = warp; vec < total_vecs; vec += 8u) {
      if (vec <= n_H) {
        const size_t c0 = (vec == 0u)
            ? (static_cast<size_t>(h) * kDk + lane * 4u)
            : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
        const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
        const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
        const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
        const uint2 x3 = load_tap4(static_cast<int>(t), c0);
        const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
        if (save_tape) {
          const size_t ct_base = (static_cast<size_t>(b) * K + t) * 3u * C_conv + c0;
          *reinterpret_cast<uint2*>(conv_state_tape + ct_base) = x1;
          *reinterpret_cast<uint2*>(conv_state_tape + ct_base + C_conv) = x2;
          *reinterpret_cast<uint2*>(conv_state_tape + ct_base + 2u * static_cast<size_t>(C_conv)) = x3;
        }
        const float sum_sq = warp_sum(dot4(act, act));
        if (vec == 0u) {
          const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
          *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
              make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
        } else {
          const unsigned int m = vec - 1u;
          const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
          *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) =
              make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
        }
      } else {
        const unsigned int m = vec - 1u - n_H;
        const size_t c0 = static_cast<size_t>(C_q + C_k) +
            static_cast<size_t>(h * n_H + m) * kDv + lane * 2u;
        const unsigned int x0 = load_tap2(static_cast<int>(t) - 3, c0);
        const unsigned int x1 = load_tap2(static_cast<int>(t) - 2, c0);
        const unsigned int x2 = load_tap2(static_cast<int>(t) - 1, c0);
        const unsigned int x3 = load_tap2(static_cast<int>(t), c0);
        const float2 f0 = unpack_bf16x2(x0);
        const float2 f1 = unpack_bf16x2(x1);
        const float2 f2 = unpack_bf16x2(x2);
        const float2 f3 = unpack_bf16x2(x3);
        const float4 w0 = load_conv_w4(conv_w_raw, c0 + 0u, cw_is_f32);
        const float4 w1 = load_conv_w4(conv_w_raw, c0 + 1u, cw_is_f32);
        sh.v[m * kDv + lane * 2u + 0u] =
            silu_f32(f0.x * w0.x + f1.x * w0.y + f2.x * w0.z + f3.x * w0.w);
        sh.v[m * kDv + lane * 2u + 1u] =
            silu_f32(f0.y * w1.x + f1.y * w1.y + f2.y * w1.z + f3.y * w1.w);
        if (save_tape) {
          const size_t ct_base = (static_cast<size_t>(b) * K + t) * 3u * C_conv + c0;
          *reinterpret_cast<unsigned int*>(conv_state_tape + ct_base) = x1;
          *reinterpret_cast<unsigned int*>(conv_state_tape + ct_base + C_conv) = x2;
          *reinterpret_cast<unsigned int*>(
              conv_state_tape + ct_base + 2u * static_cast<size_t>(C_conv)) = x3;
        }
      }
    }
    __syncthreads();

    const size_t db_row = db_b_base + static_cast<size_t>(t) * ld_db;
    const float a_val = read_scalar(decay_beta_raw, db_row + h, db_is_f32);
    const float g = fmaxf(neg_exp_A * softplus_f32(a_val + bias_h), decay_lower_bound);
    const float decay = expf(g);
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    for (unsigned int m = 0u; m < n_H; ++m) {
      const float b_val = read_scalar(decay_beta_raw, db_row + H + h * n_H + m, db_is_f32);
      const float beta_m = sigmoid_f32(b_val);
      const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
      const unsigned int v_row0 = m * kDv + warp * 8u;
#pragma unroll
      for (unsigned int r = 0u; r < 8u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (sh.v[v_row0 + r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }

    const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
    float o_local[8];
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      o_local[r] = warp_sum(dot4(st[r], qm));
    }
    if (lane == 0u) {
#pragma unroll
      for (unsigned int r = 0u; r < 8u; ++r) {
        sh.y[warp * 8u + r] = o_local[r];
      }
    }
    __syncthreads();

    float y_val = 0.0f;
    if (tid < kDv) {
      const float z_val = __bfloat162float(
          qkv_gate[qkv_b_base + static_cast<size_t>(t) * ld_qkv + C_conv + h * kDv + tid]);
      y_val = sh.y[tid] * silu_f32(z_val);
    }
    const float w_sq = warp_sum(y_val * y_val);
    if (lane == 0u && warp < 2u) {
      sh.sg_sq[warp] = w_sq;
    }
    __syncthreads();

    if (tid < kDv) {
      const float mean_sq = (sh.sg_sq[0] + sh.sg_sq[1]) * (1.0f / static_cast<float>(kDv));
      const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);
      const size_t w_idx = norm_shared ? static_cast<size_t>(tid) : static_cast<size_t>(h * kDv + tid);
      const float w_norm = read_scalar(o_norm_w_raw, w_idx, norm_is_f32);
      out[out_b_base + static_cast<size_t>(t) * (H * kDv) + h * kDv + tid] =
          __float2bfloat16_rn(y_val * inv_rms * w_norm);
    }

    if (save_tape) {
      const size_t tape_base =
          ((static_cast<size_t>(b) * K + t) * H + h) * (kDv * kDk);
#pragma unroll
      for (unsigned int r = 0u; r < 8u; ++r) {
        const size_t row_off = tape_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
        *reinterpret_cast<float4*>(rec_state_tape + row_off) = st[r];
      }
    }

    if (t + 1u < K) {
      __syncthreads();
    }
  }

#pragma unroll
  for (unsigned int r = 0u; r < 8u; ++r) {
    const size_t row_off = state_bh_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(rec_state_out + row_off) = st[r];
  }

  const int k_last = static_cast<int>(K) - 1;
  for (unsigned int vec = warp; vec < total_vecs; vec += 8u) {
    if (vec <= n_H) {
      const size_t c0 = (vec == 0u)
          ? (static_cast<size_t>(h) * kDk + lane * 4u)
          : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
      // Load all 3 taps into registers before storing for in-place conv_state aliasing safety.
      const uint2 r0 = load_tap4(k_last - 2, c0);
      const uint2 r1 = load_tap4(k_last - 1, c0);
      const uint2 r2 = load_tap4(k_last, c0);
      const size_t co_base = cout_b_base + c0;
      *reinterpret_cast<uint2*>(conv_state_out + co_base) = r0;
      *reinterpret_cast<uint2*>(conv_state_out + co_base + C_conv) = r1;
      *reinterpret_cast<uint2*>(conv_state_out + co_base + 2u * static_cast<size_t>(C_conv)) = r2;
    } else {
      const unsigned int m = vec - 1u - n_H;
      const size_t c0 = static_cast<size_t>(C_q + C_k) +
          static_cast<size_t>(h * n_H + m) * kDv + lane * 2u;
      const unsigned int r0 = load_tap2(k_last - 2, c0);
      const unsigned int r1 = load_tap2(k_last - 1, c0);
      const unsigned int r2 = load_tap2(k_last, c0);
      const size_t co_base = cout_b_base + c0;
      *reinterpret_cast<unsigned int*>(conv_state_out + co_base) = r0;
      *reinterpret_cast<unsigned int*>(conv_state_out + co_base + C_conv) = r1;
      *reinterpret_cast<unsigned int*>(conv_state_out + co_base + 2u * static_cast<size_t>(C_conv)) = r2;
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3. Deferred-Fold Verify (v_splits = 4)
//    Grid: (H * 4, B, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_verify_deferred(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const nv_bfloat16* __restrict__ conv_state_in,
    const float* __restrict__ rec_state_in,
    float* __restrict__ o_tmp,
    float* __restrict__ k_hat_tape,
    float* __restrict__ v_tape,
    float* __restrict__ g_beta_tape,
    nv_bfloat16* __restrict__ conv_state_tape,
    unsigned int B,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all,
    float decay_lower_bound,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int db_stride = H * (1u + n_H);
  const unsigned int v_base = v_split * 16u;
  const unsigned int v_row0 = v_base + warp * 4u;

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;

  const size_t state_bh_base = (static_cast<size_t>(b) * H + h) * (kDv * kDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t row_off = state_bh_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpVsplit4Shared sh;

  const float neg_exp_A = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const size_t qkv_b_base = static_cast<size_t>(b) * K * C_all;
  const size_t db_b_base = static_cast<size_t>(b) * K * db_stride;
  const size_t cin_b_base = static_cast<size_t>(b) * 3u * C_conv;

  auto load_tap4 = [&](int step_pos, size_t c0) -> uint2 {
    if (step_pos < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + cin_b_base + static_cast<size_t>(step_pos + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(step_pos) * C_all + c0);
  };

  const unsigned int qk_vecs = 1u + n_H;

  for (unsigned int t = 0u; t < K; ++t) {
    const size_t step_bth = (static_cast<size_t>(b) * K + t) * H + h;
    const size_t ct_step_base = (static_cast<size_t>(b) * K + t) * 3u * C_conv;

    for (unsigned int vec = warp; vec < qk_vecs; vec += 4u) {
      const size_t c0 = (vec == 0u)
          ? (static_cast<size_t>(h) * kDk + lane * 4u)
          : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
      const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
      const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
      const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
      const uint2 x3 = load_tap4(static_cast<int>(t), c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      if (v_split == 0u) {
        *reinterpret_cast<uint2*>(conv_state_tape + ct_step_base + c0) = x1;
        *reinterpret_cast<uint2*>(conv_state_tape + ct_step_base + C_conv + c0) = x2;
        *reinterpret_cast<uint2*>(
            conv_state_tape + ct_step_base + 2u * static_cast<size_t>(C_conv) + c0) = x3;
      }
      const float sum_sq = warp_sum(dot4(act, act));
      if (vec == 0u) {
        const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
        *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
            make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
      } else {
        const unsigned int m = vec - 1u;
        const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
        const float4 kf = make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
        *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) = kf;
        if (v_split == 0u) {
          const size_t k_dst = (step_bth * n_H + m) * kDk + lane * 4u;
          *reinterpret_cast<float4*>(k_hat_tape + k_dst) = kf;
        }
      }
    }

    for (unsigned int m = warp; m < n_H; m += 4u) {
      if (lane < 4u) {
        const size_t c0 = static_cast<size_t>(C_q + C_k) +
            static_cast<size_t>(h * n_H + m) * kDv + v_base + lane * 4u;
        const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
        const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
        const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
        const uint2 x3 = load_tap4(static_cast<int>(t), c0);
        const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
        *reinterpret_cast<float4*>(&sh.v[m * 16u + lane * 4u]) = act;
        const size_t v_dst = (step_bth * n_H + m) * kDv + v_base + lane * 4u;
        *reinterpret_cast<float4*>(v_tape + v_dst) = act;
        *reinterpret_cast<uint2*>(conv_state_tape + ct_step_base + c0) = x1;
        *reinterpret_cast<uint2*>(conv_state_tape + ct_step_base + C_conv + c0) = x2;
        *reinterpret_cast<uint2*>(
            conv_state_tape + ct_step_base + 2u * static_cast<size_t>(C_conv) + c0) = x3;
      }
    }
    __syncthreads();

    const size_t db_row = db_b_base + static_cast<size_t>(t) * db_stride;
    const float a_val = read_scalar(decay_beta_raw, db_row + h, db_is_f32);
    const float g = fmaxf(neg_exp_A * softplus_f32(a_val + bias_h), decay_lower_bound);
    const float decay = expf(g);
    const size_t gb_base = step_bth * (1u + n_H);
    if (v_split == 0u && warp == 0u && lane == 0u) {
      g_beta_tape[gb_base] = decay;
    }

#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    for (unsigned int m = 0u; m < n_H; ++m) {
      const float b_val = read_scalar(decay_beta_raw, db_row + H + h * n_H + m, db_is_f32);
      const float beta_m = sigmoid_f32(b_val);
      if (v_split == 0u && warp == 0u && lane == 0u) {
        g_beta_tape[gb_base + 1u + m] = beta_m;
      }
      const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
      const unsigned int v_off = m * 16u + warp * 4u;
#pragma unroll
      for (unsigned int r = 0u; r < 4u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }

    const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
    const size_t o_base = step_bth * kDv + v_row0;
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const float o_val = warp_sum(dot4(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + r] = o_val;
      }
    }

    if (t + 1u < K) {
      __syncthreads();
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// 3b. Zero-Copy Multi-Lane Deferred-Fold Verify (L <= 8 lanes per launch)
//     Grid: (H * 4, L, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_verify_deferred_lanes(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    PtrArray8 conv_in_ptrs,
    PtrArray8 rec_in_ptrs,
    float* __restrict__ o_tmp,
    float* __restrict__ k_hat_tape,
    float* __restrict__ v_tape,
    float* __restrict__ g_beta_tape,
    unsigned int L,
    unsigned int b0,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all,
    float decay_lower_bound,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int local_b = blockIdx.y;
  if (h >= H || local_b >= L) return;

  const nv_bfloat16* conv_state_in =
      reinterpret_cast<const nv_bfloat16*>(conv_in_ptrs.p[local_b]);
  const float* rec_state_in =
      reinterpret_cast<const float*>(rec_in_ptrs.p[local_b]);

  const unsigned int global_b = b0 + local_b;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int db_stride = H * (1u + n_H);
  const unsigned int v_base = v_split * 16u;
  const unsigned int v_row0 = v_base + warp * 4u;

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;

  const size_t state_h_base = static_cast<size_t>(h) * (kDv * kDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t row_off = state_h_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpVsplit4Shared sh;

  const float neg_exp_A = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const size_t qkv_b_base = static_cast<size_t>(global_b) * K * C_all;
  const size_t db_b_base = static_cast<size_t>(global_b) * K * db_stride;

  auto load_tap4 = [&](int step_pos, size_t c0) -> uint2 {
    if (step_pos < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + static_cast<size_t>(step_pos + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(step_pos) * C_all + c0);
  };

  const unsigned int qk_vecs = 1u + n_H;

  for (unsigned int t = 0u; t < K; ++t) {
    const size_t step_bth = (static_cast<size_t>(global_b) * K + t) * H + h;

    for (unsigned int vec = warp; vec < qk_vecs; vec += 4u) {
      const size_t c0 = (vec == 0u)
          ? (static_cast<size_t>(h) * kDk + lane * 4u)
          : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
      const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
      const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
      const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
      const uint2 x3 = load_tap4(static_cast<int>(t), c0);
      const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
      const float sum_sq = warp_sum(dot4(act, act));
      if (vec == 0u) {
        const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
        *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
            make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
      } else {
        const unsigned int m = vec - 1u;
        const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
        const float4 kf = make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
        *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) = kf;
        if (v_split == 0u) {
          const size_t k_dst = (step_bth * n_H + m) * kDk + lane * 4u;
          *reinterpret_cast<float4*>(k_hat_tape + k_dst) = kf;
        }
      }
    }

    for (unsigned int m = warp; m < n_H; m += 4u) {
      if (lane < 4u) {
        const size_t c0 = static_cast<size_t>(C_q + C_k) +
            static_cast<size_t>(h * n_H + m) * kDv + v_base + lane * 4u;
        const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
        const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
        const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
        const uint2 x3 = load_tap4(static_cast<int>(t), c0);
        const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
        *reinterpret_cast<float4*>(&sh.v[m * 16u + lane * 4u]) = act;
        const size_t v_dst = (step_bth * n_H + m) * kDv + v_base + lane * 4u;
        *reinterpret_cast<float4*>(v_tape + v_dst) = act;
      }
    }
    __syncthreads();

    const size_t db_row = db_b_base + static_cast<size_t>(t) * db_stride;
    const float a_val = read_scalar(decay_beta_raw, db_row + h, db_is_f32);
    const float g = fmaxf(neg_exp_A * softplus_f32(a_val + bias_h), decay_lower_bound);
    const float decay = expf(g);
    const size_t gb_base = step_bth * (1u + n_H);
    if (v_split == 0u && warp == 0u && lane == 0u) {
      g_beta_tape[gb_base] = decay;
    }

#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    for (unsigned int m = 0u; m < n_H; ++m) {
      const float b_val = read_scalar(decay_beta_raw, db_row + H + h * n_H + m, db_is_f32);
      const float beta_m = sigmoid_f32(b_val);
      if (v_split == 0u && warp == 0u && lane == 0u) {
        g_beta_tape[gb_base + 1u + m] = beta_m;
      }
      const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
      const unsigned int v_off = m * 16u + warp * 4u;
#pragma unroll
      for (unsigned int r = 0u; r < 4u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }

    const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
    const size_t o_base = step_bth * kDv + v_row0;
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const float o_val = warp_sum(dot4(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + r] = o_val;
      }
    }

    if (t + 1u < K) {
      __syncthreads();
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 3c. Zero-Copy Multi-Lane Deferred-Fold Verify (v_splits = 1, fused gate+norm)
//     Grid: (H, L, 1), Block: (256, 1, 1), L <= 8 lanes per launch
//     Used when H * B >= sm_count: eliminates o_tmp DRAM round-trip & 2nd kernel.
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_verify_deferred_lanes_fused(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const unsigned char* __restrict__ o_norm_w_raw,
    PtrArray8 conv_in_ptrs,
    PtrArray8 rec_in_ptrs,
    nv_bfloat16* __restrict__ out,
    float* __restrict__ k_hat_tape,
    float* __restrict__ v_tape,
    float* __restrict__ g_beta_tape,
    unsigned int L,
    unsigned int b0,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all,
    float decay_lower_bound,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x;
  const unsigned int local_b = blockIdx.y;
  if (h >= H || local_b >= L) return;

  const nv_bfloat16* conv_state_in =
      reinterpret_cast<const nv_bfloat16*>(conv_in_ptrs.p[local_b]);
  const float* rec_state_in =
      reinterpret_cast<const float*>(rec_in_ptrs.p[local_b]);

  const unsigned int global_b = b0 + local_b;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;
  const unsigned int db_stride = H * (1u + n_H);

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t state_h_base = static_cast<size_t>(h) * (kDv * kDk);
  float4 st[8];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      const size_t row_off = state_h_base + static_cast<size_t>(warp * 8u + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + row_off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  __shared__ GdpDecodeShared sh;

  const float neg_exp_A = -expf(A_log[h]);
  const float bias_h = dt_bias[h];

  const size_t qkv_b_base = static_cast<size_t>(global_b) * K * C_all;
  const size_t db_b_base = static_cast<size_t>(global_b) * K * db_stride;
  const size_t out_b_base = static_cast<size_t>(global_b) * K * (H * kDv);

  auto load_tap4 = [&](int step_pos, size_t c0) -> uint2 {
    if (step_pos < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + static_cast<size_t>(step_pos + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(step_pos) * C_all + c0);
  };

  const unsigned int total_vecs = 1u + 2u * n_H;

  for (unsigned int t = 0u; t < K; ++t) {
    const size_t step_bth = (static_cast<size_t>(global_b) * K + t) * H + h;

    for (unsigned int vec = warp; vec < total_vecs; vec += 8u) {
      if (vec <= n_H) {
        const size_t c0 = (vec == 0u)
            ? (static_cast<size_t>(h) * kDk + lane * 4u)
            : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (vec - 1u)) * kDk + lane * 4u);
        const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
        const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
        const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
        const uint2 x3 = load_tap4(static_cast<int>(t), c0);
        const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
        const float sum_sq = warp_sum(dot4(act, act));
        if (vec == 0u) {
          const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
          *reinterpret_cast<float4*>(&sh.q[lane * 4u]) =
              make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
        } else {
          const unsigned int m = vec - 1u;
          const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
          const float4 kf = make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv);
          *reinterpret_cast<float4*>(&sh.k[m * kDk + lane * 4u]) = kf;
          const size_t k_dst = (step_bth * n_H + m) * kDk + lane * 4u;
          *reinterpret_cast<float4*>(k_hat_tape + k_dst) = kf;
        }
      } else if (lane < 16u) {
        const unsigned int m = vec - 1u - n_H;
        const size_t c0 = static_cast<size_t>(C_q + C_k) +
            static_cast<size_t>(h * n_H + m) * kDv + lane * 4u;
        const uint2 x0 = load_tap4(static_cast<int>(t) - 3, c0);
        const uint2 x1 = load_tap4(static_cast<int>(t) - 2, c0);
        const uint2 x2 = load_tap4(static_cast<int>(t) - 1, c0);
        const uint2 x3 = load_tap4(static_cast<int>(t), c0);
        const float4 act = conv4_silu_bf16x4(x0, x1, x2, x3, conv_w_raw, c0, cw_is_f32);
        *reinterpret_cast<float4*>(&sh.v[m * kDv + lane * 4u]) = act;
        const size_t v_dst = (step_bth * n_H + m) * kDv + lane * 4u;
        *reinterpret_cast<float4*>(v_tape + v_dst) = act;
      }
    }
    __syncthreads();

    const size_t db_row = db_b_base + static_cast<size_t>(t) * db_stride;
    const float a_val = read_scalar(decay_beta_raw, db_row + h, db_is_f32);
    const float g = fmaxf(neg_exp_A * softplus_f32(a_val + bias_h), decay_lower_bound);
    const float decay = expf(g);
    const size_t gb_base = step_bth * (1u + n_H);
    if (warp == 0u && lane == 0u) {
      g_beta_tape[gb_base] = decay;
    }

#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    for (unsigned int m = 0u; m < n_H; ++m) {
      const float b_val = read_scalar(decay_beta_raw, db_row + H + h * n_H + m, db_is_f32);
      const float beta_m = sigmoid_f32(b_val);
      if (warp == 0u && lane == 0u) {
        g_beta_tape[gb_base + 1u + m] = beta_m;
      }
      const float4 km = *reinterpret_cast<const float4*>(&sh.k[m * kDk + lane * 4u]);
      const unsigned int v_off = m * kDv + warp * 8u;
#pragma unroll
      for (unsigned int r = 0u; r < 8u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (sh.v[v_off + r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }

    const float4 qm = *reinterpret_cast<const float4*>(&sh.q[lane * 4u]);
#pragma unroll
    for (unsigned int r = 0u; r < 8u; ++r) {
      const float o_val = warp_sum(dot4(st[r], qm));
      if (lane == 0u) {
        sh.y[warp * 8u + r] = o_val;
      }
    }
    __syncthreads();

    // Fused Mamba2 Output Gate + Per-Head RMSNorm (bit-exact with nemochonk_gdp_prefill_gate_norm).
    // Only reads sh.y (never sh.q/k/v); next step writes sh.q/k/v before its __syncthreads(),
    // so no post-epilogue barrier is needed.
    if (warp == 0u) {
      const size_t z_base = qkv_b_base + static_cast<size_t>(t) * C_all + C_conv + h * kDv;
      const size_t out_base = out_b_base + static_cast<size_t>(t) * (H * kDv) + h * kDv;
      const float o0 = sh.y[lane];
      const float o1 = sh.y[lane + 32u];
      const float z0 = __bfloat162float(qkv_gate[z_base + lane]);
      const float z1 = __bfloat162float(qkv_gate[z_base + lane + 32u]);
      const float y0 = o0 * silu_f32(z0);
      const float y1 = o1 * silu_f32(z1);

      const float sq0 = warp_sum(y0 * y0);
      const float sq1 = warp_sum(y1 * y1);
      const float mean_sq = (sq0 + sq1) * (1.0f / static_cast<float>(kDv));
      const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);

      const size_t w_base = norm_shared ? 0u : static_cast<size_t>(h * kDv);
      const float w0 = read_scalar(o_norm_w_raw, w_base + lane, norm_is_f32);
      const float w1 = read_scalar(o_norm_w_raw, w_base + lane + 32u, norm_is_f32);

      out[out_base + lane] = __float2bfloat16_rn(y0 * inv_rms * w0);
      out[out_base + lane + 32u] = __float2bfloat16_rn(y1 * inv_rms * w1);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 4. Deferred Replay Commit (v_splits = 4, 0 barriers, 0 SMEM)
//    Grid: (H * 4, B_out, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_replay_commit(
    const float* __restrict__ rec_state_in,
    const float* __restrict__ k_hat_tape,
    const float* __restrict__ v_tape,
    const float* __restrict__ g_beta_tape,
    const int* __restrict__ keep_steps,
    float* __restrict__ rec_state_out,
    unsigned int B,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int lane_idx,
    unsigned int keep_scalar,
    unsigned int single_lane) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int b_out = blockIdx.y;
  const unsigned int b_in = single_lane ? lane_idx : b_out;
  if (h >= H || b_in >= B || (!single_lane && b_out >= B) || (single_lane && b_out != 0u)) {
    return;
  }

  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int v_row0 = v_split * 16u + warp * 4u;

  const int keep_raw = single_lane ? static_cast<int>(keep_scalar) : keep_steps[b_in];
  const unsigned int keep = (keep_raw <= 0) ? 0u : min(static_cast<unsigned int>(keep_raw), K);

  const size_t state_in_base = (static_cast<size_t>(b_in) * H + h) * (kDv * kDk);
  const size_t state_out_base = (static_cast<size_t>(b_out) * H + h) * (kDv * kDk);

  float4 st[4];
#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    const size_t off = state_in_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
    st[r] = *reinterpret_cast<const float4*>(rec_state_in + off);
  }

  for (unsigned int t = 0u; t < keep; ++t) {
    const size_t step_bth = (static_cast<size_t>(b_in) * K + t) * H + h;
    const size_t gb_base = step_bth * (1u + n_H);
    const float decay = g_beta_tape[gb_base];
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    const size_t k_step_base = step_bth * n_H * kDk + lane * 4u;
    const size_t v_step_base = step_bth * n_H * kDv + v_row0;
    for (unsigned int m = 0u; m < n_H; ++m) {
      const float beta_m = g_beta_tape[gb_base + 1u + m];
      const float4 km = *reinterpret_cast<const float4*>(k_hat_tape + k_step_base + m * kDk);
      const float4 vm = *reinterpret_cast<const float4*>(v_tape + v_step_base + m * kDv);
      const float v_arr[4] = {vm.x, vm.y, vm.z, vm.w};
#pragma unroll
      for (unsigned int r = 0u; r < 4u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (v_arr[r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }
  }

#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    const size_t off = state_out_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(rec_state_out + off) = st[r];
  }
}

// ============================================================================
// 4b. Zero-Copy Multi-Lane Deferred Replay Commit (L <= 8, 0 barriers, 0 SMEM)
//     Grid: (H * 4, L, 1), Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_replay_commit_lanes(
    const float* __restrict__ k_hat_tape,
    const float* __restrict__ v_tape,
    const float* __restrict__ g_beta_tape,
    const nv_bfloat16* __restrict__ qkv_gate,
    PtrArray8 conv_in_ptrs,
    PtrArray8 rec_in_ptrs,
    PtrArray8 conv_out_ptrs,
    PtrArray8 rec_out_ptrs,
    U32Array8 keep_steps_chunk,
    unsigned int L,
    unsigned int b0,
    unsigned int K,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int C_all) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int local_b = blockIdx.y;
  if (h >= H || local_b >= L) return;

  const nv_bfloat16* conv_state_in =
      reinterpret_cast<const nv_bfloat16*>(conv_in_ptrs.p[local_b]);
  const float* rec_state_in =
      reinterpret_cast<const float*>(rec_in_ptrs.p[local_b]);
  nv_bfloat16* conv_state_out =
      reinterpret_cast<nv_bfloat16*>(conv_out_ptrs.p[local_b]);
  float* rec_state_out =
      reinterpret_cast<float*>(rec_out_ptrs.p[local_b]);
  const unsigned int keep = min(keep_steps_chunk.v[local_b], K);

  const unsigned int global_b = b0 + local_b;
  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int v_row0 = v_split * 16u + warp * 4u;

  // Part 1: Race-free column-owned register load-before-store rebuild of conv_state_out [3, C_conv] BF16.
  // In-place aliasing safe even when conv_state_out == conv_state_in and keep in {1, 2}:
  // each thread owns disjoint column `col`, loads all 3 rows (step_pos = keep - 3 + {0, 1, 2})
  // into registers FIRST, and ONLY THEN stores rows 0..2 to conv_state_out.
  if (keep > 0u || conv_state_out != conv_state_in) {
    const int keep_i = static_cast<int>(keep);
    const int s0 = keep_i - 3;
    const int s1 = keep_i - 2;
    const int s2 = keep_i - 1;
    const size_t qkv_b_base = static_cast<size_t>(global_b) * K * C_all;
    const nv_bfloat16* row_src0 = (s0 < 0)
        ? (conv_state_in + static_cast<size_t>(s0 + 3) * C_conv)
        : (qkv_gate + qkv_b_base + static_cast<size_t>(s0) * C_all);
    const nv_bfloat16* row_src1 = (s1 < 0)
        ? (conv_state_in + static_cast<size_t>(s1 + 3) * C_conv)
        : (qkv_gate + qkv_b_base + static_cast<size_t>(s1) * C_all);
    const nv_bfloat16* row_src2 = (s2 < 0)
        ? (conv_state_in + static_cast<size_t>(s2 + 3) * C_conv)
        : (qkv_gate + qkv_b_base + static_cast<size_t>(s2) * C_all);

    const size_t conv_stride = static_cast<size_t>(H * 4u) * 128u;
    if (((C_conv & 7u) == 0u) && ((C_all & 7u) == 0u)) {
      const size_t cols_u4 = static_cast<size_t>(C_conv) >> 3u;
      const uint4* src0_u4 = reinterpret_cast<const uint4*>(row_src0);
      const uint4* src1_u4 = reinterpret_cast<const uint4*>(row_src1);
      const uint4* src2_u4 = reinterpret_cast<const uint4*>(row_src2);
      uint4* dst0_u4 = reinterpret_cast<uint4*>(conv_state_out);
      uint4* dst1_u4 = reinterpret_cast<uint4*>(conv_state_out + C_conv);
      uint4* dst2_u4 = reinterpret_cast<uint4*>(conv_state_out + 2u * static_cast<size_t>(C_conv));
      for (size_t col = static_cast<size_t>(blockIdx.x) * 128u + tid;
           col < cols_u4; col += conv_stride) {
        const uint4 r0 = src0_u4[col];
        const uint4 r1 = src1_u4[col];
        const uint4 r2 = src2_u4[col];
        dst0_u4[col] = r0;
        dst1_u4[col] = r1;
        dst2_u4[col] = r2;
      }
    } else {
      const size_t cols = static_cast<size_t>(C_conv);
      nv_bfloat16* dst0 = conv_state_out;
      nv_bfloat16* dst1 = conv_state_out + C_conv;
      nv_bfloat16* dst2 = conv_state_out + 2u * static_cast<size_t>(C_conv);
      for (size_t col = static_cast<size_t>(blockIdx.x) * 128u + tid;
           col < cols; col += conv_stride) {
        const nv_bfloat16 r0 = row_src0[col];
        const nv_bfloat16 r1 = row_src1[col];
        const nv_bfloat16 r2 = row_src2[col];
        dst0[col] = r0;
        dst1[col] = r1;
        dst2[col] = r2;
      }
    }
  }

  // Part 2: Replay 0..keep steps on standalone rec_state_in [H, 64, 128].
  // In-place aliasing safe: each thread owns 4 disjoint float4 rows, reads them into
  // registers st[0..3] before the replay loop (which never re-reads rec_state_in), and
  // writes st[0..3] back to the exact same offsets.
  if (keep > 0u || rec_state_out != rec_state_in) {
    const size_t state_h_base = static_cast<size_t>(h) * (kDv * kDk);
    float4 st[4];
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t off = state_h_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(rec_state_in + off);
    }

    for (unsigned int t = 0u; t < keep; ++t) {
      const size_t step_bth = (static_cast<size_t>(global_b) * K + t) * H + h;
      const size_t gb_base = step_bth * (1u + n_H);
      const float decay = g_beta_tape[gb_base];
#pragma unroll
      for (unsigned int r = 0u; r < 4u; ++r) {
        st[r].x *= decay;
        st[r].y *= decay;
        st[r].z *= decay;
        st[r].w *= decay;
      }

      const size_t k_step_base = step_bth * n_H * kDk + lane * 4u;
      const size_t v_step_base = step_bth * n_H * kDv + v_row0;
      for (unsigned int m = 0u; m < n_H; ++m) {
        const float beta_m = g_beta_tape[gb_base + 1u + m];
        const float4 km = *reinterpret_cast<const float4*>(k_hat_tape + k_step_base + m * kDk);
        const float4 vm = *reinterpret_cast<const float4*>(v_tape + v_step_base + m * kDv);
        const float v_arr[4] = {vm.x, vm.y, vm.z, vm.w};
#pragma unroll
        for (unsigned int r = 0u; r < 4u; ++r) {
          const float kv_mem = warp_sum(dot4(st[r], km));
          const float delta = beta_m * (v_arr[r] - kv_mem);
          st[r].x += delta * km.x;
          st[r].y += delta * km.y;
          st[r].z += delta * km.z;
          st[r].w += delta * km.w;
        }
      }
    }

#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t off = state_h_base + static_cast<size_t>(v_row0 + r) * kDk + lane * 4u;
      *reinterpret_cast<float4*>(rec_state_out + off) = st[r];
    }
  }
}

)cuda"
R"cuda(
// ============================================================================
// 5a. Prefill Dispatch 1: Conv + SiLU + L2-Norm + Gate Prep (FP16 outputs)
//     Grid: (prep_tgs, B, 1), Block: (256, 1, 1)
// ============================================================================
extern "C" __global__ __launch_bounds__(256) void nemochonk_gdp_prefill_conv_prep(
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ decay_beta_raw,
    const unsigned char* __restrict__ conv_w_raw,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const nv_bfloat16* conv_state_in,
    __half* __restrict__ q_hat,
    __half* __restrict__ k_hat,
    __half* __restrict__ v_act,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    nv_bfloat16* conv_state_out,
    unsigned int B,
    unsigned int tc,
    unsigned int t0,
    unsigned int total_T,
    unsigned int H,
    unsigned int n_H,
    unsigned int C_conv,
    unsigned int ld_qkv,
    unsigned int ld_db,
    float decay_lower_bound,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int b = blockIdx.y;
  if (b >= B) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;

  const unsigned int C_q = H * kDk;
  const unsigned int C_k = H * n_H * kDk;

  const bool has_conv_in = ((flags >> 1u) & 1u) != 0u;
  const bool db_is_f32 = ((flags >> 3u) & 1u) != 0u;
  const bool cw_is_f32 = ((flags >> 4u) & 1u) != 0u;
  const bool write_conv_out = ((flags >> 7u) & 1u) != 0u;
  const bool emit_g_log = ((flags >> 8u) & 1u) != 0u;

  const unsigned int qk_per_head = 1u + n_H;
  const unsigned int qk_vecs = H * qk_per_head;
  const unsigned int v_vecs = (H * n_H + 1u) / 2u;
  const unsigned int total_vecs = qk_vecs + v_vecs;
  const unsigned int num_t_tiles = (tc + kPrefillTileT - 1u) / kPrefillTileT;

  const unsigned int global_warp = blockIdx.x * 8u + warp;
  const unsigned int global_tid = blockIdx.x * 256u + tid;

  const size_t qkv_b_base = static_cast<size_t>(b) * total_T * ld_qkv;
  const size_t cin_b_base = static_cast<size_t>(b) * 3u * C_conv;
  const size_t cout_b_base = static_cast<size_t>(b) * 3u * C_conv;

  auto load_row_tap4 = [&](int global_t, size_t c0) -> uint2 {
    if (global_t < 0) {
      if (!has_conv_in) return make_uint2(0u, 0u);
      return *reinterpret_cast<const uint2*>(
          conv_state_in + cin_b_base + static_cast<size_t>(global_t + 3) * C_conv + c0);
    }
    return *reinterpret_cast<const uint2*>(
        qkv_gate + qkv_b_base + static_cast<size_t>(global_t) * ld_qkv + c0);
  };

  if (global_warp < total_vecs * num_t_tiles) {
    const unsigned int t_tile = global_warp / total_vecs;
    const unsigned int vec_id = global_warp - t_tile * total_vecs;
    const unsigned int lt_start = t_tile * kPrefillTileT;
    const unsigned int lt_end = min(tc, lt_start + kPrefillTileT);

    if (vec_id < qk_vecs) {
      const unsigned int h = vec_id / qk_per_head;
      const unsigned int sub = vec_id - h * qk_per_head;
      const size_t c0 = (sub == 0u)
          ? (static_cast<size_t>(h) * kDk + lane * 4u)
          : (static_cast<size_t>(C_q) + static_cast<size_t>(h * n_H + (sub - 1u)) * kDk + lane * 4u);
      float4 cw[4];
#pragma unroll
      for (unsigned int e = 0u; e < 4u; ++e) {
        cw[e] = load_conv_w4(conv_w_raw, c0 + e, cw_is_f32);
      }
      const int gt0 = static_cast<int>(t0 + lt_start);
      uint2 x0 = load_row_tap4(gt0 - 3, c0);
      uint2 x1 = load_row_tap4(gt0 - 2, c0);
      uint2 x2 = load_row_tap4(gt0 - 1, c0);
      for (unsigned int lt = lt_start; lt < lt_end; ++lt) {
        const uint2 x3 = load_row_tap4(static_cast<int>(t0 + lt), c0);
        const float4 f0 = unpack_bf16x4(x0);
        const float4 f1 = unpack_bf16x4(x1);
        const float4 f2 = unpack_bf16x4(x2);
        const float4 f3 = unpack_bf16x4(x3);
        const float4 act = make_float4(
            silu_f32(f0.x * cw[0].x + f1.x * cw[0].y + f2.x * cw[0].z + f3.x * cw[0].w),
            silu_f32(f0.y * cw[1].x + f1.y * cw[1].y + f2.y * cw[1].z + f3.y * cw[1].w),
            silu_f32(f0.z * cw[2].x + f1.z * cw[2].y + f2.z * cw[2].z + f3.z * cw[2].w),
            silu_f32(f0.w * cw[3].x + f1.w * cw[3].y + f2.w * cw[3].z + f3.w * cw[3].w));
        x0 = x1;
        x1 = x2;
        x2 = x3;
        const float sum_sq = warp_sum(dot4(act, act));
        if (sub == 0u) {
          const float inv = (1.0f / sqrtf(sum_sq + 1e-6f)) * kInvSqrtDk;
          const size_t dst = ((static_cast<size_t>(b) * tc + lt) * H + h) * kDk + lane * 4u;
          *reinterpret_cast<uint2*>(q_hat + dst) =
              pack_f16x4(make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv));
        } else {
          const unsigned int m = sub - 1u;
          const float inv = 1.0f / sqrtf(sum_sq + 1e-6f);
          const size_t dst =
              (((static_cast<size_t>(b) * tc + lt) * H + h) * n_H + m) * kDk + lane * 4u;
          *reinterpret_cast<uint2*>(k_hat + dst) =
              pack_f16x4(make_float4(act.x * inv, act.y * inv, act.z * inv, act.w * inv));
        }
      }
      if (write_conv_out && (t0 + lt_end == total_T)) {
        const size_t co_base = cout_b_base + c0;
        *reinterpret_cast<uint2*>(conv_state_out + co_base) = x0;
        *reinterpret_cast<uint2*>(conv_state_out + co_base + C_conv) = x1;
        *reinterpret_cast<uint2*>(conv_state_out + co_base + 2u * static_cast<size_t>(C_conv)) = x2;
      }
    } else {
      const unsigned int v_sg = vec_id - qk_vecs;
      const unsigned int total_v_elems = H * n_H * kDv;
      const unsigned int v_elem0 = v_sg * 128u + lane * 4u;
      if (v_elem0 < total_v_elems) {
        const size_t c0 = static_cast<size_t>(C_q + C_k) + v_elem0;
        float4 cw[4];
#pragma unroll
        for (unsigned int e = 0u; e < 4u; ++e) {
          cw[e] = load_conv_w4(conv_w_raw, c0 + e, cw_is_f32);
        }
        const int gt0 = static_cast<int>(t0 + lt_start);
        uint2 x0 = load_row_tap4(gt0 - 3, c0);
        uint2 x1 = load_row_tap4(gt0 - 2, c0);
        uint2 x2 = load_row_tap4(gt0 - 1, c0);
        for (unsigned int lt = lt_start; lt < lt_end; ++lt) {
          const uint2 x3 = load_row_tap4(static_cast<int>(t0 + lt), c0);
          const float4 f0 = unpack_bf16x4(x0);
          const float4 f1 = unpack_bf16x4(x1);
          const float4 f2 = unpack_bf16x4(x2);
          const float4 f3 = unpack_bf16x4(x3);
          const float4 act = make_float4(
              fminf(fmaxf(silu_f32(f0.x * cw[0].x + f1.x * cw[0].y + f2.x * cw[0].z + f3.x * cw[0].w), -65504.0f), 65504.0f),
              fminf(fmaxf(silu_f32(f0.y * cw[1].x + f1.y * cw[1].y + f2.y * cw[1].z + f3.y * cw[1].w), -65504.0f), 65504.0f),
              fminf(fmaxf(silu_f32(f0.z * cw[2].x + f1.z * cw[2].y + f2.z * cw[2].z + f3.z * cw[2].w), -65504.0f), 65504.0f),
              fminf(fmaxf(silu_f32(f0.w * cw[3].x + f1.w * cw[3].y + f2.w * cw[3].z + f3.w * cw[3].w), -65504.0f), 65504.0f));
          x0 = x1;
          x1 = x2;
          x2 = x3;
          const size_t dst = (static_cast<size_t>(b) * tc + lt) * total_v_elems + v_elem0;
          *reinterpret_cast<uint2*>(v_act + dst) = pack_f16x4(act);
        }
        if (write_conv_out && (t0 + lt_end == total_T)) {
          const size_t co_base = cout_b_base + c0;
          *reinterpret_cast<uint2*>(conv_state_out + co_base) = x0;
          *reinterpret_cast<uint2*>(conv_state_out + co_base + C_conv) = x1;
          *reinterpret_cast<uint2*>(conv_state_out + co_base + 2u * static_cast<size_t>(C_conv)) = x2;
        }
      }
    }
  }

  const unsigned int total_gate_items = tc * H;
  if (global_tid < total_gate_items) {
    const unsigned int lt = global_tid / H;
    const unsigned int h = global_tid - lt * H;
    const unsigned int gt = t0 + lt;
    const size_t db_row = (static_cast<size_t>(b) * total_T + gt) * ld_db;
    const float a_val = read_scalar(decay_beta_raw, db_row + h, db_is_f32);
    const float g = fmaxf(-expf(A_log[h]) * softplus_f32(a_val + dt_bias[h]), decay_lower_bound);
    const size_t g_idx = (static_cast<size_t>(b) * tc + lt) * H + h;
    g_out[g_idx] = emit_g_log ? g : expf(g);
    const size_t beta_base = g_idx * n_H;
    for (unsigned int m = 0u; m < n_H; ++m) {
      const float b_val = read_scalar(decay_beta_raw, db_row + H + h * n_H + m, db_is_f32);
      beta_out[beta_base + m] = sigmoid_f32(b_val);
    }
  }
}
)cuda"
R"cuda(
// ============================================================================
// 5b. Prefill Dispatch 2 (Fallback for n_H != 3 or decay_lower_bound > 0)
//     Grid: (H * 4, B, 1), Block: (128, 1, 1), 0 barriers, 0 SMEM
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_prefill_scan(
    const __half* __restrict__ q_hat,
    const __half* __restrict__ k_hat,
    const __half* __restrict__ v_act,
    const float* __restrict__ g_exp,
    const float* __restrict__ beta,
    const float* state_in,
    float* __restrict__ o_tmp,
    float* state_out,
    unsigned int B,
    unsigned int tc,
    unsigned int H,
    unsigned int n_H,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;
  const unsigned int row_base = v_split * 16u + warp * 4u;

  const size_t state_bh_base = (static_cast<size_t>(b) * H + h) * (kDv * kDk);
  float4 st[4];
  if (has_rec_in) {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const size_t off = state_bh_base + static_cast<size_t>(row_base + r) * kDk + lane * 4u;
      st[r] = *reinterpret_cast<const float4*>(state_in + off);
    }
  } else {
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
  }

  for (unsigned int lt = 0u; lt < tc; ++lt) {
    const size_t th = (static_cast<size_t>(b) * tc + lt) * H + h;
    const float decay = g_exp[th];
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      st[r].x *= decay;
      st[r].y *= decay;
      st[r].z *= decay;
      st[r].w *= decay;
    }

    const size_t k_th_base = th * n_H * kDk + lane * 4u;
    const size_t v_th_base = th * n_H * kDv + row_base;
    const size_t beta_base = th * n_H;
    for (unsigned int m = 0u; m < n_H; ++m) {
      const float beta_m = beta[beta_base + m];
      const float4 km = unpack_f16x4(
          *reinterpret_cast<const uint2*>(k_hat + k_th_base + m * kDk));
      const float4 vm = unpack_f16x4(
          *reinterpret_cast<const uint2*>(v_act + v_th_base + m * kDv));
      const float v_arr[4] = {vm.x, vm.y, vm.z, vm.w};
#pragma unroll
      for (unsigned int r = 0u; r < 4u; ++r) {
        const float kv_mem = warp_sum(dot4(st[r], km));
        const float delta = beta_m * (v_arr[r] - kv_mem);
        st[r].x += delta * km.x;
        st[r].y += delta * km.y;
        st[r].z += delta * km.z;
        st[r].w += delta * km.w;
      }
    }

    const float4 qm = unpack_f16x4(*reinterpret_cast<const uint2*>(q_hat + th * kDk + lane * 4u));
    const size_t o_base = th * kDv + row_base;
#pragma unroll
    for (unsigned int r = 0u; r < 4u; ++r) {
      const float o_val = warp_sum(dot4(st[r], qm));
      if (lane == 0u) {
        o_tmp[o_base + r] = o_val;
      }
    }
  }

#pragma unroll
  for (unsigned int r = 0u; r < 4u; ++r) {
    const size_t off = state_bh_base + static_cast<size_t>(row_base + r) * kDk + lane * 4u;
    *reinterpret_cast<float4*>(state_out + off) = st[r];
  }
}

// ============================================================================
// 5c. Prefill Dispatch 2 (Tensor Core m16n8k16 FP16 MMA): Chunked WY-Form Scan
//     BT = 16 tokens -> C = 48 Householder reflections (n_H == 3, decay_lb <= 0).
//     Grid: (H * 4, B, 1), Block: (128, 1, 1) -> 4 warps, 16 V-rows/CTA,
//     S[16, 32] per warp resident in 16 FP32 regs, <= 32 KiB SMEM (3 CTAs/SM).
// ============================================================================
namespace nc_gdp_wy {

struct AFrag { unsigned int x[4]; };
struct BFrag { unsigned int x[2]; };
struct Acc { float x[4]; };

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

template <int R, int COLS>
struct alignas(16) Tile16 {
  __half data[R * COLS];

  static __device__ __forceinline__ int index(int r, int c) {
    return 2 * swizzle_pair<COLS / 2>(r * (COLS / 2) + c / 2, r) + (c & 1);
  }

  __device__ __forceinline__ void store2_f2(int r, int c, float2 x) {
    *reinterpret_cast<__half2*>(data + index(r, c)) = __float22half2_rn(x);
  }

  __device__ __forceinline__ void store8(int r, int c, uint4 x) {
    *reinterpret_cast<uint4*>(data + index(r, c)) = x;
  }
};

template <int STRIDE, bool TRANS>
__device__ __forceinline__ AFrag load_a_packed(const unsigned int* base, int offset) {
  AFrag a = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = threadIdx.x & 31;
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
  (void)base; (void)offset;
#endif
  return a;
}

template <int STRIDE, bool TRANS>
__device__ __forceinline__ BFrag load_b_packed(const unsigned int* base, int offset) {
  BFrag b = {};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const int lane = threadIdx.x & 31;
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
  (void)base; (void)offset;
#endif
  return b;
}

template <bool TRANS, int R, int COLS>
__device__ __forceinline__ AFrag load_a(const Tile16<R, COLS>& m, int row, int col) {
  const auto* packed = reinterpret_cast<const unsigned int*>(m.data);
  const int offset = TRANS ? col * (COLS / 2) + row / 2 : row * (COLS / 2) + col / 2;
  return load_a_packed<COLS / 2, TRANS>(packed, offset);
}

template <bool TRANS, int R, int COLS>
__device__ __forceinline__ BFrag load_b(const Tile16<R, COLS>& m, int row, int col) {
  const auto* packed = reinterpret_cast<const unsigned int*>(m.data);
  const int offset = TRANS ? col * (COLS / 2) + row / 2 : row * (COLS / 2) + col / 2;
  return load_b_packed<COLS / 2, TRANS>(packed, offset);
}

__device__ __forceinline__ void mma_f16(Acc& c, const AFrag& a, const BFrag& b) {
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
__device__ __forceinline__ void product_f16(
    Acc& c, const Tile16<AR, AC>& a, const Tile16<BR, BC>& b, int row, int col) {
#pragma unroll
  for (int k = 0; k < K; k += 16) {
    const AFrag af = load_a<TA>(a, row, k);
    const BFrag bf = load_b<TB>(b, col, k);
    mma_f16(c, af, bf);
  }
}

struct alignas(128) SharedWy {
  Tile16<48, 128> K_sh;           // 12,288 B
  union {
    Tile16<16, 128> Q_sh;         //  4,096 B
    Tile16<48, 16> U_h;           //  1,536 B
  } qu;                           //  4,096 B
  union {
    Tile16<16, 128> S_h;          //  4,096 B
    Tile16<48, 16> U_suf_h;       //  1,536 B
  } su;                           //  4,096 B
  Tile16<16, 48> M_h;             //  1,536 B
  alignas(16) float A_packed[1128];  // 4,512 B
  alignas(16) float R_sh[48][20];    // 3,840 B (stride 20 -> 0 bank conflicts)
  alignas(16) float qs_sh[16][20];   // 1,280 B
  float g_raw[16];                //     64 B
  float exp_g[16];                //     64 B
  float inv_exp_g[16];            //     64 B
  float exp_suf[16];              //     64 B
  float beta_sh[48];              //    192 B
  float s_scale_w[4];             //     16 B
  float u_scale_w[4];             //     16 B
  float usuf_scale_w[4];          //     16 B
  float g_end;                    //      4 B
};
static_assert(sizeof(SharedWy) <= 32768, "SharedWy must fit in 32 KiB for 3 CTAs/SM");

__device__ __forceinline__ float inv_scale(float s) {
  return (s > 1e-30f) ? (1.0f / s) : 0.0f;
}

}  // namespace nc_gdp_wy
)cuda"
R"cuda(
extern "C" __global__ __launch_bounds__(128, 3) void nemochonk_gdp_prefill_wy_scan_tc(
    const __half* __restrict__ q_hat,
    const __half* __restrict__ k_hat,
    const __half* __restrict__ v_act,
    const float* __restrict__ g_log,
    const float* __restrict__ beta,
    const float* state_in,
    float* __restrict__ o_tmp,
    float* state_out,
    unsigned int B,
    unsigned int tc,
    unsigned int H,
    unsigned int flags) {
  using namespace nc_gdp;
  using namespace nc_gdp_wy;

  const unsigned int h = blockIdx.x >> 2u;
  const unsigned int v_split = blockIdx.x & 3u;
  const unsigned int b = blockIdx.y;
  if (h >= H || b >= B) return;

  const unsigned int tid = threadIdx.x;
  const unsigned int lane = tid & 31u;
  const unsigned int warp = tid >> 5u;
  const unsigned int dv_tg = v_split * 16u;
  const unsigned int k_warp = warp * 32u;
  const bool has_rec_in = ((flags >> 2u) & 1u) != 0u;

  // m16n8k16 accumulator coordinates per lane
  const unsigned int mr0 = lane >> 2u;        // 0..7
  const unsigned int mr1 = mr0 + 8u;          // 8..15
  const unsigned int nc0 = (lane & 3u) * 2u;  // 0, 2, 4, 6
  const unsigned int nc1 = nc0 + 1u;          // 1, 3, 5, 7

  __shared__ SharedWy sh;

  // Load exact FP32 state slice S[4][4] (16 V-rows x 32 K-cols = 16 floats/thread).
  const size_t state_bh_base = (static_cast<size_t>(b) * H + h) * (kDv * kDk);
  float S[4][4];
  if (has_rec_in) {
    const size_t row_base = state_bh_base + static_cast<size_t>(dv_tg) * kDk;
#pragma unroll
    for (unsigned int kb = 0u; kb < 4u; ++kb) {
      const unsigned int k_col = k_warp + kb * 8u + nc0;
      const float2 r0 = *reinterpret_cast<const float2*>(
          state_in + row_base + static_cast<size_t>(mr0) * kDk + k_col);
      const float2 r1 = *reinterpret_cast<const float2*>(
          state_in + row_base + static_cast<size_t>(mr1) * kDk + k_col);
      S[kb][0] = r0.x;
      S[kb][1] = r0.y;
      S[kb][2] = r1.x;
      S[kb][3] = r1.y;
    }
  } else {
#pragma unroll
    for (unsigned int kb = 0u; kb < 4u; ++kb) {
      S[kb][0] = 0.0f;
      S[kb][1] = 0.0f;
      S[kb][2] = 0.0f;
      S[kb][3] = 0.0f;
    }
  }

  const size_t th_b_base = static_cast<size_t>(b) * tc * H + h;

  auto wy_exp_diff = [&](unsigned int ti, unsigned int tj) -> float {
    if (ti == tj) return 1.0f;
    if (sh.g_end > -80.0f) {
      return sh.exp_g[ti] * sh.inv_exp_g[tj];
    }
    float acc = 0.0f;
    for (unsigned int u = tj + 1u; u <= ti; ++u) {
      acc += sh.g_raw[u];
    }
    return expf(acc);
  };

  for (unsigned int t0 = 0u; t0 < tc; t0 += 16u) {
    const unsigned int valid_t = min(16u, tc - t0);
    const unsigned int valid_c = valid_t * 3u;

    // 1. Cooperative coalesced uint4 loads of K_sh[48, 128] and Q_sh[16, 128].
    for (unsigned int idx = tid; idx < 768u; idx += 128u) {
      const unsigned int r = idx >> 4u;
      const unsigned int c8 = (idx & 15u) * 8u;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < valid_c) {
        const unsigned int lt = t0 + (r / 3u);
        const unsigned int m = r % 3u;
        const size_t off = ((th_b_base + static_cast<size_t>(lt) * H) * 3u + m) * kDk + c8;
        v = *reinterpret_cast<const uint4*>(k_hat + off);
      }
      sh.K_sh.store8(static_cast<int>(r), static_cast<int>(c8), v);
    }
    for (unsigned int idx = tid; idx < 256u; idx += 128u) {
      const unsigned int r = idx >> 4u;
      const unsigned int c8 = (idx & 15u) * 8u;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (r < valid_t) {
        const size_t off = (th_b_base + static_cast<size_t>(t0 + r) * H) * kDk + c8;
        v = *reinterpret_cast<const uint4*>(q_hat + off);
      }
      sh.qu.Q_sh.store8(static_cast<int>(r), static_cast<int>(c8), v);
    }

    // Prefix/suffix decay in warp 0 + beta_sh in threads 0..47.
    if (warp == 0u) {
      const float g_val =
          (lane < valid_t) ? g_log[th_b_base + static_cast<size_t>(t0 + lane) * H] : 0.0f;
      float gc = g_val;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const float prev = __shfl_up_sync(0xffffffffu, gc, off);
        if (lane >= static_cast<unsigned int>(off) && lane < 16u) gc += prev;
      }
      const float g_end = __shfl_sync(0xffffffffu, gc, static_cast<int>(valid_t - 1u));
      if (lane < 16u) {
        sh.g_raw[lane] = g_val;
        if (lane < valid_t) {
          sh.exp_g[lane] = expf(gc);
          sh.inv_exp_g[lane] = (g_end > -80.0f) ? expf(-gc) : 0.0f;
        } else {
          sh.exp_g[lane] = 0.0f;
          sh.inv_exp_g[lane] = 0.0f;
        }
      }
      if (lane == 0u) {
        sh.g_end = g_end;
      }
      if (g_end > -80.0f) {
        if (lane < 16u) {
          sh.exp_suf[lane] = (lane < valid_t) ? expf(g_end - gc) : 0.0f;
        }
      } else {
        __syncwarp();
        if (lane < 16u) {
          if (lane < valid_t) {
            float acc_s = 0.0f;
            for (unsigned int u = lane + 1u; u < valid_t; ++u) {
              acc_s += sh.g_raw[u];
            }
            sh.exp_suf[lane] = expf(acc_s);
          } else {
            sh.exp_suf[lane] = 0.0f;
          }
        }
      }
    }
    if (tid < 48u) {
      if (tid < valid_c) {
        const unsigned int lt = t0 + (tid / 3u);
        const unsigned int m = tid % 3u;
        sh.beta_sh[tid] = beta[(th_b_base + static_cast<size_t>(lt) * H) * 3u + m];
      } else {
        sh.beta_sh[tid] = 0.0f;
      }
    }

    // Per-warp max(|S|) -> block max(|S|).
    float s_loc = 0.0f;
#pragma unroll
    for (unsigned int kb = 0u; kb < 4u; ++kb) {
      s_loc = fmaxf(s_loc, fmaxf(fmaxf(fabsf(S[kb][0]), fabsf(S[kb][1])),
                                 fmaxf(fabsf(S[kb][2]), fabsf(S[kb][3]))));
    }
    s_loc = warp_max(s_loc);
    if (lane == 0u) {
      sh.s_scale_w[warp] = s_loc;
    }
    __syncthreads();

    // Quantize S[16, 128] into sh.su.S_h (all 4 warps in parallel).
    const float s_scale = fmaxf(fmaxf(sh.s_scale_w[0], sh.s_scale_w[1]),
                                fmaxf(sh.s_scale_w[2], sh.s_scale_w[3]));
    if (s_scale > 0.0f) {
      const float inv_s = inv_scale(s_scale);
#pragma unroll
      for (unsigned int kb = 0u; kb < 4u; ++kb) {
        const int k_col = static_cast<int>(k_warp + kb * 8u + nc0);
        sh.su.S_h.store2_f2(
            static_cast<int>(mr0), k_col, make_float2(S[kb][0] * inv_s, S[kb][1] * inv_s));
        sh.su.S_h.store2_f2(
            static_cast<int>(mr1), k_col, make_float2(S[kb][2] * inv_s, S[kb][3] * inv_s));
      }
    }
    __syncthreads();

    // 2. Phase 1 Tensor Core MMAs (ZERO cross-warp reductions, 1 barrier total!):
    // 2a. Strict lower triangle of A = beta * decay * (K @ K^T): 12 tiles -> 3/warp.
    constexpr unsigned char kLowerRb[12] = {0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2};
    constexpr unsigned char kLowerCb[12] = {0, 1, 0, 1, 2, 3, 0, 1, 2, 3, 4, 5};
#pragma unroll
    for (unsigned int i = 0u; i < 3u; ++i) {
      const unsigned int idx = warp * 3u + i;
      const unsigned int rb = kLowerRb[idx];
      const unsigned int cb = kLowerCb[idx];
      Acc c = {};
      product_f16<128, false, false>(c, sh.K_sh, sh.K_sh, static_cast<int>(rb * 16u), static_cast<int>(cb * 8u));
      const unsigned int r0 = rb * 16u + mr0;
      const unsigned int r1 = rb * 16u + mr1;
      const unsigned int c0 = cb * 8u + nc0;
      const unsigned int c1 = cb * 8u + nc1;
      if (r0 > 0u && r0 < valid_c) {
        const unsigned int off0 = (r0 * (r0 - 1u)) >> 1u;
        const float b0 = sh.beta_sh[r0];
        const unsigned int tr0 = r0 / 3u;
        if (c0 < r0) sh.A_packed[off0 + c0] = b0 * wy_exp_diff(tr0, c0 / 3u) * c.x[0];
        if (c1 < r0) sh.A_packed[off0 + c1] = b0 * wy_exp_diff(tr0, c1 / 3u) * c.x[1];
      }
      if (r1 > 0u && r1 < valid_c) {
        const unsigned int off1 = (r1 * (r1 - 1u)) >> 1u;
        const float b1 = sh.beta_sh[r1];
        const unsigned int tr1 = r1 / 3u;
        if (c0 < r1) sh.A_packed[off1 + c0] = b1 * wy_exp_diff(tr1, c0 / 3u) * c.x[2];
        if (c1 < r1) sh.A_packed[off1 + c1] = b1 * wy_exp_diff(tr1, c1 / 3u) * c.x[3];
      }
    }

    // 2b. M_intra = causal(decay * (Q @ K^T)) * 16.0 -> sh.M_h[16, 48] (6 tiles).
    for (unsigned int cb = warp; cb < 6u; cb += 4u) {
      Acc c = {};
      product_f16<128, false, false>(c, sh.qu.Q_sh, sh.K_sh, 0, static_cast<int>(cb * 8u));
      const unsigned int c0 = cb * 8u + nc0;
      const unsigned int c1 = cb * 8u + nc1;
      const unsigned int tc0 = c0 / 3u;
      const unsigned int tc1 = c1 / 3u;
      const float m00 = (mr0 < valid_t && c0 < valid_c && tc0 <= mr0)
          ? (wy_exp_diff(mr0, tc0) * c.x[0] * 16.0f) : 0.0f;
      const float m01 = (mr0 < valid_t && c1 < valid_c && tc1 <= mr0)
          ? (wy_exp_diff(mr0, tc1) * c.x[1] * 16.0f) : 0.0f;
      const float m10 = (mr1 < valid_t && c0 < valid_c && tc0 <= mr1)
          ? (wy_exp_diff(mr1, tc0) * c.x[2] * 16.0f) : 0.0f;
      const float m11 = (mr1 < valid_t && c1 < valid_c && tc1 <= mr1)
          ? (wy_exp_diff(mr1, tc1) * c.x[3] * 16.0f) : 0.0f;
      sh.M_h.store2_f2(static_cast<int>(mr0), static_cast<int>(c0), make_float2(m00, m01));
      sh.M_h.store2_f2(static_cast<int>(mr1), static_cast<int>(c0), make_float2(m10, m11));
    }

    // 2c. R_sh = beta * (V - exp_g * (K @ S^T)) -> sh.R_sh[48][20] (6 tiles, offset by warp^2).
    for (unsigned int t_id = (warp ^ 2u); t_id < 6u; t_id += 4u) {
      const unsigned int rb = t_id >> 1u;
      const unsigned int vb = t_id & 1u;
      Acc c = {};
      if (s_scale > 0.0f) {
        product_f16<128, false, false>(
            c, sh.K_sh, sh.su.S_h, static_cast<int>(rb * 16u), static_cast<int>(vb * 8u));
        c.x[0] *= s_scale;
        c.x[1] *= s_scale;
        c.x[2] *= s_scale;
        c.x[3] *= s_scale;
      }
      const unsigned int r0 = rb * 16u + mr0;
      const unsigned int r1 = rb * 16u + mr1;
      const unsigned int vc0 = vb * 8u + nc0;
      const unsigned int vc1 = vb * 8u + nc1;
      if (r0 < valid_c) {
        const unsigned int lt = t0 + (r0 / 3u);
        const unsigned int m = r0 % 3u;
        const size_t off = ((th_b_base + static_cast<size_t>(lt) * H) * 3u + m) * kDv + dv_tg + vc0;
        const __half2 vh = *reinterpret_cast<const __half2*>(v_act + off);
        const float bm = sh.beta_sh[r0];
        const float eg = sh.exp_g[r0 / 3u];
        sh.R_sh[r0][vc0] = bm * (__low2float(vh) - eg * c.x[0]);
        sh.R_sh[r0][vc1] = bm * (__high2float(vh) - eg * c.x[1]);
      } else {
        sh.R_sh[r0][vc0] = 0.0f;
        sh.R_sh[r0][vc1] = 0.0f;
      }
      if (r1 < valid_c) {
        const unsigned int lt = t0 + (r1 / 3u);
        const unsigned int m = r1 % 3u;
        const size_t off = ((th_b_base + static_cast<size_t>(lt) * H) * 3u + m) * kDv + dv_tg + vc0;
        const __half2 vh = *reinterpret_cast<const __half2*>(v_act + off);
        const float bm = sh.beta_sh[r1];
        const float eg = sh.exp_g[r1 / 3u];
        sh.R_sh[r1][vc0] = bm * (__low2float(vh) - eg * c.x[2]);
        sh.R_sh[r1][vc1] = bm * (__high2float(vh) - eg * c.x[3]);
      } else {
        sh.R_sh[r1][vc0] = 0.0f;
        sh.R_sh[r1][vc1] = 0.0f;
      }
    }

    // 2d. qs_sh = Q @ S^T [16, 16] (2 tiles on warps 2 & 3).
    if (warp >= 2u) {
      const unsigned int vb = warp - 2u;
      Acc c = {};
      if (s_scale > 0.0f) {
        product_f16<128, false, false>(
            c, sh.qu.Q_sh, sh.su.S_h, 0, static_cast<int>(vb * 8u));
        c.x[0] *= s_scale;
        c.x[1] *= s_scale;
        c.x[2] *= s_scale;
        c.x[3] *= s_scale;
      }
      const unsigned int vc0 = vb * 8u + nc0;
      const unsigned int vc1 = vb * 8u + nc1;
      sh.qs_sh[mr0][vc0] = c.x[0];
      sh.qs_sh[mr0][vc1] = c.x[1];
      sh.qs_sh[mr1][vc0] = c.x[2];
      sh.qs_sh[mr1][vc1] = c.x[3];
    }
    __syncthreads();
)cuda"
R"cuda(
    // 3. Phase 2: Register-resident exact FP32 48-step forward substitution (I + A) U = R.
    //    4 warps x 4 V-cols = all 16 V-cols, 8 j-lanes/col, ZERO barriers inside!
    {
      const unsigned int v_col = warp * 4u + (lane >> 3u);
      const unsigned int j_lane = lane & 7u;
      float r_reg[6];
#pragma unroll
      for (unsigned int k = 0u; k < 6u; ++k) {
        r_reg[k] = sh.R_sh[j_lane + k * 8u][v_col];
      }

      for (unsigned int i = 1u; i < min(8u, valid_c); ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = (j_lane < i) ? (sh.A_packed[row_off + j_lane] * r_reg[0]) : 0.0f;
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == i) r_reg[0] -= sum;
      }
      for (unsigned int i = 8u; i < min(16u, valid_c); ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        if (j_lane + 8u < i) sum = fmaf(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == (i - 8u)) r_reg[1] -= sum;
      }
      for (unsigned int i = 16u; i < min(24u, valid_c); ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fmaf(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        if (j_lane + 16u < i) sum = fmaf(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == (i - 16u)) r_reg[2] -= sum;
      }
      for (unsigned int i = 24u; i < min(32u, valid_c); ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fmaf(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        if (j_lane + 24u < i) sum = fmaf(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == (i - 24u)) r_reg[3] -= sum;
      }
      for (unsigned int i = 32u; i < min(40u, valid_c); ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fmaf(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        if (j_lane + 32u < i) sum = fmaf(sh.A_packed[row_off + j_lane + 32u], r_reg[4], sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == (i - 32u)) r_reg[4] -= sum;
      }
      for (unsigned int i = 40u; i < valid_c; ++i) {
        const unsigned int row_off = (i * (i - 1u)) >> 1u;
        float sum = sh.A_packed[row_off + j_lane] * r_reg[0];
        sum = fmaf(sh.A_packed[row_off + j_lane + 8u], r_reg[1], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 16u], r_reg[2], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 24u], r_reg[3], sum);
        sum = fmaf(sh.A_packed[row_off + j_lane + 32u], r_reg[4], sum);
        if (j_lane + 40u < i) sum = fmaf(sh.A_packed[row_off + j_lane + 40u], r_reg[5], sum);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2, 8);
        sum += __shfl_xor_sync(0xffffffffu, sum, 1, 8);
        if (j_lane == (i - 40u)) r_reg[5] -= sum;
      }

      float u_loc = 0.0f;
      float usuf_loc = 0.0f;
#pragma unroll
      for (unsigned int k = 0u; k < 6u; ++k) {
        const unsigned int r_idx = j_lane + k * 8u;
        sh.R_sh[r_idx][v_col] = r_reg[k];
        u_loc = fmaxf(u_loc, fabsf(r_reg[k]));
        const float es = (r_idx < valid_c) ? sh.exp_suf[r_idx / 3u] : 0.0f;
        usuf_loc = fmaxf(usuf_loc, fabsf(r_reg[k] * es));
      }
      u_loc = warp_max(u_loc);
      usuf_loc = warp_max(usuf_loc);
      if (lane == 0u) {
        sh.u_scale_w[warp] = u_loc;
        sh.usuf_scale_w[warp] = usuf_loc;
      }
    }
    __syncthreads();

    // 4a. Quantize U_h[48, 16] and U_suf_h[48, 16] into dead Q_sh / S_h union slots.
    const float v_scale = fmaxf(fmaxf(sh.u_scale_w[0], sh.u_scale_w[1]),
                                fmaxf(sh.u_scale_w[2], sh.u_scale_w[3]));
    const float vsuf_scale = fmaxf(fmaxf(sh.usuf_scale_w[0], sh.usuf_scale_w[1]),
                                   fmaxf(sh.usuf_scale_w[2], sh.usuf_scale_w[3]));
    const float inv_v = inv_scale(v_scale);
    const float inv_vsuf = inv_scale(vsuf_scale);
    for (unsigned int idx = tid; idx < 384u; idx += 128u) {
      const unsigned int r = idx >> 3u;
      const unsigned int c2 = (idx & 7u) * 2u;
      const float u0 = sh.R_sh[r][c2];
      const float u1 = sh.R_sh[r][c2 + 1u];
      sh.qu.U_h.store2_f2(static_cast<int>(r), static_cast<int>(c2), make_float2(u0 * inv_v, u1 * inv_v));
      const float es = (r < valid_c) ? sh.exp_suf[r / 3u] : 0.0f;
      sh.su.U_suf_h.store2_f2(
          static_cast<int>(r), static_cast<int>(c2),
          make_float2(u0 * es * inv_vsuf, u1 * es * inv_vsuf));
    }
    __syncthreads();

    // 4b. Output O[16, 16] = exp_g * qs_sh + M_h @ U_h (warps 0 & 1).
    if (warp < 2u) {
      const unsigned int vb = warp;
      Acc intra = {};
      if (v_scale > 0.0f) {
        product_f16<48, false, true>(intra, sh.M_h, sh.qu.U_h, 0, static_cast<int>(vb * 8u));
        const float sc = v_scale * 0.0625f;
        intra.x[0] *= sc;
        intra.x[1] *= sc;
        intra.x[2] *= sc;
        intra.x[3] *= sc;
      }
      const unsigned int vc0 = vb * 8u + nc0;
      const unsigned int vc1 = vb * 8u + nc1;
      if (mr0 < valid_t) {
        const float eg0 = sh.exp_g[mr0];
        const size_t ob0 = (th_b_base + static_cast<size_t>(t0 + mr0) * H) * kDv + dv_tg + vc0;
        *reinterpret_cast<float2*>(o_tmp + ob0) = make_float2(
            eg0 * sh.qs_sh[mr0][vc0] + intra.x[0],
            eg0 * sh.qs_sh[mr0][vc1] + intra.x[1]);
      }
      if (mr1 < valid_t) {
        const float eg1 = sh.exp_g[mr1];
        const size_t ob1 = (th_b_base + static_cast<size_t>(t0 + mr1) * H) * kDv + dv_tg + vc0;
        *reinterpret_cast<float2*>(o_tmp + ob1) = make_float2(
            eg1 * sh.qs_sh[mr1][vc0] + intra.x[2],
            eg1 * sh.qs_sh[mr1][vc1] + intra.x[3]);
      }
    }

    // 4c. State Update S[16, 32] = d_end * S + U_suf^T @ K (all 4 warps in parallel!).
    const float d_end = sh.exp_g[valid_t - 1u];
#pragma unroll
    for (unsigned int kb = 0u; kb < 4u; ++kb) {
      S[kb][0] *= d_end;
      S[kb][1] *= d_end;
      S[kb][2] *= d_end;
      S[kb][3] *= d_end;
    }
    if (vsuf_scale > 0.0f) {
#pragma unroll
      for (unsigned int kb = 0u; kb < 4u; ++kb) {
        Acc upd = {};
        product_f16<48, true, true>(
            upd, sh.su.U_suf_h, sh.K_sh, 0, static_cast<int>(k_warp + kb * 8u));
        S[kb][0] += upd.x[0] * vsuf_scale;
        S[kb][1] += upd.x[1] * vsuf_scale;
        S[kb][2] += upd.x[2] * vsuf_scale;
        S[kb][3] += upd.x[3] * vsuf_scale;
      }
    }

    if (t0 + 16u < tc) {
      __syncthreads();
    }
  }

  // Write final exact FP32 recurrent state S_out[b, h, dv_tg..dv_tg+15, k_warp..k_warp+31].
  const size_t row_base = state_bh_base + static_cast<size_t>(dv_tg) * kDk;
#pragma unroll
  for (unsigned int kb = 0u; kb < 4u; ++kb) {
    const unsigned int k_col = k_warp + kb * 8u + nc0;
    *reinterpret_cast<float2*>(state_out + row_base + static_cast<size_t>(mr0) * kDk + k_col) =
        make_float2(S[kb][0], S[kb][1]);
    *reinterpret_cast<float2*>(state_out + row_base + static_cast<size_t>(mr1) * kDk + k_col) =
        make_float2(S[kb][2], S[kb][3]);
  }
}

)cuda"
R"cuda(
// ============================================================================
// 5d. Shared Epilogue: Mamba2 Output Gate + Per-Head RMSNorm
//     Grid: (ceil(H * tc / 4), B, 1), Block: (128, 1, 1) -> 0 barriers, 0 SMEM
// ============================================================================
extern "C" __global__ __launch_bounds__(128) void nemochonk_gdp_prefill_gate_norm(
    const float* __restrict__ o_tmp,
    const nv_bfloat16* __restrict__ qkv_gate,
    const unsigned char* __restrict__ o_norm_w_raw,
    nv_bfloat16* __restrict__ out,
    unsigned int B,
    unsigned int tc,
    unsigned int t0,
    unsigned int total_T,
    unsigned int H,
    unsigned int C_conv,
    unsigned int ld_qkv,
    float norm_eps,
    unsigned int flags) {
  using namespace nc_gdp;
  const unsigned int b = blockIdx.y;
  const unsigned int lane = threadIdx.x & 31u;
  const unsigned int warp = threadIdx.x >> 5u;
  const unsigned int pair = blockIdx.x * 4u + warp;
  if (b >= B || pair >= H * tc) return;

  const unsigned int lt = pair / H;
  const unsigned int h = pair - lt * H;
  const unsigned int gt = t0 + lt;
  const bool norm_is_f32 = ((flags >> 5u) & 1u) != 0u;
  const bool norm_shared = ((flags >> 6u) & 1u) != 0u;

  const size_t th_chunk = (static_cast<size_t>(b) * tc + lt) * H + h;
  const size_t o_base = th_chunk * kDv;
  const size_t z_base =
      (static_cast<size_t>(b) * total_T + gt) * ld_qkv + C_conv + h * kDv;
  const size_t out_base =
      (static_cast<size_t>(b) * total_T + gt) * (H * kDv) + h * kDv;

  const float o0 = o_tmp[o_base + lane];
  const float o1 = o_tmp[o_base + lane + 32u];
  const float z0 = __bfloat162float(qkv_gate[z_base + lane]);
  const float z1 = __bfloat162float(qkv_gate[z_base + lane + 32u]);
  const float y0 = o0 * silu_f32(z0);
  const float y1 = o1 * silu_f32(z1);

  const float sq0 = warp_sum(y0 * y0);
  const float sq1 = warp_sum(y1 * y1);
  const float mean_sq = (sq0 + sq1) * (1.0f / static_cast<float>(kDv));
  const float inv_rms = 1.0f / sqrtf(mean_sq + norm_eps);

  const size_t w_base = norm_shared ? 0u : static_cast<size_t>(h * kDv);
  const float w0 = read_scalar(o_norm_w_raw, w_base + lane, norm_is_f32);
  const float w1 = read_scalar(o_norm_w_raw, w_base + lane + 32u, norm_is_f32);

  out[out_base + lane] = __float2bfloat16_rn(y0 * inv_rms * w0);
  out[out_base + lane + 32u] = __float2bfloat16_rn(y1 * inv_rms * w1);
}
)cuda"
