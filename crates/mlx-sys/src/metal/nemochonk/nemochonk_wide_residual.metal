// AOT Fused Wide-Residual kernels for Mistral 5 / NemoChonk.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Kernels:
//   1. `nemochonk_wide_read_norm`:
//        alpha[s] = sigmoid(read_logit[s]) (NO factor of 2!)
//        mix[t, d] = bfloat(sum_s float(cast_R(alpha[s])) * float(R[t, s, d]))
//        out[t, d] = bfloat(float(mix[t, d]) * rsqrt(mean(mix[t]^2) + eps) * float(norm_w[d]))
//   2. `nemochonk_wide_dual_read_norm`:
//        Single pass over R [T, S, D] emitting BOTH (out_a, out_b) for MoE blocks.
//   3. `nemochonk_wide_write`:
//        beta[s] = 2 * sigmoid(write_logit[s])
//        rho[s]  = 1 - max_forget * sigmoid(-retention_logit[s])
//        u[t, d] = float(u_a[t, d]) + (has_u_b ? float(u_b[t, d]) : 0.0f)
//        R_out[t, s, d] = cast_R(rho[s] * float(R[t, s, d]) + beta[s] * u[t, d])
//   4. `nemochonk_wide_write_read_norm`:
//        Single-pass fused wide_write + next wide_read_norm (ZERO re-read of R_out!).
//   5. `nemochonk_wide_write_dual_read_norm`:
//        Single-pass fused wide_write + next dual wide_read_norm (ZERO re-read of R_out!).

#include "nemochonk_abi.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kWideThreads = 256u;
constant constexpr uint kWideCacheCap = 32u;  // scalar: 32 * 256 = D <= 8192
constant constexpr uint kWideCacheCap4 = 8u;  // vec4:   8 * 4 * 256 = D <= 8192

inline float nc_wr_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

inline float nc_wr_load_scalar(const device uchar* ptr, ulong idx, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float*>(ptr)[idx];
  }
  return float(reinterpret_cast<const device bfloat*>(ptr)[idx]);
}

inline void nc_wr_store_scalar(device uchar* ptr, ulong idx, float v, bool is_f32) {
  if (is_f32) {
    reinterpret_cast<device float*>(ptr)[idx] = v;
  } else {
    reinterpret_cast<device bfloat*>(ptr)[idx] = bfloat(v);
  }
}

inline float4 nc_wr_load_vec4(const device uchar* ptr, ulong idx4, bool is_f32) {
  if (is_f32) {
    return reinterpret_cast<const device float4*>(ptr)[idx4];
  }
  return float4(reinterpret_cast<const device bfloat4*>(ptr)[idx4]);
}

inline void nc_wr_store_vec4(device uchar* ptr, ulong idx4, float4 v, bool is_f32) {
  if (is_f32) {
    reinterpret_cast<device float4*>(ptr)[idx4] = v;
  } else {
    reinterpret_cast<device bfloat4*>(ptr)[idx4] = bfloat4(v);
  }
}

inline float nc_wr_load_alpha_fallback(
    const device uchar* logit_raw,
    uint s,
    bool logit_is_f32,
    bool r_is_f32) {
  const float a = nc_wr_sigmoid_f32(nc_wr_load_scalar(logit_raw, ulong(s), logit_is_f32));
  return r_is_f32 ? a : float(bfloat(a));
}

} // namespace

// ============================================================================
// 1. nemochonk_wide_read_norm
//    Grid: (T, 1, 1), TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_wide_read_norm(
    const device uchar* R_raw [[buffer(0)]],
    const device uchar* read_logit_raw [[buffer(1)]],
    const device uchar* norm_w_raw [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant NemochonkWideReadNormParams& p [[buffer(4)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint S = p.S;
  const uint D = p.D;
  const bool r_is_f32 = (p.flags & 1u) != 0u;
  const bool logit_is_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const bool w_is_f32 = ((p.flags >> 2u) & 1u) != 0u;

  threadgroup float tg_alpha[64];
  threadgroup float tg_sq[8];

  for (uint s = tid; s < S && s < 64u; s += kWideThreads) {
    const float a = nc_wr_sigmoid_f32(nc_wr_load_scalar(read_logit_raw, ulong(s), logit_is_f32));
    tg_alpha[s] = r_is_f32 ? a : float(bfloat(a));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((D & 3u) == 0u) {
    const uint D4 = D >> 2u;
    const ulong r_t_base4 = ulong(t) * ulong(S) * ulong(D4);
    const ulong out_base4 = ulong(t) * ulong(D4);
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);

    bfloat4 mix_cache[kWideCacheCap4];
    float local_sq = 0.0f;
    uint c_idx = 0u;

    for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc = float4(0.0f);
      for (uint s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? tg_alpha[s]
            : nc_wr_load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const float4 rv = nc_wr_load_vec4(R_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
        acc += a * rv;
      }
      const bfloat4 m_bf = bfloat4(acc);
      const float4 m_f = float4(m_bf);
      local_sq += dot(m_f, m_f);
      if (single_pass) {
        mix_cache[c_idx++] = m_bf;
      }
    }

    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
      tg_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
#pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
      total_sq += tg_sq[g];
    }
    const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(D) + p.eps);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

    if (single_pass) {
      c_idx = 0u;
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        const float4 m_f = float4(mix_cache[c_idx++]);
        const float4 w = nc_wr_load_vec4(norm_w_raw, ulong(d4), w_is_f32);
        out4[out_base4 + ulong(d4)] = bfloat4(m_f * inv_rms * w);
      }
    } else {
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < S; ++s) {
          const float a = (s < 64u)
              ? tg_alpha[s]
              : nc_wr_load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
          const float4 rv =
              nc_wr_load_vec4(R_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
          acc += a * rv;
        }
        const float4 m_f = float4(bfloat4(acc));
        const float4 w = nc_wr_load_vec4(norm_w_raw, ulong(d4), w_is_f32);
        out4[out_base4 + ulong(d4)] = bfloat4(m_f * inv_rms * w);
      }
    }
    return;
  }

  const ulong r_t_base = ulong(t) * ulong(S) * ulong(D);
  const ulong out_base = ulong(t) * ulong(D);
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  bfloat mix_cache[kWideCacheCap];
  float local_sq = 0.0f;
  uint c_idx = 0u;

  for (uint d = tid; d < D; d += kWideThreads) {
    float acc = 0.0f;
    for (uint s = 0u; s < S; ++s) {
      const float a = (s < 64u)
          ? tg_alpha[s]
          : nc_wr_load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
      const float rv = nc_wr_load_scalar(R_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
      acc += a * rv;
    }
    const bfloat m_bf = bfloat(acc);
    const float m_f = float(m_bf);
    local_sq += m_f * m_f;
    if (single_pass) {
      mix_cache[c_idx++] = m_bf;
    }
  }

  const float sg_sq = simd_sum(local_sq);
  if (lane == 0u) {
    tg_sq[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq += tg_sq[g];
  }
  const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(D) + p.eps);

  if (single_pass) {
    c_idx = 0u;
    for (uint d = tid; d < D; d += kWideThreads) {
      const float m_f = float(mix_cache[c_idx++]);
      const float w = nc_wr_load_scalar(norm_w_raw, ulong(d), w_is_f32);
      out[out_base + ulong(d)] = bfloat(m_f * inv_rms * w);
    }
  } else {
    for (uint d = tid; d < D; d += kWideThreads) {
      float acc = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? tg_alpha[s]
            : nc_wr_load_alpha_fallback(read_logit_raw, s, logit_is_f32, r_is_f32);
        const float rv = nc_wr_load_scalar(R_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
        acc += a * rv;
      }
      const float m_f = float(bfloat(acc));
      const float w = nc_wr_load_scalar(norm_w_raw, ulong(d), w_is_f32);
      out[out_base + ulong(d)] = bfloat(m_f * inv_rms * w);
    }
  }
}

// ============================================================================
// 2. nemochonk_wide_dual_read_norm
//    Grid: (T, 1, 1), TG: (256, 1, 1)
//    Reads R [T, S, D] ONCE and emits BOTH (out_a, out_b).
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_wide_dual_read_norm(
    const device uchar* R_raw [[buffer(0)]],
    const device uchar* read_logit_a_raw [[buffer(1)]],
    const device uchar* norm_w_a_raw [[buffer(2)]],
    const device uchar* read_logit_b_raw [[buffer(3)]],
    const device uchar* norm_w_b_raw [[buffer(4)]],
    device bfloat* out_a [[buffer(5)]],
    device bfloat* out_b [[buffer(6)]],
    constant NemochonkWideReadNormParams& p [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint S = p.S;
  const uint D = p.D;
  const bool r_is_f32 = (p.flags & 1u) != 0u;
  const bool logit_a_is_f32 = ((p.flags >> 1u) & 1u) != 0u;
  const bool w_a_is_f32 = ((p.flags >> 2u) & 1u) != 0u;
  const bool logit_b_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool w_b_is_f32 = ((p.flags >> 4u) & 1u) != 0u;

  threadgroup float tg_alpha_a[64];
  threadgroup float tg_alpha_b[64];
  threadgroup float tg_sq_a[8];
  threadgroup float tg_sq_b[8];

  for (uint s = tid; s < S && s < 64u; s += kWideThreads) {
    const float aa =
        nc_wr_sigmoid_f32(nc_wr_load_scalar(read_logit_a_raw, ulong(s), logit_a_is_f32));
    const float ab =
        nc_wr_sigmoid_f32(nc_wr_load_scalar(read_logit_b_raw, ulong(s), logit_b_is_f32));
    tg_alpha_a[s] = r_is_f32 ? aa : float(bfloat(aa));
    tg_alpha_b[s] = r_is_f32 ? ab : float(bfloat(ab));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((D & 3u) == 0u) {
    const uint D4 = D >> 2u;
    const ulong r_t_base4 = ulong(t) * ulong(S) * ulong(D4);
    const ulong out_base4 = ulong(t) * ulong(D4);
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);

    bfloat4 cache_a[kWideCacheCap4];
    bfloat4 cache_b[kWideCacheCap4];
    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    uint c_idx = 0u;

    for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 acc_a = float4(0.0f);
      float4 acc_b = float4(0.0f);
      for (uint s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? tg_alpha_a[s]
            : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? tg_alpha_b[s]
            : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float4 rv =
            nc_wr_load_vec4(R_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
        acc_a += aa * rv;
        acc_b += ab * rv;
      }
      const bfloat4 ma_bf = bfloat4(acc_a);
      const bfloat4 mb_bf = bfloat4(acc_b);
      const float4 ma_f = float4(ma_bf);
      const float4 mb_f = float4(mb_bf);
      local_sq_a += dot(ma_f, ma_f);
      local_sq_b += dot(mb_f, mb_f);
      if (single_pass) {
        cache_a[c_idx] = ma_bf;
        cache_b[c_idx] = mb_bf;
        ++c_idx;
      }
    }

    const float sg_sq_a = simd_sum(local_sq_a);
    const float sg_sq_b = simd_sum(local_sq_b);
    if (lane == 0u) {
      tg_sq_a[sg] = sg_sq_a;
      tg_sq_b[sg] = sg_sq_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
      total_sq_a += tg_sq_a[g];
      total_sq_b += tg_sq_b[g];
    }
    const float inv_rms_a = 1.0f / metal::precise::sqrt(total_sq_a / float(D) + p.eps);
    const float inv_rms_b = 1.0f / metal::precise::sqrt(total_sq_b / float(D) + p.eps);
    device bfloat4* oa4 = reinterpret_cast<device bfloat4*>(out_a);
    device bfloat4* ob4 = reinterpret_cast<device bfloat4*>(out_b);

    if (single_pass) {
      c_idx = 0u;
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        const float4 ma_f = float4(cache_a[c_idx]);
        const float4 mb_f = float4(cache_b[c_idx]);
        ++c_idx;
        const float4 wa = nc_wr_load_vec4(norm_w_a_raw, ulong(d4), w_a_is_f32);
        const float4 wb = nc_wr_load_vec4(norm_w_b_raw, ulong(d4), w_b_is_f32);
        oa4[out_base4 + ulong(d4)] = bfloat4(ma_f * inv_rms_a * wa);
        ob4[out_base4 + ulong(d4)] = bfloat4(mb_f * inv_rms_b * wb);
      }
    } else {
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        float4 acc_a = float4(0.0f);
        float4 acc_b = float4(0.0f);
        for (uint s = 0u; s < S; ++s) {
          const float aa = (s < 64u)
              ? tg_alpha_a[s]
              : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
          const float ab = (s < 64u)
              ? tg_alpha_b[s]
              : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
          const float4 rv =
              nc_wr_load_vec4(R_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
          acc_a += aa * rv;
          acc_b += ab * rv;
        }
        const float4 ma_f = float4(bfloat4(acc_a));
        const float4 mb_f = float4(bfloat4(acc_b));
        const float4 wa = nc_wr_load_vec4(norm_w_a_raw, ulong(d4), w_a_is_f32);
        const float4 wb = nc_wr_load_vec4(norm_w_b_raw, ulong(d4), w_b_is_f32);
        oa4[out_base4 + ulong(d4)] = bfloat4(ma_f * inv_rms_a * wa);
        ob4[out_base4 + ulong(d4)] = bfloat4(mb_f * inv_rms_b * wb);
      }
    }
    return;
  }

  const ulong r_t_base = ulong(t) * ulong(S) * ulong(D);
  const ulong out_base = ulong(t) * ulong(D);
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  bfloat cache_a[kWideCacheCap];
  bfloat cache_b[kWideCacheCap];
  float local_sq_a = 0.0f;
  float local_sq_b = 0.0f;
  uint c_idx = 0u;

  for (uint d = tid; d < D; d += kWideThreads) {
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint s = 0u; s < S; ++s) {
      const float aa = (s < 64u)
          ? tg_alpha_a[s]
          : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
      const float ab = (s < 64u)
          ? tg_alpha_b[s]
          : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
      const float rv = nc_wr_load_scalar(R_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
      acc_a += aa * rv;
      acc_b += ab * rv;
    }
    const bfloat ma_bf = bfloat(acc_a);
    const bfloat mb_bf = bfloat(acc_b);
    const float ma_f = float(ma_bf);
    const float mb_f = float(mb_bf);
    local_sq_a += ma_f * ma_f;
    local_sq_b += mb_f * mb_f;
    if (single_pass) {
      cache_a[c_idx] = ma_bf;
      cache_b[c_idx] = mb_bf;
      ++c_idx;
    }
  }

  const float sg_sq_a = simd_sum(local_sq_a);
  const float sg_sq_b = simd_sum(local_sq_b);
  if (lane == 0u) {
    tg_sq_a[sg] = sg_sq_a;
    tg_sq_b[sg] = sg_sq_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq_a = 0.0f;
  float total_sq_b = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq_a += tg_sq_a[g];
    total_sq_b += tg_sq_b[g];
  }
  const float inv_rms_a = 1.0f / metal::precise::sqrt(total_sq_a / float(D) + p.eps);
  const float inv_rms_b = 1.0f / metal::precise::sqrt(total_sq_b / float(D) + p.eps);

  if (single_pass) {
    c_idx = 0u;
    for (uint d = tid; d < D; d += kWideThreads) {
      const float ma_f = float(cache_a[c_idx]);
      const float mb_f = float(cache_b[c_idx]);
      ++c_idx;
      const float wa = nc_wr_load_scalar(norm_w_a_raw, ulong(d), w_a_is_f32);
      const float wb = nc_wr_load_scalar(norm_w_b_raw, ulong(d), w_b_is_f32);
      out_a[out_base + ulong(d)] = bfloat(ma_f * inv_rms_a * wa);
      out_b[out_base + ulong(d)] = bfloat(mb_f * inv_rms_b * wb);
    }
  } else {
    for (uint d = tid; d < D; d += kWideThreads) {
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? tg_alpha_a[s]
            : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? tg_alpha_b[s]
            : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float rv = nc_wr_load_scalar(R_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
        acc_a += aa * rv;
        acc_b += ab * rv;
      }
      const float ma_f = float(bfloat(acc_a));
      const float mb_f = float(bfloat(acc_b));
      const float wa = nc_wr_load_scalar(norm_w_a_raw, ulong(d), w_a_is_f32);
      const float wb = nc_wr_load_scalar(norm_w_b_raw, ulong(d), w_b_is_f32);
      out_a[out_base + ulong(d)] = bfloat(ma_f * inv_rms_a * wa);
      out_b[out_base + ulong(d)] = bfloat(mb_f * inv_rms_b * wb);
    }
  }
}

// ============================================================================
// 3. nemochonk_wide_write
//    Grid: (ceil(D4 / 256), T, 1) when D % 4 == 0, else (ceil(D / 256), T, 1)
//    TG: (256, 1, 1)
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_wide_write(
    const device uchar* R_raw [[buffer(0)]],
    const device uchar* u_a_raw [[buffer(1)]],
    const device uchar* u_b_raw [[buffer(2)]],
    const device uchar* write_logit_raw [[buffer(3)]],
    const device uchar* retention_logit_raw [[buffer(4)]],
    device uchar* R_out_raw [[buffer(5)]],
    constant NemochonkWideWriteParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  const uint t = group.y;
  if (t >= p.T) {
    return;
  }
  const uint S = p.S;
  const uint D = p.D;
  const bool r_is_f32 = (p.flags & 1u) != 0u;
  const bool has_u_b = ((p.flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((p.flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((p.flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((p.flags >> 5u) & 1u) != 0u;

  threadgroup float tg_beta[64];
  threadgroup float tg_rho[64];
  for (uint s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32);
    const float rl = nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32);
    tg_beta[s] = 2.0f * nc_wr_sigmoid_f32(wl);
    tg_rho[s] = 1.0f - p.max_forget * nc_wr_sigmoid_f32(-rl);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((D & 3u) == 0u) {
    const uint D4 = D >> 2u;
    const uint d4 = group.x * kWideThreads + tid;
    if (d4 >= D4) {
      return;
    }
    const ulong u_idx4 = ulong(t) * ulong(D4) + ulong(d4);
    float4 u = nc_wr_load_vec4(u_a_raw, u_idx4, u_a_is_f32);
    if (has_u_b) {
      u += nc_wr_load_vec4(u_b_raw, u_idx4, u_b_is_f32);
    }
    const ulong r_t_base4 = ulong(t) * ulong(S) * ulong(D4) + ulong(d4);
    for (uint s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? tg_beta[s]
          : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? tg_rho[s]
          : (1.0f - p.max_forget *
                 nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
      const ulong r_idx4 = r_t_base4 + ulong(s) * ulong(D4);
      const float4 rv = nc_wr_load_vec4(R_raw, r_idx4, r_is_f32);
      nc_wr_store_vec4(R_out_raw, r_idx4, rho * rv + beta * u, r_is_f32);
    }
    return;
  }

  const uint d = group.x * kWideThreads + tid;
  if (d >= D) {
    return;
  }

  const ulong u_idx = ulong(t) * ulong(D) + ulong(d);
  float u = nc_wr_load_scalar(u_a_raw, u_idx, u_a_is_f32);
  if (has_u_b) {
    u += nc_wr_load_scalar(u_b_raw, u_idx, u_b_is_f32);
  }

  const ulong r_t_base = ulong(t) * ulong(S) * ulong(D) + ulong(d);
  for (uint s = 0u; s < S; ++s) {
    const float beta = (s < 64u)
        ? tg_beta[s]
        : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
    const float rho = (s < 64u)
        ? tg_rho[s]
        : (1.0f - p.max_forget *
               nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
    const ulong r_idx = r_t_base + ulong(s) * ulong(D);
    const float rv = nc_wr_load_scalar(R_raw, r_idx, r_is_f32);
    nc_wr_store_scalar(R_out_raw, r_idx, rho * rv + beta * u, r_is_f32);
  }
}

// ============================================================================
// 4. nemochonk_wide_write_read_norm
//    Grid: (T, 1, 1), TG: (256, 1, 1)
//    Single-pass: writes R_out[t, s, d] AND accumulates mix[t, d] in registers
//    with ZERO DRAM re-read of R_out, then RMSNorm -> x_next[t, d] BF16.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_wide_write_read_norm(
    const device uchar* R_raw [[buffer(0)]],
    const device uchar* u_a_raw [[buffer(1)]],
    const device uchar* u_b_raw [[buffer(2)]],
    const device uchar* write_logit_raw [[buffer(3)]],
    const device uchar* retention_logit_raw [[buffer(4)]],
    const device uchar* next_read_logit_raw [[buffer(5)]],
    const device uchar* next_norm_w_raw [[buffer(6)]],
    device uchar* R_out_raw [[buffer(7)]],
    device bfloat* x_next [[buffer(8)]],
    constant NemochonkWideWriteReadNormParams& p [[buffer(9)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint S = p.S;
  const uint D = p.D;
  const bool r_is_f32 = (p.flags & 1u) != 0u;
  const bool has_u_b = ((p.flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((p.flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((p.flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((p.flags >> 5u) & 1u) != 0u;
  const bool logit_a_is_f32 = ((p.flags >> 6u) & 1u) != 0u;
  const bool w_a_is_f32 = ((p.flags >> 7u) & 1u) != 0u;

  threadgroup float tg_beta[64];
  threadgroup float tg_rho[64];
  threadgroup float tg_alpha[64];
  threadgroup float tg_sq[8];

  for (uint s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32);
    const float rl = nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32);
    const float al = nc_wr_load_scalar(next_read_logit_raw, ulong(s), logit_a_is_f32);
    tg_beta[s] = 2.0f * nc_wr_sigmoid_f32(wl);
    tg_rho[s] = 1.0f - p.max_forget * nc_wr_sigmoid_f32(-rl);
    const float a = nc_wr_sigmoid_f32(al);
    tg_alpha[s] = r_is_f32 ? a : float(bfloat(a));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((D & 3u) == 0u) {
    const uint D4 = D >> 2u;
    const ulong r_t_base4 = ulong(t) * ulong(S) * ulong(D4);
    const ulong row_base4 = ulong(t) * ulong(D4);
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);

    bfloat4 mix_cache[kWideCacheCap4];
    float local_sq = 0.0f;
    uint c_idx = 0u;

    for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 u = nc_wr_load_vec4(u_a_raw, row_base4 + ulong(d4), u_a_is_f32);
      if (has_u_b) {
        u += nc_wr_load_vec4(u_b_raw, row_base4 + ulong(d4), u_b_is_f32);
      }
      float4 acc = float4(0.0f);
      for (uint s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? tg_beta[s]
            : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? tg_rho[s]
            : (1.0f - p.max_forget *
                   nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
        const float a = (s < 64u)
            ? tg_alpha[s]
            : nc_wr_load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const ulong r_idx4 = r_t_base4 + ulong(s) * ulong(D4) + ulong(d4);
        const float4 rv = nc_wr_load_vec4(R_raw, r_idx4, r_is_f32);
        const float4 r_new = rho * rv + beta * u;
        float4 r_eff;
        if (r_is_f32) {
          reinterpret_cast<device float4*>(R_out_raw)[r_idx4] = r_new;
          r_eff = r_new;
        } else {
          const bfloat4 r_bf = bfloat4(r_new);
          reinterpret_cast<device bfloat4*>(R_out_raw)[r_idx4] = r_bf;
          r_eff = float4(r_bf);
        }
        acc += a * r_eff;
      }
      const bfloat4 m_bf = bfloat4(acc);
      const float4 m_f = float4(m_bf);
      local_sq += dot(m_f, m_f);
      if (single_pass) {
        mix_cache[c_idx++] = m_bf;
      }
    }

    const float sg_sq = simd_sum(local_sq);
    if (lane == 0u) {
      tg_sq[sg] = sg_sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq = 0.0f;
#pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
      total_sq += tg_sq[g];
    }
    const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(D) + p.eps);
    device bfloat4* out4 = reinterpret_cast<device bfloat4*>(x_next);

    if (single_pass) {
      c_idx = 0u;
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        const float4 m_f = float4(mix_cache[c_idx++]);
        const float4 w = nc_wr_load_vec4(next_norm_w_raw, ulong(d4), w_a_is_f32);
        out4[row_base4 + ulong(d4)] = bfloat4(m_f * inv_rms * w);
      }
    } else {
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        float4 acc = float4(0.0f);
        for (uint s = 0u; s < S; ++s) {
          const float a = (s < 64u)
              ? tg_alpha[s]
              : nc_wr_load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
          const float4 rv =
              nc_wr_load_vec4(R_out_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
          acc += a * rv;
        }
        const float4 m_f = float4(bfloat4(acc));
        const float4 w = nc_wr_load_vec4(next_norm_w_raw, ulong(d4), w_a_is_f32);
        out4[row_base4 + ulong(d4)] = bfloat4(m_f * inv_rms * w);
      }
    }
    return;
  }

  const ulong r_t_base = ulong(t) * ulong(S) * ulong(D);
  const ulong row_base = ulong(t) * ulong(D);
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  bfloat mix_cache[kWideCacheCap];
  float local_sq = 0.0f;
  uint c_idx = 0u;

  for (uint d = tid; d < D; d += kWideThreads) {
    float u = nc_wr_load_scalar(u_a_raw, row_base + ulong(d), u_a_is_f32);
    if (has_u_b) {
      u += nc_wr_load_scalar(u_b_raw, row_base + ulong(d), u_b_is_f32);
    }
    float acc = 0.0f;
    for (uint s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? tg_beta[s]
          : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? tg_rho[s]
          : (1.0f - p.max_forget *
                 nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
      const float a = (s < 64u)
          ? tg_alpha[s]
          : nc_wr_load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
      const ulong r_idx = r_t_base + ulong(s) * ulong(D) + ulong(d);
      const float rv = nc_wr_load_scalar(R_raw, r_idx, r_is_f32);
      const float r_new = rho * rv + beta * u;
      float r_eff;
      if (r_is_f32) {
        reinterpret_cast<device float*>(R_out_raw)[r_idx] = r_new;
        r_eff = r_new;
      } else {
        const bfloat r_bf = bfloat(r_new);
        reinterpret_cast<device bfloat*>(R_out_raw)[r_idx] = r_bf;
        r_eff = float(r_bf);
      }
      acc += a * r_eff;
    }
    const bfloat m_bf = bfloat(acc);
    const float m_f = float(m_bf);
    local_sq += m_f * m_f;
    if (single_pass) {
      mix_cache[c_idx++] = m_bf;
    }
  }

  const float sg_sq = simd_sum(local_sq);
  if (lane == 0u) {
    tg_sq[sg] = sg_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq += tg_sq[g];
  }
  const float inv_rms = 1.0f / metal::precise::sqrt(total_sq / float(D) + p.eps);

  if (single_pass) {
    c_idx = 0u;
    for (uint d = tid; d < D; d += kWideThreads) {
      const float m_f = float(mix_cache[c_idx++]);
      const float w = nc_wr_load_scalar(next_norm_w_raw, ulong(d), w_a_is_f32);
      x_next[row_base + ulong(d)] = bfloat(m_f * inv_rms * w);
    }
  } else {
    for (uint d = tid; d < D; d += kWideThreads) {
      float acc = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        const float a = (s < 64u)
            ? tg_alpha[s]
            : nc_wr_load_alpha_fallback(next_read_logit_raw, s, logit_a_is_f32, r_is_f32);
        const float rv =
            nc_wr_load_scalar(R_out_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
        acc += a * rv;
      }
      const float m_f = float(bfloat(acc));
      const float w = nc_wr_load_scalar(next_norm_w_raw, ulong(d), w_a_is_f32);
      x_next[row_base + ulong(d)] = bfloat(m_f * inv_rms * w);
    }
  }
}

// ============================================================================
// 5. nemochonk_wide_write_dual_read_norm
//    Grid: (T, 1, 1), TG: (256, 1, 1)
//    Single-pass: writes R_out[t, s, d] AND emits BOTH (x_a, x_b) in BF16
//    with ZERO DRAM re-read of R_out.
// ============================================================================
[[kernel, max_total_threads_per_threadgroup(256)]] void nemochonk_wide_write_dual_read_norm(
    const device uchar* R_raw [[buffer(0)]],
    const device uchar* u_a_raw [[buffer(1)]],
    const device uchar* u_b_raw [[buffer(2)]],
    const device uchar* write_logit_raw [[buffer(3)]],
    const device uchar* retention_logit_raw [[buffer(4)]],
    const device uchar* read_logit_a_raw [[buffer(5)]],
    const device uchar* norm_w_a_raw [[buffer(6)]],
    const device uchar* read_logit_b_raw [[buffer(7)]],
    const device uchar* norm_w_b_raw [[buffer(8)]],
    device uchar* R_out_raw [[buffer(9)]],
    device bfloat* x_a [[buffer(10)]],
    device bfloat* x_b [[buffer(11)]],
    constant NemochonkWideWriteReadNormParams& p [[buffer(12)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (t >= p.T) {
    return;
  }
  const uint S = p.S;
  const uint D = p.D;
  const bool r_is_f32 = (p.flags & 1u) != 0u;
  const bool has_u_b = ((p.flags >> 1u) & 1u) != 0u;
  const bool u_a_is_f32 = ((p.flags >> 2u) & 1u) != 0u;
  const bool u_b_is_f32 = ((p.flags >> 3u) & 1u) != 0u;
  const bool wlogit_is_f32 = ((p.flags >> 4u) & 1u) != 0u;
  const bool rlogit_is_f32 = ((p.flags >> 5u) & 1u) != 0u;
  const bool logit_a_is_f32 = ((p.flags >> 6u) & 1u) != 0u;
  const bool w_a_is_f32 = ((p.flags >> 7u) & 1u) != 0u;
  const bool logit_b_is_f32 = ((p.flags >> 8u) & 1u) != 0u;
  const bool w_b_is_f32 = ((p.flags >> 9u) & 1u) != 0u;

  threadgroup float tg_beta[64];
  threadgroup float tg_rho[64];
  threadgroup float tg_alpha_a[64];
  threadgroup float tg_alpha_b[64];
  threadgroup float tg_sq_a[8];
  threadgroup float tg_sq_b[8];

  for (uint s = tid; s < S && s < 64u; s += kWideThreads) {
    const float wl = nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32);
    const float rl = nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32);
    const float aa =
        nc_wr_sigmoid_f32(nc_wr_load_scalar(read_logit_a_raw, ulong(s), logit_a_is_f32));
    const float ab =
        nc_wr_sigmoid_f32(nc_wr_load_scalar(read_logit_b_raw, ulong(s), logit_b_is_f32));
    tg_beta[s] = 2.0f * nc_wr_sigmoid_f32(wl);
    tg_rho[s] = 1.0f - p.max_forget * nc_wr_sigmoid_f32(-rl);
    tg_alpha_a[s] = r_is_f32 ? aa : float(bfloat(aa));
    tg_alpha_b[s] = r_is_f32 ? ab : float(bfloat(ab));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if ((D & 3u) == 0u) {
    const uint D4 = D >> 2u;
    const ulong r_t_base4 = ulong(t) * ulong(S) * ulong(D4);
    const ulong row_base4 = ulong(t) * ulong(D4);
    const bool single_pass = (D4 <= kWideThreads * kWideCacheCap4);

    bfloat4 cache_a[kWideCacheCap4];
    bfloat4 cache_b[kWideCacheCap4];
    float local_sq_a = 0.0f;
    float local_sq_b = 0.0f;
    uint c_idx = 0u;

    for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
      float4 u = nc_wr_load_vec4(u_a_raw, row_base4 + ulong(d4), u_a_is_f32);
      if (has_u_b) {
        u += nc_wr_load_vec4(u_b_raw, row_base4 + ulong(d4), u_b_is_f32);
      }
      float4 acc_a = float4(0.0f);
      float4 acc_b = float4(0.0f);
      for (uint s = 0u; s < S; ++s) {
        const float beta = (s < 64u)
            ? tg_beta[s]
            : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
        const float rho = (s < 64u)
            ? tg_rho[s]
            : (1.0f - p.max_forget *
                   nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
        const float aa = (s < 64u)
            ? tg_alpha_a[s]
            : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? tg_alpha_b[s]
            : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const ulong r_idx4 = r_t_base4 + ulong(s) * ulong(D4) + ulong(d4);
        const float4 rv = nc_wr_load_vec4(R_raw, r_idx4, r_is_f32);
        const float4 r_new = rho * rv + beta * u;
        float4 r_eff;
        if (r_is_f32) {
          reinterpret_cast<device float4*>(R_out_raw)[r_idx4] = r_new;
          r_eff = r_new;
        } else {
          const bfloat4 r_bf = bfloat4(r_new);
          reinterpret_cast<device bfloat4*>(R_out_raw)[r_idx4] = r_bf;
          r_eff = float4(r_bf);
        }
        acc_a += aa * r_eff;
        acc_b += ab * r_eff;
      }
      const bfloat4 ma_bf = bfloat4(acc_a);
      const bfloat4 mb_bf = bfloat4(acc_b);
      const float4 ma_f = float4(ma_bf);
      const float4 mb_f = float4(mb_bf);
      local_sq_a += dot(ma_f, ma_f);
      local_sq_b += dot(mb_f, mb_f);
      if (single_pass) {
        cache_a[c_idx] = ma_bf;
        cache_b[c_idx] = mb_bf;
        ++c_idx;
      }
    }

    const float sg_sq_a = simd_sum(local_sq_a);
    const float sg_sq_b = simd_sum(local_sq_b);
    if (lane == 0u) {
      tg_sq_a[sg] = sg_sq_a;
      tg_sq_b[sg] = sg_sq_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float total_sq_a = 0.0f;
    float total_sq_b = 0.0f;
#pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
      total_sq_a += tg_sq_a[g];
      total_sq_b += tg_sq_b[g];
    }
    const float inv_rms_a = 1.0f / metal::precise::sqrt(total_sq_a / float(D) + p.eps);
    const float inv_rms_b = 1.0f / metal::precise::sqrt(total_sq_b / float(D) + p.eps);
    device bfloat4* xa4 = reinterpret_cast<device bfloat4*>(x_a);
    device bfloat4* xb4 = reinterpret_cast<device bfloat4*>(x_b);

    if (single_pass) {
      c_idx = 0u;
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        const float4 ma_f = float4(cache_a[c_idx]);
        const float4 mb_f = float4(cache_b[c_idx]);
        ++c_idx;
        const float4 wa = nc_wr_load_vec4(norm_w_a_raw, ulong(d4), w_a_is_f32);
        const float4 wb = nc_wr_load_vec4(norm_w_b_raw, ulong(d4), w_b_is_f32);
        xa4[row_base4 + ulong(d4)] = bfloat4(ma_f * inv_rms_a * wa);
        xb4[row_base4 + ulong(d4)] = bfloat4(mb_f * inv_rms_b * wb);
      }
    } else {
      for (uint d4 = tid; d4 < D4; d4 += kWideThreads) {
        float4 acc_a = float4(0.0f);
        float4 acc_b = float4(0.0f);
        for (uint s = 0u; s < S; ++s) {
          const float aa = (s < 64u)
              ? tg_alpha_a[s]
              : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
          const float ab = (s < 64u)
              ? tg_alpha_b[s]
              : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
          const float4 rv =
              nc_wr_load_vec4(R_out_raw, r_t_base4 + ulong(s) * ulong(D4) + ulong(d4), r_is_f32);
          acc_a += aa * rv;
          acc_b += ab * rv;
        }
        const float4 ma_f = float4(bfloat4(acc_a));
        const float4 mb_f = float4(bfloat4(acc_b));
        const float4 wa = nc_wr_load_vec4(norm_w_a_raw, ulong(d4), w_a_is_f32);
        const float4 wb = nc_wr_load_vec4(norm_w_b_raw, ulong(d4), w_b_is_f32);
        xa4[row_base4 + ulong(d4)] = bfloat4(ma_f * inv_rms_a * wa);
        xb4[row_base4 + ulong(d4)] = bfloat4(mb_f * inv_rms_b * wb);
      }
    }
    return;
  }

  const ulong r_t_base = ulong(t) * ulong(S) * ulong(D);
  const ulong row_base = ulong(t) * ulong(D);
  const bool single_pass = (D <= kWideThreads * kWideCacheCap);

  bfloat cache_a[kWideCacheCap];
  bfloat cache_b[kWideCacheCap];
  float local_sq_a = 0.0f;
  float local_sq_b = 0.0f;
  uint c_idx = 0u;

  for (uint d = tid; d < D; d += kWideThreads) {
    float u = nc_wr_load_scalar(u_a_raw, row_base + ulong(d), u_a_is_f32);
    if (has_u_b) {
      u += nc_wr_load_scalar(u_b_raw, row_base + ulong(d), u_b_is_f32);
    }
    float acc_a = 0.0f;
    float acc_b = 0.0f;
    for (uint s = 0u; s < S; ++s) {
      const float beta = (s < 64u)
          ? tg_beta[s]
          : (2.0f * nc_wr_sigmoid_f32(nc_wr_load_scalar(write_logit_raw, ulong(s), wlogit_is_f32)));
      const float rho = (s < 64u)
          ? tg_rho[s]
          : (1.0f - p.max_forget *
                 nc_wr_sigmoid_f32(-nc_wr_load_scalar(retention_logit_raw, ulong(s), rlogit_is_f32)));
      const float aa = (s < 64u)
          ? tg_alpha_a[s]
          : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
      const float ab = (s < 64u)
          ? tg_alpha_b[s]
          : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
      const ulong r_idx = r_t_base + ulong(s) * ulong(D) + ulong(d);
      const float rv = nc_wr_load_scalar(R_raw, r_idx, r_is_f32);
      const float r_new = rho * rv + beta * u;
      float r_eff;
      if (r_is_f32) {
        reinterpret_cast<device float*>(R_out_raw)[r_idx] = r_new;
        r_eff = r_new;
      } else {
        const bfloat r_bf = bfloat(r_new);
        reinterpret_cast<device bfloat*>(R_out_raw)[r_idx] = r_bf;
        r_eff = float(r_bf);
      }
      acc_a += aa * r_eff;
      acc_b += ab * r_eff;
    }
    const bfloat ma_bf = bfloat(acc_a);
    const bfloat mb_bf = bfloat(acc_b);
    const float ma_f = float(ma_bf);
    const float mb_f = float(mb_bf);
    local_sq_a += ma_f * ma_f;
    local_sq_b += mb_f * mb_f;
    if (single_pass) {
      cache_a[c_idx] = ma_bf;
      cache_b[c_idx] = mb_bf;
      ++c_idx;
    }
  }

  const float sg_sq_a = simd_sum(local_sq_a);
  const float sg_sq_b = simd_sum(local_sq_b);
  if (lane == 0u) {
    tg_sq_a[sg] = sg_sq_a;
    tg_sq_b[sg] = sg_sq_b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float total_sq_a = 0.0f;
  float total_sq_b = 0.0f;
#pragma unroll
  for (uint g = 0u; g < 8u; ++g) {
    total_sq_a += tg_sq_a[g];
    total_sq_b += tg_sq_b[g];
  }
  const float inv_rms_a = 1.0f / metal::precise::sqrt(total_sq_a / float(D) + p.eps);
  const float inv_rms_b = 1.0f / metal::precise::sqrt(total_sq_b / float(D) + p.eps);

  if (single_pass) {
    c_idx = 0u;
    for (uint d = tid; d < D; d += kWideThreads) {
      const float ma_f = float(cache_a[c_idx]);
      const float mb_f = float(cache_b[c_idx]);
      ++c_idx;
      const float wa = nc_wr_load_scalar(norm_w_a_raw, ulong(d), w_a_is_f32);
      const float wb = nc_wr_load_scalar(norm_w_b_raw, ulong(d), w_b_is_f32);
      x_a[row_base + ulong(d)] = bfloat(ma_f * inv_rms_a * wa);
      x_b[row_base + ulong(d)] = bfloat(mb_f * inv_rms_b * wb);
    }
  } else {
    for (uint d = tid; d < D; d += kWideThreads) {
      float acc_a = 0.0f;
      float acc_b = 0.0f;
      for (uint s = 0u; s < S; ++s) {
        const float aa = (s < 64u)
            ? tg_alpha_a[s]
            : nc_wr_load_alpha_fallback(read_logit_a_raw, s, logit_a_is_f32, r_is_f32);
        const float ab = (s < 64u)
            ? tg_alpha_b[s]
            : nc_wr_load_alpha_fallback(read_logit_b_raw, s, logit_b_is_f32, r_is_f32);
        const float rv =
            nc_wr_load_scalar(R_out_raw, r_t_base + ulong(s) * ulong(D) + ulong(d), r_is_f32);
        acc_a += aa * rv;
        acc_b += ab * rv;
      }
      const float ma_f = float(bfloat(acc_a));
      const float mb_f = float(bfloat(acc_b));
      const float wa = nc_wr_load_scalar(norm_w_a_raw, ulong(d), w_a_is_f32);
      const float wb = nc_wr_load_scalar(norm_w_b_raw, ulong(d), w_b_is_f32);
      x_a[row_base + ulong(d)] = bfloat(ma_f * inv_rms_a * wa);
      x_b[row_base + ulong(d)] = bfloat(mb_f * inv_rms_b * wb);
    }
  }
}
