// AOT Fused Metal Kernels for Cohere Transcribe 2.0 (cohere_asr_v2)
// Compiled into `paged_attn.metallib` with `-x metal -fno-fast-math -mmacosx-version-min=<target>` (0 JIT).
//
// All entry points are prefixed with `cohere_asr_` to stay disjoint from every
// other metallib kernel family.
//
// Kernels:
//   A. `cohere_asr_add_scaled_bias_rmsnorm_{vec4,scalar}_{bf16,f16,f32}`:
//      Register-cached, 1-barrier residual add + optional bias + optional scale + RMSNorm.
//   B. `cohere_asr_stacked_gate_bias_{vec4,scalar}_{bf16,f16,f32}`:
//      Vectorized optional bias + stacked SwiGLU or PyTorch-order GLU.
//   C. `cohere_asr_glu_dwconv1d_bias_silu_{bf16,f16,f32}` &
//      `cohere_asr_dwconv1d_bias_silu_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem 1-SIMD-group fused GLU + K=9 pad=4 depthwise Conv1d + bias + SiLU.
//   D. `cohere_asr_qk_norm_rope_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem 1-SIMD-group per-head QK RMSNorm + non-traditional RoPE
//      with zero-copy strided Q/K reads and once-per-pair trig.
//   E. Subsampler & Cross-KV fusions:
//      - `cohere_asr_bias_silu_{bf16,f16,f32}`: vectorized T4 silu(x + bias)
//      - `cohere_asr_bias_silu_nchw_flat_{bf16,f16,f32}`: fused conv6 silu(x + bias) + NHWC->NCHW flatten
//      - `cohere_asr_split_cross_kv_norm_{bf16,f16,f32}`: fused stacked cross-KV split + K RMSNorm -> contiguous [B,H,T,D]
//   F. Audio Frontend:
//      - `cohere_asr_dither_preemph_pad_f32`: fused SplitMix64 Box-Muller dither + pre-emphasis + symmetric zero-pad.

#pragma clang fp reassociate(off)

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// Parameter ABIs (must match mlx_cohere_asr_metal.cpp static_asserts)
// ============================================================================

struct CohereAsrAddScaledBiasRmsNormParams {
  ulong rows;
  uint  axis;
  float eps;
  float res_scale;
  uint  has_bias;
  uint  has_scale;
  uint  _pad0;
};

struct CohereAsrStackedGateBiasParams {
  ulong rows;
  uint  inter;
  uint  has_bias;
  uint  is_swiglu;
  uint  _pad0;
};

struct CohereAsrDwConv1dParams {
  uint B;
  uint T;
  uint C;
  uint has_pw1_bias;
};

struct CohereAsrQkNormRopeParams {
  long  q_strides[3];
  long  k_strides[3];
  uint  B;
  uint  T;
  uint  HQ;
  uint  HK;
  uint  D;
  uint  rot;
  float eps;
  float log2_base;
  float scale;
  uint  _pad0;
};

struct CohereAsrBiasSiluParams {
  ulong rows;
  uint  C;
  uint  _pad0;
};

struct CohereAsrBiasSiluNchwFlatParams {
  ulong total_bt;
  uint  F;
  uint  C;
};

struct CohereAsrSplitCrossKvNormParams {
  uint  B;
  uint  T;
  uint  N_dec;
  uint  H;
  uint  D;
  float eps;
};

struct CohereAsrDitherPreemphPadParams {
  ulong base_seed;
  uint  n;
  uint  pad;
  float dither;
  float preemph;
};

// ============================================================================
// Helpers
// ============================================================================

inline float cohere_precise_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  const float inv = 1.0f / (1.0f + e);
  return (x < 0.0f) ? (e * inv) : inv;
}

inline float4 cohere_precise_sigmoid4(float4 x) {
  const float4 e = metal::precise::exp(-metal::abs(x));
  const float4 inv = 1.0f / (1.0f + e);
  return select(inv, e * inv, x < 0.0f);
}

// ============================================================================
// A. Register-Cached Residual Add + Optional Bias + Optional Scale + RMSNorm
// ============================================================================

template <typename T, typename T4>
kernel void cohere_asr_add_scaled_bias_rmsnorm_vec4_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    const device T* w [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* norm_out [[buffer(5)]],
    constant CohereAsrAddScaledBiasRmsNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  const uint axis4 = p.axis >> 2u;
  const bool active = lid < axis4;
  const bool has_bias = (p.has_bias != 0u);
  const bool has_scale = (p.has_scale != 0u);

  const device T4* x4 = reinterpret_cast<const device T4*>(x);
  const device T4* delta4 = reinterpret_cast<const device T4*>(delta);
  const device T4* bias4 = reinterpret_cast<const device T4*>(bias);
  const device T4* w4 = reinterpret_cast<const device T4*>(w);
  device T4* h4_out = reinterpret_cast<device T4*>(h_out);
  device T4* norm4_out = reinterpret_cast<device T4*>(norm_out);

  // Prefetch read-only norm weights and optional bias BEFORE the reduction barrier.
  const T4 w4_t = active ? w4[lid] : T4(T(0));
  const float4 bf = (active && has_bias) ? float4(bias4[lid]) : float4(0.0f);

  threadgroup float sg_sums[32];

  for (ulong row = ulong(tgid); row < p.rows; row += ulong(tpg)) {
    const ulong row_base = row * ulong(axis4);
    float4 hr = float4(0.0f);
    float acc = 0.0f;
    if (active) {
      float4 dv = float4(delta4[row_base + lid]);
      if (has_bias) {
        dv = float4(T4(dv + bf));
      }
      if (has_scale) {
        dv = float4(T4(dv * p.res_scale));
      }
      const T4 h_t = T4(float4(x4[row_base + lid]) + dv);
      h4_out[row_base + lid] = h_t;
      hr = float4(h_t);
      const float4 sq = hr * hr;
      acc = ((sq.x + sq.y) + sq.z) + sq.w;
    }

    acc = simd_sum(acc);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums[sgid] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc = simd_sum(lane < num_sgs ? sg_sums[lane] : 0.0f);
    }

    const float inv = metal::precise::rsqrt(acc / float(p.axis) + p.eps);
    if (active) {
      norm4_out[row_base + lid] = T4(T4(hr * inv) * w4_t);
    }
    if (num_sgs > 1u && row + ulong(tpg) < p.rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template <typename T>
kernel void cohere_asr_add_scaled_bias_rmsnorm_scalar_impl(
    const device T* x [[buffer(0)]],
    const device T* delta [[buffer(1)]],
    const device T* bias [[buffer(2)]],
    const device T* w [[buffer(3)]],
    device T* h_out [[buffer(4)]],
    device T* norm_out [[buffer(5)]],
    constant CohereAsrAddScaledBiasRmsNormParams& p [[buffer(6)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tpg [[threadgroups_per_grid]],
    uint lid [[thread_position_in_threadgroup]],
    uint lsize [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint num_sgs [[simdgroups_per_threadgroup]]) {
  const bool has_bias = (p.has_bias != 0u);
  const bool has_scale = (p.has_scale != 0u);

  threadgroup float sg_sums[32];

  for (ulong row = ulong(tgid); row < p.rows; row += ulong(tpg)) {
    const ulong row_base = row * ulong(p.axis);
    float acc = 0.0f;
    for (uint c = lid; c < p.axis; c += lsize) {
      float dv = float(delta[row_base + c]);
      if (has_bias) {
        dv = float(T(dv + float(bias[c])));
      }
      if (has_scale) {
        dv = float(T(dv * p.res_scale));
      }
      const T h_t = T(float(x[row_base + c]) + dv);
      h_out[row_base + c] = h_t;
      const float hr = float(h_t);
      acc += hr * hr;
    }

    acc = simd_sum(acc);
    if (num_sgs > 1u) {
      if (lane == 0u) {
        sg_sums[sgid] = acc;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      acc = simd_sum(lane < num_sgs ? sg_sums[lane] : 0.0f);
    }

    const float inv = metal::precise::rsqrt(acc / float(p.axis) + p.eps);
    for (uint c = lid; c < p.axis; c += lsize) {
      norm_out[row_base + c] = T(T(float(h_out[row_base + c]) * inv) * w[c]);
    }
    if (num_sgs > 1u && row + ulong(tpg) < p.rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_vec4_bf16")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_vec4_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint);

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_vec4_f16")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_vec4_impl<half, half4>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint);

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_vec4_f32")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_vec4_impl<float, float4>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint);

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_scalar_bf16")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_scalar_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, device bfloat*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint, uint);

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_scalar_f16")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_scalar_impl<half>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, device half*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint, uint);

template [[host_name("cohere_asr_add_scaled_bias_rmsnorm_scalar_f32")]]
kernel void cohere_asr_add_scaled_bias_rmsnorm_scalar_impl<float>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, device float*,
    constant CohereAsrAddScaledBiasRmsNormParams&,
    uint, uint, uint, uint, uint, uint, uint);

// ============================================================================
// B. Vectorized Stacked SwiGLU / PyTorch GLU + Optional Bias
// ============================================================================

template <typename T, typename T4>
kernel void cohere_asr_stacked_gate_bias_vec4_impl(
    const device T* stacked [[buffer(0)]],
    const device T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant CohereAsrStackedGateBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint inter4 = p.inter >> 2u;
  const uint c4 = gid.x;
  if (c4 >= inter4) {
    return;
  }
  const ulong stride_out4 = ulong(inter4);
  const ulong stride_in4 = stride_out4 * 2ul;
  const bool has_bias = (p.has_bias != 0u);
  const bool is_swiglu = (p.is_swiglu != 0u);

  const device T4* in4 = reinterpret_cast<const device T4*>(stacked);
  const device T4* bias4 = reinterpret_cast<const device T4*>(bias);
  device T4* out4 = reinterpret_cast<device T4*>(out);

  const float4 ba = has_bias ? float4(bias4[c4]) : float4(0.0f);
  const float4 bb = has_bias ? float4(bias4[c4 + inter4]) : float4(0.0f);

  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong in_base = r * stride_in4 + ulong(c4);
    const ulong out_idx = r * stride_out4 + ulong(c4);

    float4 a = float4(in4[in_base]);
    float4 b = float4(in4[in_base + stride_out4]);
    if (has_bias) {
      a = float4(T4(a + ba));
      b = float4(T4(b + bb));
    }
    if (is_swiglu) {
      const float4 sig_a = cohere_precise_sigmoid4(a);
      out4[out_idx] = T4((a * sig_a) * b);
    } else {
      const float4 sig_b = cohere_precise_sigmoid4(b);
      out4[out_idx] = T4(a * sig_b);
    }
  }
}

template <typename T>
kernel void cohere_asr_stacked_gate_bias_scalar_impl(
    const device T* stacked [[buffer(0)]],
    const device T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant CohereAsrStackedGateBiasParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint c = gid.x;
  if (c >= p.inter) {
    return;
  }
  const ulong stride_out = ulong(p.inter);
  const ulong stride_in = stride_out * 2ul;
  const bool has_bias = (p.has_bias != 0u);
  const bool is_swiglu = (p.is_swiglu != 0u);

  const float ba = has_bias ? float(bias[c]) : 0.0f;
  const float bb = has_bias ? float(bias[c + p.inter]) : 0.0f;

  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong in_base = r * stride_in + ulong(c);
    const ulong out_idx = r * stride_out + ulong(c);

    float a = float(stacked[in_base]);
    float b = float(stacked[in_base + stride_out]);
    if (has_bias) {
      a = float(T(a + ba));
      b = float(T(b + bb));
    }
    if (is_swiglu) {
      const float sig_a = cohere_precise_sigmoid(a);
      out[out_idx] = T((a * sig_a) * b);
    } else {
      const float sig_b = cohere_precise_sigmoid(b);
      out[out_idx] = T(a * sig_b);
    }
  }
}

template [[host_name("cohere_asr_stacked_gate_bias_vec4_bf16")]]
kernel void cohere_asr_stacked_gate_bias_vec4_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

template [[host_name("cohere_asr_stacked_gate_bias_vec4_f16")]]
kernel void cohere_asr_stacked_gate_bias_vec4_impl<half, half4>(
    const device half*, const device half*, device half*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

template [[host_name("cohere_asr_stacked_gate_bias_vec4_f32")]]
kernel void cohere_asr_stacked_gate_bias_vec4_impl<float, float4>(
    const device float*, const device float*, device float*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

template [[host_name("cohere_asr_stacked_gate_bias_scalar_bf16")]]
kernel void cohere_asr_stacked_gate_bias_scalar_impl<bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

template [[host_name("cohere_asr_stacked_gate_bias_scalar_f16")]]
kernel void cohere_asr_stacked_gate_bias_scalar_impl<half>(
    const device half*, const device half*, device half*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

template [[host_name("cohere_asr_stacked_gate_bias_scalar_f32")]]
kernel void cohere_asr_stacked_gate_bias_scalar_impl<float>(
    const device float*, const device float*, device float*,
    constant CohereAsrStackedGateBiasParams&, uint2, uint2);

// ============================================================================
// C. Fused GLU + K=9 pad=4 Depthwise Conv1d + Bias + SiLU (and Standalone)
//    TG = (32, 1, 1): 1 SIMD group, 0 TG memory, 0 barriers, T_TILE = 8.
// ============================================================================

template <typename T, typename T4, bool FUSED_GLU>
inline T4 cohere_dwconv_load_frame(
    const device T4* in4,
    uint b,
    int t,
    uint T_len,
    uint C4,
    uint c4,
    bool has_pw1_bias,
    float4 ba,
    float4 bb) {
  if (t < 0 || t >= int(T_len)) {
    return T4(T(0));
  }
  if (FUSED_GLU) {
    const ulong in_base =
        (ulong(b) * ulong(T_len) + ulong(t)) * (ulong(C4) * 2ul) + ulong(c4);
    float4 a = float4(in4[in_base]);
    float4 bv = float4(in4[in_base + ulong(C4)]);
    if (has_pw1_bias) {
      a = float4(T4(a + ba));
      bv = float4(T4(bv + bb));
    }
    return T4(a * cohere_precise_sigmoid4(bv));
  }
  const ulong in_base = (ulong(b) * ulong(T_len) + ulong(t)) * ulong(C4) + ulong(c4);
  return in4[in_base];
}

template <typename T, typename T4, bool FUSED_GLU>
kernel void cohere_asr_dwconv1d_bias_silu_impl(
    const device T* in_ptr [[buffer(0)]],
    const device T* pw1_bias [[buffer(1)]],
    const device T* dw_weight_kc [[buffer(2)]],
    const device T* dw_bias [[buffer(3)]],
    device T* out_ptr [[buffer(4)]],
    constant CohereAsrDwConv1dParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]]) {
  const uint C4 = p.C >> 2u;
  const uint c4 = tgid.x * 32u + lid;
  if (c4 >= C4) {
    return;
  }
  const uint b = tgid.z;
  const int t_start = int(tgid.y * 8u);
  if (b >= p.B || t_start >= int(p.T)) {
    return;
  }

  const device T4* in4 = reinterpret_cast<const device T4*>(in_ptr);
  const device T4* w4 = reinterpret_cast<const device T4*>(dw_weight_kc);
  const device T4* db4 = reinterpret_cast<const device T4*>(dw_bias);
  device T4* out4 = reinterpret_cast<device T4*>(out_ptr);

  // Explicit scalar T4 registers (zero stack alloca!).
  const ulong uC4 = ulong(C4);
  const ulong uc4 = ulong(c4);
  const T4 w0 = w4[0ul * uC4 + uc4];
  const T4 w1 = w4[1ul * uC4 + uc4];
  const T4 w2 = w4[2ul * uC4 + uc4];
  const T4 w3 = w4[3ul * uC4 + uc4];
  const T4 w4k = w4[4ul * uC4 + uc4];
  const T4 w5 = w4[5ul * uC4 + uc4];
  const T4 w6 = w4[6ul * uC4 + uc4];
  const T4 w7 = w4[7ul * uC4 + uc4];
  const T4 w8 = w4[8ul * uC4 + uc4];
  const float4 db = float4(db4[c4]);

  const bool has_pw1_bias = FUSED_GLU && (p.has_pw1_bias != 0u);
  float4 ba = float4(0.0f);
  float4 bb = float4(0.0f);
  if (has_pw1_bias) {
    const device T4* pb4 = reinterpret_cast<const device T4*>(pw1_bias);
    ba = float4(pb4[c4]);
    bb = float4(pb4[c4 + C4]);
  }

  // Pre-fill 8 frames [t_start - 4 .. t_start + 3] in explicit T4 registers.
  T4 f0 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start - 4, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f1 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start - 3, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f2 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start - 2, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f3 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start - 1, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f4 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start + 0, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f5 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start + 1, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f6 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start + 2, p.T, C4, c4, has_pw1_bias, ba, bb);
  T4 f7 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(in4, b, t_start + 3, p.T, C4, c4, has_pw1_bias, ba, bb);

  const int t_end = min(t_start + 8, int(p.T));
  const ulong b_base = ulong(b) * ulong(p.T);
  for (int t = t_start; t < t_end; ++t) {
    const T4 f8 = cohere_dwconv_load_frame<T, T4, FUSED_GLU>(
        in4, b, t + 4, p.T, C4, c4, has_pw1_bias, ba, bb);

    float4 acc = float4(f0) * float4(w0);
    acc += float4(f1) * float4(w1);
    acc += float4(f2) * float4(w2);
    acc += float4(f3) * float4(w3);
    acc += float4(f4) * float4(w4k);
    acc += float4(f5) * float4(w5);
    acc += float4(f6) * float4(w6);
    acc += float4(f7) * float4(w7);
    acc += float4(f8) * float4(w8);

    const float4 v = acc + db;
    const float4 y = v * cohere_precise_sigmoid4(v);
    out4[(b_base + ulong(t)) * uC4 + uc4] = T4(y);

    f0 = f1;
    f1 = f2;
    f2 = f3;
    f3 = f4;
    f4 = f5;
    f5 = f6;
    f6 = f7;
    f7 = f8;
  }
}

template [[host_name("cohere_asr_glu_dwconv1d_bias_silu_bf16")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<bfloat, bfloat4, true>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

template [[host_name("cohere_asr_glu_dwconv1d_bias_silu_f16")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<half, half4, true>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

template [[host_name("cohere_asr_glu_dwconv1d_bias_silu_f32")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<float, float4, true>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

template [[host_name("cohere_asr_dwconv1d_bias_silu_bf16")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<bfloat, bfloat4, false>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, device bfloat*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

template [[host_name("cohere_asr_dwconv1d_bias_silu_f16")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<half, half4, false>(
    const device half*, const device half*, const device half*,
    const device half*, device half*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

template [[host_name("cohere_asr_dwconv1d_bias_silu_f32")]]
kernel void cohere_asr_dwconv1d_bias_silu_impl<float, float4, false>(
    const device float*, const device float*, const device float*,
    const device float*, device float*, constant CohereAsrDwConv1dParams&,
    uint3, uint);

// ============================================================================
// D. AOT 0-Barrier Per-Head QK RMSNorm + Non-Traditional RoPE
//    Grid: (HQ + HK, T, B), TG: (32, 1, 1) — 0 TG mem, 0 barriers!
// ============================================================================

template <typename T>
kernel void cohere_asr_qk_norm_rope_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* wq [[buffer(2)]],
    const device T* wk [[buffer(3)]],
    const device int* offsets [[buffer(4)]],
    device T* q_out [[buffer(5)]],
    device T* k_out [[buffer(6)]],
    constant CohereAsrQkNormRopeParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x;
  const uint t = tgid.y;
  const uint b = tgid.z;
  if (h >= p.HQ + p.HK || t >= p.T || b >= p.B) {
    return;
  }

  const bool is_q = h < p.HQ;
  const uint hh = is_q ? h : (h - p.HQ);
  const uint D = p.D;
  const uint half_rot = p.rot >> 1u;

  const device T* x = is_q
      ? (q + long(b) * p.q_strides[0] + long(t) * p.q_strides[1] + long(hh) * p.q_strides[2])
      : (k + long(b) * p.k_strides[0] + long(t) * p.k_strides[1] + long(hh) * p.k_strides[2]);
  const device T* w = is_q ? wq : wk;
  device T* out = is_q
      ? (q_out + ((ulong(b) * ulong(p.HQ) + ulong(hh)) * ulong(p.T) + ulong(t)) * ulong(D))
      : (k_out + ((ulong(b) * ulong(p.HK) + ulong(hh)) * ulong(p.T) + ulong(t)) * ulong(D));

  const float L = p.scale * float(int(t) + offsets[b]);

  // Fast register-cached path for full RoPE with D <= 256 (explicit scalar registers, zero alloca!).
  if (p.rot == D && D <= 256u) {
    const uint p0 = lane;
    const uint p1 = lane + 32u;
    const uint p2 = lane + 64u;
    const uint p3 = lane + 96u;
    float a0 = 0.0f, b0 = 0.0f;
    float a1 = 0.0f, b1 = 0.0f;
    float a2 = 0.0f, b2 = 0.0f;
    float a3 = 0.0f, b3 = 0.0f;
    float acc = 0.0f;
    if (p0 < half_rot) {
      a0 = float(x[p0]);
      b0 = float(x[p0 + half_rot]);
      acc += a0 * a0;
      acc += b0 * b0;
    }
    if (p1 < half_rot) {
      a1 = float(x[p1]);
      b1 = float(x[p1 + half_rot]);
      acc += a1 * a1;
      acc += b1 * b1;
    }
    if (p2 < half_rot) {
      a2 = float(x[p2]);
      b2 = float(x[p2 + half_rot]);
      acc += a2 * a2;
      acc += b2 * b2;
    }
    if (p3 < half_rot) {
      a3 = float(x[p3]);
      b3 = float(x[p3 + half_rot]);
      acc += a3 * a3;
      acc += b3 * b3;
    }
    acc = simd_sum(acc);
    const float inv = metal::precise::rsqrt(acc / float(D) + p.eps);

    const float f_half = float(half_rot);
    if (p0 < half_rot) {
      const float n1 = float(T(T(a0 * inv) * w[p0]));
      const float n2 = float(T(T(b0 * inv) * w[p0 + half_rot]));
      const float theta = L * metal::exp2(-(float(p0) / f_half) * p.log2_base);
      const float c = metal::fast::cos(theta);
      const float s = metal::fast::sin(theta);
      out[p0] = T(n1 * c - n2 * s);
      out[p0 + half_rot] = T(n1 * s + n2 * c);
    }
    if (p1 < half_rot) {
      const float n1 = float(T(T(a1 * inv) * w[p1]));
      const float n2 = float(T(T(b1 * inv) * w[p1 + half_rot]));
      const float theta = L * metal::exp2(-(float(p1) / f_half) * p.log2_base);
      const float c = metal::fast::cos(theta);
      const float s = metal::fast::sin(theta);
      out[p1] = T(n1 * c - n2 * s);
      out[p1 + half_rot] = T(n1 * s + n2 * c);
    }
    if (p2 < half_rot) {
      const float n1 = float(T(T(a2 * inv) * w[p2]));
      const float n2 = float(T(T(b2 * inv) * w[p2 + half_rot]));
      const float theta = L * metal::exp2(-(float(p2) / f_half) * p.log2_base);
      const float c = metal::fast::cos(theta);
      const float s = metal::fast::sin(theta);
      out[p2] = T(n1 * c - n2 * s);
      out[p2 + half_rot] = T(n1 * s + n2 * c);
    }
    if (p3 < half_rot) {
      const float n1 = float(T(T(a3 * inv) * w[p3]));
      const float n2 = float(T(T(b3 * inv) * w[p3 + half_rot]));
      const float theta = L * metal::exp2(-(float(p3) / f_half) * p.log2_base);
      const float c = metal::fast::cos(theta);
      const float s = metal::fast::sin(theta);
      out[p3] = T(n1 * c - n2 * s);
      out[p3 + half_rot] = T(n1 * s + n2 * c);
    }
    return;
  }

  // General 0-barrier path (partial RoPE or D > 256).
  float acc = 0.0f;
  for (uint d = lane; d < D; d += 32u) {
    const float v = float(x[d]);
    acc += v * v;
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / float(D) + p.eps);

  for (uint pi = lane; pi < half_rot; pi += 32u) {
    const float n1 = float(T(T(float(x[pi]) * inv) * w[pi]));
    const float n2 = float(T(T(float(x[pi + half_rot]) * inv) * w[pi + half_rot]));
    const float dd = float(pi) / float(half_rot);
    const float inv_freq = metal::exp2(-dd * p.log2_base);
    const float theta = L * inv_freq;
    const float costheta = metal::fast::cos(theta);
    const float sintheta = metal::fast::sin(theta);
    out[pi] = T(n1 * costheta - n2 * sintheta);
    out[pi + half_rot] = T(n1 * sintheta + n2 * costheta);
  }
  for (uint d = p.rot + lane; d < D; d += 32u) {
    out[d] = T(T(float(x[d]) * inv) * w[d]);
  }
}

template [[host_name("cohere_asr_qk_norm_rope_bf16")]]
kernel void cohere_asr_qk_norm_rope_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device int*, device bfloat*, device bfloat*,
    constant CohereAsrQkNormRopeParams&, uint3, uint);

template [[host_name("cohere_asr_qk_norm_rope_f16")]]
kernel void cohere_asr_qk_norm_rope_impl<half>(
    const device half*, const device half*, const device half*,
    const device half*, const device int*, device half*, device half*,
    constant CohereAsrQkNormRopeParams&, uint3, uint);

template [[host_name("cohere_asr_qk_norm_rope_f32")]]
kernel void cohere_asr_qk_norm_rope_impl<float>(
    const device float*, const device float*, const device float*,
    const device float*, const device int*, device float*, device float*,
    constant CohereAsrQkNormRopeParams&, uint3, uint);

// ============================================================================
// E1. Vectorized T4 Fused Bias + SiLU (`cohere_asr_bias_silu`)
// ============================================================================

template <typename T, typename T4>
kernel void cohere_asr_bias_silu_impl(
    const device T* x [[buffer(0)]],
    const device T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant CohereAsrBiasSiluParams& p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]],
    uint2 grid_size [[threads_per_grid]]) {
  const uint C4 = p.C >> 2u;
  const uint c4 = gid.x;
  if (c4 >= C4) {
    return;
  }
  const device T4* in4 = reinterpret_cast<const device T4*>(x);
  const device T4* b4 = reinterpret_cast<const device T4*>(bias);
  device T4* out4 = reinterpret_cast<device T4*>(out);

  const float4 bv = float4(b4[c4]);
  for (ulong r = ulong(gid.y); r < p.rows; r += ulong(grid_size.y)) {
    const ulong idx = r * ulong(C4) + ulong(c4);
    const float4 v = float4(T4(float4(in4[idx]) + bv));
    out4[idx] = T4(v * cohere_precise_sigmoid4(v));
  }
}

template [[host_name("cohere_asr_bias_silu_bf16")]]
kernel void cohere_asr_bias_silu_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant CohereAsrBiasSiluParams&, uint2, uint2);

template [[host_name("cohere_asr_bias_silu_f16")]]
kernel void cohere_asr_bias_silu_impl<half, half4>(
    const device half*, const device half*, device half*,
    constant CohereAsrBiasSiluParams&, uint2, uint2);

template [[host_name("cohere_asr_bias_silu_f32")]]
kernel void cohere_asr_bias_silu_impl<float, float4>(
    const device float*, const device float*, device float*,
    constant CohereAsrBiasSiluParams&, uint2, uint2);

// ============================================================================
// E2. Fused Conv6 Bias + SiLU + NHWC->NCHW Flatten
//     Input:  x [B, T, F, C], bias [C]
//     Output: [B, T, C * F] (equivalent to reshape(transpose(silu(x+bias), {0,1,3,2}), {B,T,C*F}))
//     TG: (16, 16, 1) with 16x17 padded shared transpose tile for coalesced R/W.
// ============================================================================

template <typename T>
kernel void cohere_asr_bias_silu_nchw_flat_impl(
    const device T* x [[buffer(0)]],
    const device T* bias [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant CohereAsrBiasSiluNchwFlatParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tpg [[threadgroups_per_grid]],
    uint3 tid [[thread_position_in_threadgroup]]) {
  threadgroup T tile[16][17];

  const uint c_in = tgid.x * 16u + tid.x;
  const uint f_in = tgid.y * 16u + tid.y;
  const uint f_out = tgid.y * 16u + tid.x;
  const uint c_out = tgid.x * 16u + tid.y;

  const bool load_ok = (c_in < p.C) && (f_in < p.F);
  const bool store_ok = (c_out < p.C) && (f_out < p.F);
  const float b_val = load_ok ? float(bias[c_in]) : 0.0f;

  const ulong cf = ulong(p.F) * ulong(p.C);
  for (ulong bt = ulong(tgid.z); bt < p.total_bt; bt += ulong(tpg.z)) {
    if (load_ok) {
      const ulong in_idx = bt * cf + ulong(f_in) * ulong(p.C) + ulong(c_in);
      const float v = float(T(float(x[in_idx]) + b_val));
      tile[tid.y][tid.x] = T(v * cohere_precise_sigmoid(v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (store_ok) {
      const ulong out_idx = bt * cf + ulong(c_out) * ulong(p.F) + ulong(f_out);
      out[out_idx] = tile[tid.x][tid.y];
    }
    if (bt + ulong(tpg.z) < p.total_bt) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("cohere_asr_bias_silu_nchw_flat_bf16")]]
kernel void cohere_asr_bias_silu_nchw_flat_impl<bfloat>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant CohereAsrBiasSiluNchwFlatParams&, uint3, uint3, uint3);

template [[host_name("cohere_asr_bias_silu_nchw_flat_f16")]]
kernel void cohere_asr_bias_silu_nchw_flat_impl<half>(
    const device half*, const device half*, device half*,
    constant CohereAsrBiasSiluNchwFlatParams&, uint3, uint3, uint3);

template [[host_name("cohere_asr_bias_silu_nchw_flat_f32")]]
kernel void cohere_asr_bias_silu_nchw_flat_impl<float>(
    const device float*, const device float*, device float*,
    constant CohereAsrBiasSiluNchwFlatParams&, uint3, uint3, uint3);

// ============================================================================
// E3. Fused Stacked Cross-KV Split + Per-Head K RMSNorm -> Contiguous [B, H, T, D]
//     Supports N_dec <= 12 (27 buffer slots total, well under Metal's 31 limit).
//     Input layout: stacked_kv [B, T, 2 * N_dec * H * D] ordered as
//                   [K_0, ..., K_{N_dec-1}, V_0, ..., V_{N_dec-1}] along last dim.
//     Grid: (2 * N_dec * H, T, B), TG: (32, 1, 1) — 0 TG mem, 0 barriers!
// ============================================================================

template <typename T>
kernel void cohere_asr_split_cross_kv_norm_impl(
    const device T* stacked_kv [[buffer(0)]],
    const device T* k_norm_w [[buffer(1)]],
    device T* out_k0 [[buffer(2)]],
    device T* out_k1 [[buffer(3)]],
    device T* out_k2 [[buffer(4)]],
    device T* out_k3 [[buffer(5)]],
    device T* out_k4 [[buffer(6)]],
    device T* out_k5 [[buffer(7)]],
    device T* out_k6 [[buffer(8)]],
    device T* out_k7 [[buffer(9)]],
    device T* out_k8 [[buffer(10)]],
    device T* out_k9 [[buffer(11)]],
    device T* out_k10 [[buffer(12)]],
    device T* out_k11 [[buffer(13)]],
    device T* out_v0 [[buffer(14)]],
    device T* out_v1 [[buffer(15)]],
    device T* out_v2 [[buffer(16)]],
    device T* out_v3 [[buffer(17)]],
    device T* out_v4 [[buffer(18)]],
    device T* out_v5 [[buffer(19)]],
    device T* out_v6 [[buffer(20)]],
    device T* out_v7 [[buffer(21)]],
    device T* out_v8 [[buffer(22)]],
    device T* out_v9 [[buffer(23)]],
    device T* out_v10 [[buffer(24)]],
    device T* out_v11 [[buffer(25)]],
    constant CohereAsrSplitCrossKvNormParams& p [[buffer(26)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint sh = tgid.x;
  const uint t = tgid.y;
  const uint b = tgid.z;
  const uint nh = p.N_dec * p.H;
  if (sh >= 2u * nh || t >= p.T || b >= p.B) {
    return;
  }

  const bool is_k = (sh < nh);
  const uint kh = is_k ? sh : (sh - nh);
  const uint layer = kh / p.H;
  const uint h = kh - layer * p.H;

  const ulong row_stride = ulong(2u * nh) * ulong(p.D);
  const device T* src =
      stacked_kv + (ulong(b) * ulong(p.T) + ulong(t)) * row_stride + ulong(sh) * ulong(p.D);

  device T* dst_base = nullptr;
  if (is_k) {
    switch (layer) {
      case 0u: dst_base = out_k0; break;
      case 1u: dst_base = out_k1; break;
      case 2u: dst_base = out_k2; break;
      case 3u: dst_base = out_k3; break;
      case 4u: dst_base = out_k4; break;
      case 5u: dst_base = out_k5; break;
      case 6u: dst_base = out_k6; break;
      case 7u: dst_base = out_k7; break;
      case 8u: dst_base = out_k8; break;
      case 9u: dst_base = out_k9; break;
      case 10u: dst_base = out_k10; break;
      default: dst_base = out_k11; break;
    }
  } else {
    switch (layer) {
      case 0u: dst_base = out_v0; break;
      case 1u: dst_base = out_v1; break;
      case 2u: dst_base = out_v2; break;
      case 3u: dst_base = out_v3; break;
      case 4u: dst_base = out_v4; break;
      case 5u: dst_base = out_v5; break;
      case 6u: dst_base = out_v6; break;
      case 7u: dst_base = out_v7; break;
      case 8u: dst_base = out_v8; break;
      case 9u: dst_base = out_v9; break;
      case 10u: dst_base = out_v10; break;
      default: dst_base = out_v11; break;
    }
  }

  device T* dst = dst_base + ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.T) + ulong(t)) * ulong(p.D);

  if (!is_k) {
    for (uint d = lane; d < p.D; d += 32u) {
      dst[d] = src[d];
    }
    return;
  }

  const device T* w = k_norm_w + ulong(layer) * ulong(p.D);
  if (p.D <= 128u) {
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const uint d2 = lane + 64u;
    const uint d3 = lane + 96u;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float acc = 0.0f;
    if (d0 < p.D) { r0 = float(src[d0]); acc += r0 * r0; }
    if (d1 < p.D) { r1 = float(src[d1]); acc += r1 * r1; }
    if (d2 < p.D) { r2 = float(src[d2]); acc += r2 * r2; }
    if (d3 < p.D) { r3 = float(src[d3]); acc += r3 * r3; }
    acc = simd_sum(acc);
    const float inv = metal::precise::rsqrt(acc / float(p.D) + p.eps);
    if (d0 < p.D) { dst[d0] = T(T(r0 * inv) * w[d0]); }
    if (d1 < p.D) { dst[d1] = T(T(r1 * inv) * w[d1]); }
    if (d2 < p.D) { dst[d2] = T(T(r2 * inv) * w[d2]); }
    if (d3 < p.D) { dst[d3] = T(T(r3 * inv) * w[d3]); }
    return;
  }

  float acc = 0.0f;
  for (uint d = lane; d < p.D; d += 32u) {
    const float v = float(src[d]);
    acc += v * v;
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / float(p.D) + p.eps);
  for (uint d = lane; d < p.D; d += 32u) {
    dst[d] = T(T(float(src[d]) * inv) * w[d]);
  }
}

template [[host_name("cohere_asr_split_cross_kv_norm_bf16")]]
kernel void cohere_asr_split_cross_kv_norm_impl<bfloat>(
    const device bfloat*, const device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    device bfloat*, device bfloat*, device bfloat*, device bfloat*,
    constant CohereAsrSplitCrossKvNormParams&, uint3, uint);

template [[host_name("cohere_asr_split_cross_kv_norm_f16")]]
kernel void cohere_asr_split_cross_kv_norm_impl<half>(
    const device half*, const device half*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    device half*, device half*, device half*, device half*,
    constant CohereAsrSplitCrossKvNormParams&, uint3, uint);

template [[host_name("cohere_asr_split_cross_kv_norm_f32")]]
kernel void cohere_asr_split_cross_kv_norm_impl<float>(
    const device float*, const device float*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    device float*, device float*, device float*, device float*,
    constant CohereAsrSplitCrossKvNormParams&, uint3, uint);

// ============================================================================
// F. Fused GPU Audio Frontend: Deterministic SplitMix64 Box-Muller Dither +
//    Pre-Emphasis + Symmetric Zero-Pad (`cohere_asr_dither_preemph_pad_f32`)
//    Grid: (ceil((n + 2*pad) / 256), 1, 1), TG: (256, 1, 1) — 0 TG mem, 0 barriers!
// ============================================================================

inline ulong cohere_splitmix64(ulong z) {
  z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9UL;
  z = (z ^ (z >> 27u)) * 0x94D049BB133111EBUL;
  return z ^ (z >> 31u);
}

inline float cohere_dither_sample_f32(
    const device float* pcm,
    uint i,
    ulong base_seed,
    float dither) {
  const float x = pcm[i];
  if (dither <= 0.0f) {
    return x;
  }
  const ulong pair = ulong(i >> 1u);
  const ulong h0 = cohere_splitmix64(
      base_seed + (2UL * pair + 1UL) * 0x9E3779B97F4A7C15UL);
  const ulong h1 = cohere_splitmix64(
      base_seed + (2UL * pair + 2UL) * 0x9E3779B97F4A7C15UL);
  // 2^-53 is an exact power of 2 in IEEE-754 float32 (exponent shift only),
  // and (h0 >> 11) + 1 >= 1 keeps u1 strictly in (0, 1] so log(u1) is finite.
  const float u1 = float((h0 >> 11u) + 1UL) * 1.1102230246251565e-16f;
  const float u2 = float(h1 >> 11u) * 1.1102230246251565e-16f;
  const float r =
      metal::precise::sqrt(metal::max(0.0f, -2.0f * metal::precise::log(u1)));
  const float theta = 6.283185307179586f * u2;
  const float trig = ((i & 1u) == 0u)
      ? metal::precise::cos(theta)
      : metal::precise::sin(theta);
  return x + (r * trig * dither);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
cohere_asr_dither_preemph_pad_f32(
    const device float* pcm [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant CohereAsrDitherPreemphPadParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  const uint total = p.n + 2u * p.pad;
  if (gid >= total) {
    return;
  }
  if (gid < p.pad || gid >= p.pad + p.n) {
    out[gid] = 0.0f;
    return;
  }
  const uint i = gid - p.pad;
  float cur = cohere_dither_sample_f32(pcm, i, p.base_seed, p.dither);
  if (p.preemph > 0.0f && i > 0u) {
    const float prev =
        cohere_dither_sample_f32(pcm, i - 1u, p.base_seed, p.dither);
    cur = cur - p.preemph * prev;
  }
  out[gid] = cur;
}
