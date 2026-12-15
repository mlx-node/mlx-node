// AOT Fused Metal Decoder Kernels for Cohere Transcribe 2.0 (cohere_asr_v2)
// Compiled into `paged_attn.metallib` with `-x metal -fno-fast-math -mmacosx-version-min=<target>` (0 JIT).
//
// All entry points are prefixed with `cohere_asr_` to stay disjoint from every
// other metallib kernel family.
//
// Kernels:
//   1. `cohere_asr_qk_norm_rope_kv_store_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem 1-SIMD-group fused QK RMSNorm + non-traditional RoPE +
//      in-place KV cache store (works for T=1 decode and T>1 prefill, zero-copy strided Q/K/V).
//   2. `cohere_asr_head_rmsnorm_bhtd_{bf16,f16,f32}`:
//      0-barrier, 0-TG-mem 1-SIMD-group fused per-head RMSNorm + [B,T,H*D] -> [B,H,T,D].
//   3. `cohere_asr_bf16_linear_m1`:
//      Pure-SIMD 4-SG BF16 M=1 GEMV with 4x software-pipelined 128-bit uint4 loads.
//   4. `cohere_asr_bf16_add_rmsnorm_linear_m1`:
//      SRAM producer-consumer fused residual add + RMSNorm + BF16 M=1 GEMV (tgid==0 single-writer).
//   5. `cohere_asr_bf16_embed_rmsnorm_linear_m1`:
//      SRAM producer-consumer fused Layer-0 token embedding + RMSNorm + BF16 M=1 GEMV.
//   6. `cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1`:
//      Triple-fused residual add + RMSNorm + stacked gate/up BF16 M=1 GEMV + SwiGLU.
//   7. `cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_s1` +
//      `cohere_asr_argmax_2stage_s1_{bf16,f16,f32}` +
//      `cohere_asr_argmax_2stage_s2`:
//      Fused final add_rmsnorm + tied lm_head + 2-stage deterministic argmax (0 logits DRAM write)
//      and standalone 2-stage parallel argmax for prefill / quantized / FP16 / FP32 paths.
//   8. `cohere_asr_sdpa_m1_bf16_{bn8,bn32}`:
//      1-barrier 8-SG (k_len <= 64) / 32-SG (k_len > 64) fused M=1 D=128 BF16 SDPA
//      with fast::exp2 online softmax, optional per-head Q RMSNorm, direct strided
//      KV slab reads, and contiguous [1, 1, H*128] output.

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

// ============================================================================
// Parameter ABIs (must match mlx_cohere_asr_metal.cpp static_asserts)
// ============================================================================

struct CohereAsrQkNormRopeKvStoreParams {
  long  q_strides[3];
  long  k_strides[3];
  long  v_strides[3];
  uint  B;
  uint  T;
  uint  HQ;
  uint  HKV;
  uint  D;
  uint  rot;
  uint  cap;
  uint  cache_offset;
  float eps;
  float log2_base;
  float scale;
  uint  _pad0;
};

struct CohereAsrHeadRmsNormBhtdParams {
  uint  B;
  uint  T;
  uint  H;
  uint  D;
  float eps;
  uint  _pad0;
};

struct CohereAsrBf16LinearM1Params {
  uint  N;
  uint  K;
  float eps;
  uint  _pad0;
};

struct CohereAsrBf16EmbedRmsNormLinearM1Params {
  uint  V;
  uint  N;
  uint  K;
  float eps;
  uint  is_signed;
  uint  _pad0;
};

struct CohereAsrBf16LmHeadArgmaxM1Params {
  uint  V;
  uint  K;
  uint  num_splits;
  uint  rows_per_split;
  float eps;
  uint  _pad0;
};

struct CohereAsrArgmax2StageParams {
  ulong rows;
  uint  V;
  uint  num_splits;
  uint  rows_per_split;
  uint  _pad0;
};

struct CohereAsrSdpaM1Bf16Params {
  ulong k_head_stride4;
  ulong v_head_stride4;
  uint  H;
  uint  gqa_factor;
  uint  k_len;
  uint  has_q_norm;
  float scale;
  float eps;
};

// ============================================================================
// Shared Math & SRAM Producer Helpers
// ============================================================================

inline float cohere_dec_precise_sigmoid(float x) {
  const float e = metal::precise::exp(-metal::abs(x));
  const float inv = 1.0f / (1.0f + e);
  return (x < 0.0f) ? (e * inv) : inv;
}

inline float cohere_dec_reduce_32_ordered(float v) {
  v += simd_shuffle_down(v, 16);
  v += simd_shuffle_down(v, 8);
  v += simd_shuffle_down(v, 4);
  v += simd_shuffle_down(v, 2);
  v += simd_shuffle_down(v, 1);
  return v;
}

inline float cohere_dec_bf16_fma8(float acc, uint4 wr, uint4 xr) {
  const float4 w0 = float4(as_type<bfloat4>(wr.xy));
  const float4 x0 = float4(as_type<bfloat4>(xr.xy));
  acc = fma(w0.x, x0.x, acc);
  acc = fma(w0.y, x0.y, acc);
  acc = fma(w0.z, x0.z, acc);
  acc = fma(w0.w, x0.w, acc);
  const float4 w1 = float4(as_type<bfloat4>(wr.zw));
  const float4 x1 = float4(as_type<bfloat4>(xr.zw));
  acc = fma(w1.x, x1.x, acc);
  acc = fma(w1.y, x1.y, acc);
  acc = fma(w1.z, x1.z, acc);
  acc = fma(w1.w, x1.w, acc);
  return acc;
}

inline void cohere_dec_argmax_simd_reduce32(thread float& bv, thread uint& bi) {
#pragma unroll
  for (ushort off = 16; off >= 1; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (oi != 0xFFFFFFFFu &&
        (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
}

inline void cohere_dec_argmax_simd_reduce8(thread float& bv, thread uint& bi) {
#pragma unroll
  for (ushort off = 4; off >= 1; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (oi != 0xFFFFFFFFu &&
        (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
      bv = ov;
      bi = oi;
    }
  }
}

// Phase 1 SRAM producer: h_new = bfloat(h_in + delta), optional single-writer
// global h_out store, RMSNorm(h_new, norm_w) -> threadgroup uint4* xn.
// Requires TG = (128, 1, 1), K % 8 == 0, K <= 4096.
template <bool WRITE_H>
inline void cohere_dec_bf16_add_rmsnorm_to_tg(
    const device bfloat* h_in,
    const device bfloat* delta,
    const device bfloat* norm_w,
    device bfloat* h_out,
    threadgroup uint4* xn,
    threadgroup float* tg_sums,
    uint K,
    float eps,
    bool is_writer,
    uint tid,
    uint lane,
    uint sg) {
  const uint K8 = K >> 3u;
  const device uint4* h_u4 = reinterpret_cast<const device uint4*>(h_in);
  const device uint4* d_u4 = reinterpret_cast<const device uint4*>(delta);
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(norm_w);
  device uint4* h_out_u4 = reinterpret_cast<device uint4*>(h_out);

  if (K8 <= 128u) {
    const bool active = (tid < K8);
    float4 f0 = float4(0.0f);
    float4 f1 = float4(0.0f);
    bfloat4 w0 = bfloat4(bfloat(0.0f));
    bfloat4 w1 = bfloat4(bfloat(0.0f));
    float acc = 0.0f;
    if (active) {
      const uint4 hv = h_u4[tid];
      const uint4 dv = d_u4[tid];
      const uint4 wv = w_u4[tid];
      w0 = as_type<bfloat4>(wv.xy);
      w1 = as_type<bfloat4>(wv.zw);
      const bfloat4 h0 = bfloat4(
          float4(as_type<bfloat4>(hv.xy)) + float4(as_type<bfloat4>(dv.xy)));
      const bfloat4 h1 = bfloat4(
          float4(as_type<bfloat4>(hv.zw)) + float4(as_type<bfloat4>(dv.zw)));
      if (WRITE_H && is_writer) {
        h_out_u4[tid] = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
      }
      f0 = float4(h0);
      f1 = float4(h1);
      const float4 s0 = f0 * f0;
      const float4 s1 = f1 * f1;
      acc = (((s0.x + s0.y) + s0.z) + s0.w) + (((s1.x + s1.y) + s1.z) + s1.w);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      tg_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    const float inv = metal::precise::rsqrt(total / float(K) + eps);
    if (active) {
      const bfloat4 y0 = bfloat4(bfloat4(f0 * inv) * w0);
      const bfloat4 y1 = bfloat4(bfloat4(f1 * inv) * w1);
      xn[tid] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return;
  }

  float acc = 0.0f;
  for (uint k8 = tid; k8 < K8; k8 += 128u) {
    const uint4 hv = h_u4[k8];
    const uint4 dv = d_u4[k8];
    const bfloat4 h0 = bfloat4(
        float4(as_type<bfloat4>(hv.xy)) + float4(as_type<bfloat4>(dv.xy)));
    const bfloat4 h1 = bfloat4(
        float4(as_type<bfloat4>(hv.zw)) + float4(as_type<bfloat4>(dv.zw)));
    const uint4 h_pack = uint4(as_type<uint2>(h0), as_type<uint2>(h1));
    xn[k8] = h_pack;
    if (WRITE_H && is_writer) {
      h_out_u4[k8] = h_pack;
    }
    const float4 f0 = float4(h0);
    const float4 f1 = float4(h1);
    const float4 s0 = f0 * f0;
    const float4 s1 = f1 * f1;
    acc += (((s0.x + s0.y) + s0.z) + s0.w) + (((s1.x + s1.y) + s1.z) + s1.w);
  }
  acc = simd_sum(acc);
  if (lane == 0u) {
    tg_sums[sg] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
  const float inv = metal::precise::rsqrt(total / float(K) + eps);
  for (uint k8 = tid; k8 < K8; k8 += 128u) {
    const uint4 h_pack = xn[k8];
    const uint4 wv = w_u4[k8];
    const float4 f0 = float4(as_type<bfloat4>(h_pack.xy));
    const float4 f1 = float4(as_type<bfloat4>(h_pack.zw));
    const bfloat4 w0 = as_type<bfloat4>(wv.xy);
    const bfloat4 w1 = as_type<bfloat4>(wv.zw);
    const bfloat4 y0 = bfloat4(bfloat4(f0 * inv) * w0);
    const bfloat4 y1 = bfloat4(bfloat4(f1 * inv) * w1);
    xn[k8] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ============================================================================
// 1. Fused QK RMSNorm + Non-Traditional RoPE + In-Place KV Cache Store
//    Grid: (HQ + 2 * HKV, T, B), TG: (32, 1, 1) — 0 TG mem, 0 barriers!
// ============================================================================

template <typename T>
kernel void cohere_asr_qk_norm_rope_kv_store_impl(
    const device T* q [[buffer(0)]],
    const device T* k [[buffer(1)]],
    const device T* v [[buffer(2)]],
    const device T* wq [[buffer(3)]],
    const device T* wk [[buffer(4)]],
    const device int* offsets [[buffer(5)]],
    device T* q_out [[buffer(6)]],
    device T* k_cache [[buffer(7)]],
    device T* v_cache [[buffer(8)]],
    constant CohereAsrQkNormRopeKvStoreParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x;
  const uint t = tgid.y;
  const uint b = tgid.z;
  if (h >= p.HQ + 2u * p.HKV || t >= p.T || b >= p.B) {
    return;
  }

  const uint D = p.D;
  if (h >= p.HQ + p.HKV) {
    const uint kv_h = h - p.HQ - p.HKV;
    const device T* src =
        v + long(b) * p.v_strides[0] + long(t) * p.v_strides[1] + long(kv_h) * p.v_strides[2];
    device T* dst = v_cache +
        ((ulong(b) * ulong(p.HKV) + ulong(kv_h)) * ulong(p.cap) + ulong(p.cache_offset + t)) *
            ulong(D);
    for (uint d = lane; d < D; d += 32u) {
      dst[d] = src[d];
    }
    return;
  }

  const bool is_q = h < p.HQ;
  const uint hh = is_q ? h : (h - p.HQ);
  const uint half_rot = p.rot >> 1u;

  const device T* x = is_q
      ? (q + long(b) * p.q_strides[0] + long(t) * p.q_strides[1] + long(hh) * p.q_strides[2])
      : (k + long(b) * p.k_strides[0] + long(t) * p.k_strides[1] + long(hh) * p.k_strides[2]);
  const device T* w = is_q ? wq : wk;
  device T* out = is_q
      ? (q_out + ((ulong(b) * ulong(p.HQ) + ulong(hh)) * ulong(p.T) + ulong(t)) * ulong(D))
      : (k_cache +
         ((ulong(b) * ulong(p.HKV) + ulong(hh)) * ulong(p.cap) + ulong(p.cache_offset + t)) *
             ulong(D));

  const float L = p.scale * float(int(t) + offsets[b]);

  // Fast register-cached path for full RoPE with D <= 256 (explicit scalar registers, 0 alloca!).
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
    const float fv = float(x[d]);
    acc += fv * fv;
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

template [[host_name("cohere_asr_qk_norm_rope_kv_store_bf16")]]
kernel void cohere_asr_qk_norm_rope_kv_store_impl<bfloat>(
    const device bfloat*, const device bfloat*, const device bfloat*,
    const device bfloat*, const device bfloat*, const device int*,
    device bfloat*, device bfloat*, device bfloat*,
    constant CohereAsrQkNormRopeKvStoreParams&, uint3, uint);

template [[host_name("cohere_asr_qk_norm_rope_kv_store_f16")]]
kernel void cohere_asr_qk_norm_rope_kv_store_impl<half>(
    const device half*, const device half*, const device half*,
    const device half*, const device half*, const device int*,
    device half*, device half*, device half*,
    constant CohereAsrQkNormRopeKvStoreParams&, uint3, uint);

template [[host_name("cohere_asr_qk_norm_rope_kv_store_f32")]]
kernel void cohere_asr_qk_norm_rope_kv_store_impl<float>(
    const device float*, const device float*, const device float*,
    const device float*, const device float*, const device int*,
    device float*, device float*, device float*,
    constant CohereAsrQkNormRopeKvStoreParams&, uint3, uint);

// ============================================================================
// 2. Fused Per-Head RMSNorm + [B, T, H*D] -> [B, H, T, D]
//    Grid: (H, T, B), TG: (32, 1, 1) — 0 TG mem, 0 barriers, D % 4 == 0!
// ============================================================================

template <typename T, typename T4>
kernel void cohere_asr_head_rmsnorm_bhtd_impl(
    const device T* x [[buffer(0)]],
    const device T* w [[buffer(1)]],
    device T* out [[buffer(2)]],
    constant CohereAsrHeadRmsNormBhtdParams& p [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint h = tgid.x;
  const uint t = tgid.y;
  const uint b = tgid.z;
  if (h >= p.H || t >= p.T || b >= p.B) {
    return;
  }

  const uint D = p.D;
  const uint D4 = D >> 2u;
  const device T4* src4 = reinterpret_cast<const device T4*>(
      x + ((ulong(b) * ulong(p.T) + ulong(t)) * ulong(p.H) + ulong(h)) * ulong(D));
  const device T4* w4 = reinterpret_cast<const device T4*>(w);
  device T4* dst4 = reinterpret_cast<device T4*>(
      out + ((ulong(b) * ulong(p.H) + ulong(h)) * ulong(p.T) + ulong(t)) * ulong(D));

  // Single-pass register-cached path for D <= 128 (D4 <= 32, e.g. Cohere D=128).
  if (D4 <= 32u) {
    const bool active = (lane < D4);
    float4 xf = float4(0.0f);
    T4 wv = T4(T(0));
    float acc = 0.0f;
    if (active) {
      xf = float4(src4[lane]);
      wv = w4[lane];
      const float4 sq = xf * xf;
      acc = ((sq.x + sq.y) + sq.z) + sq.w;
    }
    acc = simd_sum(acc);
    const float inv = metal::precise::rsqrt(acc / float(D) + p.eps);
    if (active) {
      dst4[lane] = T4(T4(xf * inv) * wv);
    }
    return;
  }

  // Single-pass register-cached path for 128 < D <= 256 (D4 <= 64).
  if (D4 <= 64u) {
    const uint d0 = lane;
    const uint d1 = lane + 32u;
    const float4 xf0 = float4(src4[d0]);
    const T4 wv0 = w4[d0];
    const float4 sq0 = xf0 * xf0;
    float acc = ((sq0.x + sq0.y) + sq0.z) + sq0.w;

    float4 xf1 = float4(0.0f);
    T4 wv1 = T4(T(0));
    if (d1 < D4) {
      xf1 = float4(src4[d1]);
      wv1 = w4[d1];
      const float4 sq1 = xf1 * xf1;
      acc += ((sq1.x + sq1.y) + sq1.z) + sq1.w;
    }
    acc = simd_sum(acc);
    const float inv = metal::precise::rsqrt(acc / float(D) + p.eps);
    dst4[d0] = T4(T4(xf0 * inv) * wv0);
    if (d1 < D4) {
      dst4[d1] = T4(T4(xf1 * inv) * wv1);
    }
    return;
  }

  // General 0-barrier path for D > 256.
  float acc = 0.0f;
  for (uint d4 = lane; d4 < D4; d4 += 32u) {
    const float4 xf = float4(src4[d4]);
    const float4 sq = xf * xf;
    acc += ((sq.x + sq.y) + sq.z) + sq.w;
  }
  acc = simd_sum(acc);
  const float inv = metal::precise::rsqrt(acc / float(D) + p.eps);
  for (uint d4 = lane; d4 < D4; d4 += 32u) {
    dst4[d4] = T4(T4(float4(src4[d4]) * inv) * w4[d4]);
  }
}

template [[host_name("cohere_asr_head_rmsnorm_bhtd_bf16")]]
kernel void cohere_asr_head_rmsnorm_bhtd_impl<bfloat, bfloat4>(
    const device bfloat*, const device bfloat*, device bfloat*,
    constant CohereAsrHeadRmsNormBhtdParams&, uint3, uint);

template [[host_name("cohere_asr_head_rmsnorm_bhtd_f16")]]
kernel void cohere_asr_head_rmsnorm_bhtd_impl<half, half4>(
    const device half*, const device half*, device half*,
    constant CohereAsrHeadRmsNormBhtdParams&, uint3, uint);

template [[host_name("cohere_asr_head_rmsnorm_bhtd_f32")]]
kernel void cohere_asr_head_rmsnorm_bhtd_impl<float, float4>(
    const device float*, const device float*, device float*,
    constant CohereAsrHeadRmsNormBhtdParams&, uint3, uint);

// ============================================================================
// 3. Pure-SIMD BF16 M=1 GEMV (`cohere_asr_bf16_linear_m1`)
//    Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1) — 0 TG mem, 0 barriers!
//    4x software-pipelined 128-bit uint4 loads, exact FP32 FMA reduction.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
cohere_asr_bf16_linear_m1(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* w_nk [[buffer(1)]],
    device bfloat* out [[buffer(2)]],
    constant CohereAsrBf16LinearM1Params& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint n = tgid_x * 4u + sg;
  if (n >= p.N) {
    return;
  }
  const uint K = p.K;
  const uint K8 = K >> 3u;
  const uint K8_unroll = K8 & ~127u;
  const device uint4* w_row =
      reinterpret_cast<const device uint4*>(w_nk + ulong(n) * ulong(K));
  const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x);

  float acc = 0.0f;
  uint k8 = lane;
  for (; k8 < K8_unroll; k8 += 128u) {
    const uint4 wr0 = w_row[k8];
    const uint4 wr1 = w_row[k8 + 32u];
    const uint4 wr2 = w_row[k8 + 64u];
    const uint4 wr3 = w_row[k8 + 96u];
    const uint4 xr0 = x_u4[k8];
    const uint4 xr1 = x_u4[k8 + 32u];
    const uint4 xr2 = x_u4[k8 + 64u];
    const uint4 xr3 = x_u4[k8 + 96u];
    acc = cohere_dec_bf16_fma8(acc, wr0, xr0);
    acc = cohere_dec_bf16_fma8(acc, wr1, xr1);
    acc = cohere_dec_bf16_fma8(acc, wr2, xr2);
    acc = cohere_dec_bf16_fma8(acc, wr3, xr3);
  }
  for (; k8 < K8; k8 += 32u) {
    const uint4 wr = w_row[k8];
    const uint4 xr = x_u4[k8];
    acc = cohere_dec_bf16_fma8(acc, wr, xr);
  }
  acc = cohere_dec_reduce_32_ordered(acc);
  if (lane == 0u) {
    out[n] = bfloat(acc);
  }
}

// ============================================================================
// 4. SRAM Producer-Consumer Residual Add + RMSNorm + BF16 M=1 GEMV
//    Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1), dynamic TG mem = K * 2 bytes.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
cohere_asr_bf16_add_rmsnorm_linear_m1(
    const device bfloat* h_in [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device bfloat* w_nk [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    device bfloat* y_out [[buffer(5)]],
    constant CohereAsrBf16LinearM1Params& p [[buffer(6)]],
    threadgroup uint4* xn [[threadgroup(0)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_sums[4];

  // Phase 1: all 128 threads participate in reduction & SRAM publish.
  cohere_dec_bf16_add_rmsnorm_to_tg<true>(
      h_in, delta, norm_w, h_out, xn, tg_sums, p.K, p.eps, tgid_x == 0u, tid, lane, sg);

  // Phase 2: 4 SGs compute 4 output rows streaming w_nk against SRAM xn.
  const uint n = tgid_x * 4u + sg;
  if (n >= p.N) {
    return;
  }
  const uint K = p.K;
  const uint K8 = K >> 3u;
  const uint K8_unroll = K8 & ~127u;
  const device uint4* w_row =
      reinterpret_cast<const device uint4*>(w_nk + ulong(n) * ulong(K));

  float acc = 0.0f;
  uint k8 = lane;
  for (; k8 < K8_unroll; k8 += 128u) {
    const uint4 wr0 = w_row[k8];
    const uint4 wr1 = w_row[k8 + 32u];
    const uint4 wr2 = w_row[k8 + 64u];
    const uint4 wr3 = w_row[k8 + 96u];
    const uint4 xr0 = xn[k8];
    const uint4 xr1 = xn[k8 + 32u];
    const uint4 xr2 = xn[k8 + 64u];
    const uint4 xr3 = xn[k8 + 96u];
    acc = cohere_dec_bf16_fma8(acc, wr0, xr0);
    acc = cohere_dec_bf16_fma8(acc, wr1, xr1);
    acc = cohere_dec_bf16_fma8(acc, wr2, xr2);
    acc = cohere_dec_bf16_fma8(acc, wr3, xr3);
  }
  for (; k8 < K8; k8 += 32u) {
    const uint4 wr = w_row[k8];
    const uint4 xr = xn[k8];
    acc = cohere_dec_bf16_fma8(acc, wr, xr);
  }
  acc = cohere_dec_reduce_32_ordered(acc);
  if (lane == 0u) {
    y_out[n] = bfloat(acc);
  }
}

// ============================================================================
// 5. SRAM Producer-Consumer Layer-0 Embedding + RMSNorm + BF16 M=1 GEMV
//    Grid: (ceil(N / 4), 1, 1), TG: (128, 1, 1), dynamic TG mem = K * 2 bytes.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
cohere_asr_bf16_embed_rmsnorm_linear_m1(
    const device uint* tok_id [[buffer(0)]],
    const device bfloat* emb_w [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device bfloat* w_nk [[buffer(3)]],
    device bfloat* h0_out [[buffer(4)]],
    device bfloat* y_out [[buffer(5)]],
    constant CohereAsrBf16EmbedRmsNormLinearM1Params& p [[buffer(6)]],
    threadgroup uint4* xn [[threadgroup(0)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_sums[4];

  uint idx = 0u;
  if (p.is_signed != 0u) {
    const int raw = int(tok_id[0]);
    const int adj = (raw < 0) ? (raw + int(p.V)) : raw;
    idx = uint(clamp(adj, 0, int(p.V) - 1));
  } else {
    const uint raw = tok_id[0];
    idx = (raw < p.V) ? raw : (p.V - 1u);
  }

  const uint K = p.K;
  const uint K8 = K >> 3u;
  const device uint4* emb_row =
      reinterpret_cast<const device uint4*>(emb_w + ulong(idx) * ulong(K));
  const device uint4* w_u4 = reinterpret_cast<const device uint4*>(norm_w);
  device uint4* h0_u4 = reinterpret_cast<device uint4*>(h0_out);
  const bool is_writer = (tgid_x == 0u);

  // Phase 1: embed gather -> single-writer h0_out + RMSNorm into SRAM xn.
  if (K8 <= 128u) {
    const bool active = (tid < K8);
    float4 f0 = float4(0.0f);
    float4 f1 = float4(0.0f);
    bfloat4 w0 = bfloat4(bfloat(0.0f));
    bfloat4 w1 = bfloat4(bfloat(0.0f));
    float acc = 0.0f;
    if (active) {
      const uint4 ev = emb_row[tid];
      const uint4 wv = w_u4[tid];
      if (is_writer) {
        h0_u4[tid] = ev;
      }
      w0 = as_type<bfloat4>(wv.xy);
      w1 = as_type<bfloat4>(wv.zw);
      f0 = float4(as_type<bfloat4>(ev.xy));
      f1 = float4(as_type<bfloat4>(ev.zw));
      const float4 s0 = f0 * f0;
      const float4 s1 = f1 * f1;
      acc = (((s0.x + s0.y) + s0.z) + s0.w) + (((s1.x + s1.y) + s1.z) + s1.w);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      tg_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    const float inv = metal::precise::rsqrt(total / float(K) + p.eps);
    if (active) {
      const bfloat4 y0 = bfloat4(bfloat4(f0 * inv) * w0);
      const bfloat4 y1 = bfloat4(bfloat4(f1 * inv) * w1);
      xn[tid] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  } else {
    float acc = 0.0f;
    for (uint k8 = tid; k8 < K8; k8 += 128u) {
      const uint4 ev = emb_row[k8];
      xn[k8] = ev;
      if (is_writer) {
        h0_u4[k8] = ev;
      }
      const float4 f0 = float4(as_type<bfloat4>(ev.xy));
      const float4 f1 = float4(as_type<bfloat4>(ev.zw));
      const float4 s0 = f0 * f0;
      const float4 s1 = f1 * f1;
      acc += (((s0.x + s0.y) + s0.z) + s0.w) + (((s1.x + s1.y) + s1.z) + s1.w);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
      tg_sums[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total = (tg_sums[0] + tg_sums[1]) + (tg_sums[2] + tg_sums[3]);
    const float inv = metal::precise::rsqrt(total / float(K) + p.eps);
    for (uint k8 = tid; k8 < K8; k8 += 128u) {
      const uint4 ev = xn[k8];
      const uint4 wv = w_u4[k8];
      const float4 f0 = float4(as_type<bfloat4>(ev.xy));
      const float4 f1 = float4(as_type<bfloat4>(ev.zw));
      const bfloat4 w0 = as_type<bfloat4>(wv.xy);
      const bfloat4 w1 = as_type<bfloat4>(wv.zw);
      const bfloat4 y0 = bfloat4(bfloat4(f0 * inv) * w0);
      const bfloat4 y1 = bfloat4(bfloat4(f1 * inv) * w1);
      xn[k8] = uint4(as_type<uint2>(y0), as_type<uint2>(y1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Phase 2: 4 SGs compute 4 output rows from SRAM xn.
  const uint n = tgid_x * 4u + sg;
  if (n >= p.N) {
    return;
  }
  const uint K8_unroll = K8 & ~127u;
  const device uint4* w_row =
      reinterpret_cast<const device uint4*>(w_nk + ulong(n) * ulong(K));

  float acc = 0.0f;
  uint k8 = lane;
  for (; k8 < K8_unroll; k8 += 128u) {
    const uint4 wr0 = w_row[k8];
    const uint4 wr1 = w_row[k8 + 32u];
    const uint4 wr2 = w_row[k8 + 64u];
    const uint4 wr3 = w_row[k8 + 96u];
    const uint4 xr0 = xn[k8];
    const uint4 xr1 = xn[k8 + 32u];
    const uint4 xr2 = xn[k8 + 64u];
    const uint4 xr3 = xn[k8 + 96u];
    acc = cohere_dec_bf16_fma8(acc, wr0, xr0);
    acc = cohere_dec_bf16_fma8(acc, wr1, xr1);
    acc = cohere_dec_bf16_fma8(acc, wr2, xr2);
    acc = cohere_dec_bf16_fma8(acc, wr3, xr3);
  }
  for (; k8 < K8; k8 += 32u) {
    const uint4 wr = w_row[k8];
    const uint4 xr = xn[k8];
    acc = cohere_dec_bf16_fma8(acc, wr, xr);
  }
  acc = cohere_dec_reduce_32_ordered(acc);
  if (lane == 0u) {
    y_out[n] = bfloat(acc);
  }
}

// ============================================================================
// 6. Triple-Fused Residual Add + RMSNorm + Stacked Gate/Up GEMV + SwiGLU
//    Grid: (ceil(I / 4), 1, 1), TG: (128, 1, 1), dynamic TG mem = K * 2 bytes.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
cohere_asr_bf16_add_rmsnorm_gate_up_swiglu_m1(
    const device bfloat* h_in [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device bfloat* w_gu [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    device bfloat* act_out [[buffer(5)]],
    constant CohereAsrBf16LinearM1Params& p [[buffer(6)]],
    threadgroup uint4* xn [[threadgroup(0)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_sums[4];

  cohere_dec_bf16_add_rmsnorm_to_tg<true>(
      h_in, delta, norm_w, h_out, xn, tg_sums, p.K, p.eps, tgid_x == 0u, tid, lane, sg);

  const uint I = p.N;
  const uint n = tgid_x * 4u + sg;
  if (n >= I) {
    return;
  }
  const uint K = p.K;
  const uint K8 = K >> 3u;
  const uint K8_unroll = K8 & ~127u;
  const device uint4* wg_row =
      reinterpret_cast<const device uint4*>(w_gu + ulong(n) * ulong(K));
  const device uint4* wu_row =
      reinterpret_cast<const device uint4*>(w_gu + ulong(n + I) * ulong(K));

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  uint k8 = lane;
  for (; k8 < K8_unroll; k8 += 128u) {
    const uint4 wg0 = wg_row[k8];
    const uint4 wg1 = wg_row[k8 + 32u];
    const uint4 wu0 = wu_row[k8];
    const uint4 wu1 = wu_row[k8 + 32u];
    const uint4 xr0 = xn[k8];
    const uint4 xr1 = xn[k8 + 32u];
    acc_g = cohere_dec_bf16_fma8(acc_g, wg0, xr0);
    acc_g = cohere_dec_bf16_fma8(acc_g, wg1, xr1);
    acc_u = cohere_dec_bf16_fma8(acc_u, wu0, xr0);
    acc_u = cohere_dec_bf16_fma8(acc_u, wu1, xr1);

    const uint4 wg2 = wg_row[k8 + 64u];
    const uint4 wg3 = wg_row[k8 + 96u];
    const uint4 wu2 = wu_row[k8 + 64u];
    const uint4 wu3 = wu_row[k8 + 96u];
    const uint4 xr2 = xn[k8 + 64u];
    const uint4 xr3 = xn[k8 + 96u];
    acc_g = cohere_dec_bf16_fma8(acc_g, wg2, xr2);
    acc_g = cohere_dec_bf16_fma8(acc_g, wg3, xr3);
    acc_u = cohere_dec_bf16_fma8(acc_u, wu2, xr2);
    acc_u = cohere_dec_bf16_fma8(acc_u, wu3, xr3);
  }
  for (; k8 < K8; k8 += 32u) {
    const uint4 wg = wg_row[k8];
    const uint4 wu = wu_row[k8];
    const uint4 xr = xn[k8];
    acc_g = cohere_dec_bf16_fma8(acc_g, wg, xr);
    acc_u = cohere_dec_bf16_fma8(acc_u, wu, xr);
  }
  acc_g = cohere_dec_reduce_32_ordered(acc_g);
  acc_u = cohere_dec_reduce_32_ordered(acc_u);
  if (lane == 0u) {
    act_out[n] = bfloat((acc_g * cohere_dec_precise_sigmoid(acc_g)) * acc_u);
  }
}

// ============================================================================
// 7a. Fused Final Add + RMSNorm + Tied LM Head + Stage-1 Pure-SIMD Argmax (M=1)
//     Grid: (num_splits, 1, 1), TG: (128, 1, 1), dynamic TG mem = K * 2 bytes.
//     Zero [1, V] logits DRAM write; matches BF16 logit rounding & deterministic tie-break.
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(128)]] void
cohere_asr_bf16_add_rmsnorm_lm_head_argmax_m1_s1(
    const device bfloat* h_in [[buffer(0)]],
    const device bfloat* delta [[buffer(1)]],
    const device bfloat* norm_w [[buffer(2)]],
    const device bfloat* emb_w [[buffer(3)]],
    device float* partial_vals [[buffer(4)]],
    device uint* partial_idxs [[buffer(5)]],
    constant CohereAsrBf16LmHeadArgmaxM1Params& p [[buffer(6)]],
    threadgroup uint4* xn [[threadgroup(0)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (tgid_x >= p.num_splits) {
    return;
  }
  const uint start = tgid_x * p.rows_per_split;
  if (start >= p.V) {
    if (tid == 0u) {
      partial_vals[tgid_x] = -INFINITY;
      partial_idxs[tgid_x] = 0xFFFFFFFFu;
    }
    return;
  }
  const uint end = min(start + p.rows_per_split, p.V);

  threadgroup float tg_sums[4];
  threadgroup float tg_best_v[4];
  threadgroup uint tg_best_i[4];

  // Phase 1: final add + RMSNorm into SRAM xn (no global h_out write needed).
  cohere_dec_bf16_add_rmsnorm_to_tg<false>(
      h_in, delta, norm_w, nullptr, xn, tg_sums, p.K, p.eps, false, tid, lane, sg);

  // Phase 2: pure-SIMD 4x pipelined dot products across this split's vocab rows.
  const uint K = p.K;
  const uint K8 = K >> 3u;
  const uint K8_unroll = K8 & ~127u;

  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint v = start + sg; v < end; v += 4u) {
    const device uint4* w_row =
        reinterpret_cast<const device uint4*>(emb_w + ulong(v) * ulong(K));
    float acc = 0.0f;
    uint k8 = lane;
    for (; k8 < K8_unroll; k8 += 128u) {
      const uint4 wr0 = w_row[k8];
      const uint4 wr1 = w_row[k8 + 32u];
      const uint4 wr2 = w_row[k8 + 64u];
      const uint4 wr3 = w_row[k8 + 96u];
      const uint4 xr0 = xn[k8];
      const uint4 xr1 = xn[k8 + 32u];
      const uint4 xr2 = xn[k8 + 64u];
      const uint4 xr3 = xn[k8 + 96u];
      acc = cohere_dec_bf16_fma8(acc, wr0, xr0);
      acc = cohere_dec_bf16_fma8(acc, wr1, xr1);
      acc = cohere_dec_bf16_fma8(acc, wr2, xr2);
      acc = cohere_dec_bf16_fma8(acc, wr3, xr3);
    }
    for (; k8 < K8; k8 += 32u) {
      const uint4 wr = w_row[k8];
      const uint4 xr = xn[k8];
      acc = cohere_dec_bf16_fma8(acc, wr, xr);
    }
    acc = cohere_dec_reduce_32_ordered(acc);
    if (lane == 0u) {
      const float val = float(bfloat(acc));
      if (best_i == 0xFFFFFFFFu || val > best_v || (val == best_v && v < best_i)) {
        best_v = val;
        best_i = v;
      }
    }
  }

  if (lane == 0u) {
    tg_best_v[sg] = best_v;
    tg_best_i[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float bv = tg_best_v[0];
    uint bi = tg_best_i[0];
#pragma unroll
    for (uint s = 1u; s < 4u; ++s) {
      const float ov = tg_best_v[s];
      const uint oi = tg_best_i[s];
      if (oi != 0xFFFFFFFFu &&
          (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    partial_vals[tgid_x] = bv;
    partial_idxs[tgid_x] = bi;
  }
}

// ============================================================================
// 7b. Standalone 2-Stage Parallel Argmax (Stage 1 + Shared Stage 2)
//     Stage 1: Grid (num_splits, min(rows, 65535), 1), TG (256, 1, 1)
//     Stage 2: Grid (min(rows, 65535), 1, 1), TG (64, 1, 1)
// ============================================================================

template <typename T>
[[max_total_threads_per_threadgroup(256)]]
kernel void cohere_asr_argmax_2stage_s1_impl(
    const device T* x [[buffer(0)]],
    device float* partial_vals [[buffer(1)]],
    device uint* partial_idxs [[buffer(2)]],
    constant CohereAsrArgmax2StageParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 tpg [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint split = tgid.x;
  if (split >= p.num_splits) {
    return;
  }
  const uint start = split * p.rows_per_split;
  const uint end = min(start + p.rows_per_split, p.V);

  threadgroup float tg_v[8];
  threadgroup uint tg_i[8];

  for (ulong row = ulong(tgid.y); row < p.rows; row += ulong(tpg.y)) {
    const device T* row_ptr = x + row * ulong(p.V);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint idx = start + tid; idx < end; idx += 256u) {
      const float val = float(row_ptr[idx]);
      if (best_i == 0xFFFFFFFFu || val > best_v ||
          (val == best_v && idx < best_i)) {
        best_v = val;
        best_i = idx;
      }
    }
    cohere_dec_argmax_simd_reduce32(best_v, best_i);
    if (lane == 0u) {
      tg_v[sg] = best_v;
      tg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      float bv = (lane < 8u) ? tg_v[lane] : -INFINITY;
      uint bi = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
      cohere_dec_argmax_simd_reduce8(bv, bi);
      if (lane == 0u) {
        const ulong slot = row * ulong(p.num_splits) + ulong(split);
        partial_vals[slot] = bv;
        partial_idxs[slot] = bi;
      }
    }
    if (row + ulong(tpg.y) < p.rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

template [[host_name("cohere_asr_argmax_2stage_s1_bf16")]]
kernel void cohere_asr_argmax_2stage_s1_impl<bfloat>(
    const device bfloat*, device float*, device uint*,
    constant CohereAsrArgmax2StageParams&, uint2, uint2, uint, uint, uint);

template [[host_name("cohere_asr_argmax_2stage_s1_f16")]]
kernel void cohere_asr_argmax_2stage_s1_impl<half>(
    const device half*, device float*, device uint*,
    constant CohereAsrArgmax2StageParams&, uint2, uint2, uint, uint, uint);

template [[host_name("cohere_asr_argmax_2stage_s1_f32")]]
kernel void cohere_asr_argmax_2stage_s1_impl<float>(
    const device float*, device float*, device uint*,
    constant CohereAsrArgmax2StageParams&, uint2, uint2, uint, uint, uint);

[[kernel, max_total_threads_per_threadgroup(64)]] void
cohere_asr_argmax_2stage_s2(
    const device float* partial_vals [[buffer(0)]],
    const device uint* partial_idxs [[buffer(1)]],
    device uint* out_u32 [[buffer(2)]],
    constant CohereAsrArgmax2StageParams& p [[buffer(3)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint tpg_x [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_v[2];
  threadgroup uint tg_i[2];

  for (ulong row = ulong(tgid_x); row < p.rows; row += ulong(tpg_x)) {
    const ulong base = row * ulong(p.num_splits);
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint s = tid; s < p.num_splits; s += 64u) {
      const float val = partial_vals[base + ulong(s)];
      const uint idx = partial_idxs[base + ulong(s)];
      if (idx != 0xFFFFFFFFu &&
          (best_i == 0xFFFFFFFFu || val > best_v ||
           (val == best_v && idx < best_i))) {
        best_v = val;
        best_i = idx;
      }
    }
    cohere_dec_argmax_simd_reduce32(best_v, best_i);
    if (lane == 0u) {
      tg_v[sg] = best_v;
      tg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
      float bv = tg_v[0];
      uint bi = tg_i[0];
      const float ov = tg_v[1];
      const uint oi = tg_i[1];
      if (oi != 0xFFFFFFFFu &&
          (bi == 0xFFFFFFFFu || ov > bv || (ov == bv && oi < bi))) {
        bi = oi;
      }
      out_u32[row] = (bi == 0xFFFFFFFFu) ? 0u : bi;
    }
    if (row + ulong(tpg_x) < p.rows) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

// ============================================================================
// 8. Fused M=1 D=128 BF16 SDPA (+ Optional Per-Head Q RMSNorm)
//    - `cohere_asr_sdpa_m1_bf16_bn8`:  Grid (H, 1, 1), TG (256, 1, 1)  (8 SGs, k_len <= 64)
//    - `cohere_asr_sdpa_m1_bf16_bn32`: Grid (H, 1, 1), TG (1024, 1, 1) (32 SGs, k_len > 64)
//    1 single threadgroup_barrier, 0 allocas, log2-space fast::exp2 online softmax.
//    Reads preallocated KV slabs directly via k_head_stride4 / v_head_stride4
//    and writes contiguous [1, 1, H * 128] output (no transpose/reshape).
// ============================================================================

template <uint BN>
inline void cohere_asr_sdpa_m1_bf16_body(
    const device bfloat* q_in,
    const device bfloat* k_in,
    const device bfloat* v_in,
    const device bfloat* q_norm_w,
    device bfloat* out,
    constant CohereAsrSdpaM1Bf16Params& p,
    threadgroup float* sg_m,
    threadgroup float* sg_l,
    threadgroup float4 (*sg_o)[32],
    uint tgid_x,
    uint lane,
    uint sg) {
  const uint h = tgid_x;
  if (h >= p.H) {
    return;
  }

  const device bfloat4* q4 = reinterpret_cast<const device bfloat4*>(q_in);
  const device bfloat4* k4 = reinterpret_cast<const device bfloat4*>(k_in);
  const device bfloat4* v4 = reinterpret_cast<const device bfloat4*>(v_in);
  device bfloat4* out4 = reinterpret_cast<device bfloat4*>(out);

  // Phase 0: Every SG loads the 256B L1-hot head query directly (0 barrier)
  // and pre-scales into log2 space (scale * log2(e)) for hardware fast::exp2.
  float4 qv = float4(q4[ulong(h) * 32ul + ulong(lane)]);
  if (p.has_q_norm != 0u) {
    const device bfloat4* w4 = reinterpret_cast<const device bfloat4*>(q_norm_w);
    const bfloat4 wv = w4[lane];
    const float4 sq = qv * qv;
    const float acc = simd_sum(((sq.x + sq.y) + sq.z) + sq.w);
    const float inv = metal::precise::rsqrt(acc / 128.0f + p.eps);
    qv = float4(bfloat4(bfloat4(qv * inv) * wv));
  }
  qv *= p.scale * 1.4426950408889634f;

  // Phase 1: BN SGs stride over KV positions (t = sg, sg + BN, ...).
  // `score` and `m` are identical across all 32 lanes (SIMD-uniform), so the
  // online softmax branch has zero divergence and runs only 1 fast::exp2/step.
  const uint kv_h = h / p.gqa_factor;
  const device bfloat4* k_head = k4 + ulong(kv_h) * p.k_head_stride4;
  const device bfloat4* v_head = v4 + ulong(kv_h) * p.v_head_stride4;

  float m = -INFINITY;
  float l = 0.0f;
  float4 o_acc = float4(0.0f);

  const uint k_len = p.k_len;
  for (uint t = sg; t < k_len; t += BN) {
    const ulong tok_off = ulong(t) * 32ul + ulong(lane);
    const float4 kv = float4(k_head[tok_off]);
    const float4 vv = float4(v_head[tok_off]);
    const float4 prod = qv * kv;
    const float score = simd_sum(((prod.x + prod.y) + prod.z) + prod.w);

    if (score > m) {
      if (m == -INFINITY) {
        l = 1.0f;
        o_acc = vv;
      } else {
        const float alpha = metal::fast::exp2(m - score);
        l = l * alpha + 1.0f;
        o_acc = o_acc * alpha + vv;
      }
      m = score;
    } else {
      const float beta = (m == -INFINITY && score == -INFINITY)
          ? 0.0f
          : metal::fast::exp2(score - m);
      l += beta;
      o_acc += vv * beta;
    }
  }

  // Phase 2: 1 single threadgroup_barrier to merge all BN SGs.
  if (lane == 0u) {
    sg_m[sg] = m;
    sg_l[sg] = l;
  }
  sg_o[sg][lane] = o_acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float my_m = (lane < BN) ? sg_m[lane] : -INFINITY;
    const float my_l = (lane < BN) ? sg_l[lane] : 0.0f;
    const float m_max = simd_max(my_m);
    const float my_e = (lane < BN && my_m != -INFINITY && my_l > 0.0f)
        ? metal::fast::exp2(my_m - m_max)
        : 0.0f;
    const float l_tot = simd_sum(my_e * my_l);
    const float my_scale = (l_tot > 0.0f) ? (my_e / l_tot) : 0.0f;

    float4 o_tot = float4(0.0f);
#pragma unroll
    for (uint s = 0u; s < BN; ++s) {
      const float w = simd_shuffle(my_scale, s);
      o_tot += sg_o[s][lane] * w;
    }
    out4[ulong(h) * 32ul + ulong(lane)] = bfloat4(o_tot);
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
cohere_asr_sdpa_m1_bf16_bn8(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device bfloat* q_norm_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant CohereAsrSdpaM1Bf16Params& p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_m[8];
  threadgroup float sg_l[8];
  threadgroup float4 sg_o[8][32];
  cohere_asr_sdpa_m1_bf16_body<8u>(
      q_in, k_in, v_in, q_norm_w, out, p, sg_m, sg_l, sg_o, tgid_x, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void
cohere_asr_sdpa_m1_bf16_bn32(
    const device bfloat* q_in [[buffer(0)]],
    const device bfloat* k_in [[buffer(1)]],
    const device bfloat* v_in [[buffer(2)]],
    const device bfloat* q_norm_w [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    constant CohereAsrSdpaM1Bf16Params& p [[buffer(5)]],
    uint tgid_x [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sg_m[32];
  threadgroup float sg_l[32];
  threadgroup float4 sg_o[32][32];
  cohere_asr_sdpa_m1_bf16_body<32u>(
      q_in, k_in, v_in, q_norm_w, out, p, sg_m, sg_l, sg_o, tgid_x, lane, sg);
}
