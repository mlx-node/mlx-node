// AOT Batched Multi-Lane GDN Decode, Deferred-Fold Chain Verify & Tree Verify
// kernels for Qwen4 (`qwen4_exp`: Flash-Next `(16, 48)` & Qwen4-35B `(16, 32)`).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Bit-exact Qwen4 GDN math contract (matches `gdn_complete.metal.inc` bit-for-bit):
//   - Conv1d (KC in 2..=8): `#pragma clang fp contract(off)` + `reassociate(off)`,
//     `c = (float(x) * float(w)) + c` in tap order 0..KC; `raw = bfloat(c)`;
//     `activated = raw * precise_sigmoid_bf16(raw)`.
//   - Q/K L2 norm: `divisor = metal::precise::sqrt(total + 1e-6f)`;
//     `normalized = bfloat(v / divisor)`;
//     `q = float(bfloat(normalized * bfloat(0.08838834764831845f)))`;
//     `k = float(normalized)`.
//   - Key-head map: `hk = tiled_heads ? (hv % HK) : (hv / (HV / HK))`.
//   - Gates (FP32): `softplus = max(ax, 0) + log1p(precise::exp(-abs(ax)))`;
//     `decay = precise::exp(softplus * scale[hv])`;
//     `beta = precise_sigmoid_f32(b[hv])` (FP32, NOT BF16).
//   - Recurrence: FP32 state [L, HV, 128, 128], 4 value rows per SIMD group.
//   - Output norm + gate: `divisor = metal::precise::sqrt(total / 128.0f + eps)`;
//     `n = bfloat((v / divisor) * norm_w[d])`;
//     `out = bfloat(float(n) * gate(z))` (sigmoid gate for Flash-Next; silu optional).
//
// Kernels:
//   1. `qwen4_gdn_decode_batch` + `qwen4_gdn_decode_batch_split`:
//      AOT single-step multi-lane / solo decode across M1-M5+ (replaces JIT complete_gdn).
//   2. `qwen4_gdn_verify_batch_deferred` + `_split` + `qwen4_gdn_replay_settle`:
//      Multi-lane deferred-fold 1D verify & lazy settle; supports both contiguous
//      `prev_keep` (i32 count) and arbitrary `prev_path_mask` (u32 bitmask, WS3).
//   3. `qwen4_gdn_verify_tree_deferred` + `_split`:
//      WS3 solo verify tree (T <= 16) using Splash's backward `gdn_decode_transform`
//      for zero state copies + exact `conv_taps` + deferred `prev_path_mask` settle.
//   4. `qwen4_gdn_rms_gate`:
//      Pass-2 RMSNorm + sigmoid/silu gate for all split-V kernels.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct GdnVerifyBatchParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float    eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (1=u32 bitmask, 0=i32 count); bit 1: silu_gate (0=sigmoid, 1=silu)
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t _pad0;
};
static_assert(sizeof(GdnVerifyBatchParams) == 64, "GdnVerifyBatchParams ABI");

struct GdnVerifyBatchLanesParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float    eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (always 1); bit 1: silu_gate (0=sigmoid, 1=silu)
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t write_state_mask;
  int32_t  row_offsets[5];
  int32_t  prev_row_offsets[4];
  uint32_t prev_masks[4];
  uint32_t conv_in_lane_idx[4];
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t conv_out_lane_offset;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(GdnVerifyBatchLanesParams) == 144, "GdnVerifyBatchLanesParams ABI");

struct GdnVerifyTreeLanesParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float    eps;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (always 1); bit 1: silu_gate (0=sigmoid, 1=silu)
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t prev_qkv_stride_t;
  uint32_t write_state_mask;
  int32_t  row_offsets[5];
  int32_t  prev_row_offsets[4];
  uint32_t prev_masks[4];
  uint32_t conv_in_lane_idx[4];
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t conv_out_lane_offset;
  uint32_t _pad1;
  uint32_t _pad2;
  // Inline multi-lane verify-tree topology (T_tot <= 32, per-lane T_l <= 16, kc <= 8):
  //   - tree_ancestors[global_row]: local per-lane 16-bit ancestor bitmask (bit j set iff j <= local_row is ancestor).
  //   - conv_taps[global_row * kc + j]: local tap index (< 0 -> conv_y_buf[hist_len + tap], >= 0 -> qkv[row_start + tap]).
  uint16_t tree_ancestors[32];
  int8_t   conv_taps[32 * 8];
};
static_assert(sizeof(GdnVerifyTreeLanesParams) == 464, "GdnVerifyTreeLanesParams ABI");

struct GdnReplaySettleParams {
  uint32_t num_lanes;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (1=u32 bitmask, 0=i32 count)
  uint32_t hk;
  uint32_t hv;
  uint32_t prev_qkv_stride_t;
  uint32_t _pad0;
};

struct GdnDecodeBatchParams {
  uint32_t num_lanes;
  uint32_t kc;
  uint32_t tiled_heads;
  float    eps;
  uint32_t v_splits;
  uint32_t hk;
  uint32_t hv;
  uint32_t qkv_stride_t;
  uint32_t z_stride_t;
  uint32_t a_stride_t;
  uint32_t b_stride_t;
  uint32_t _pad0;
};
static_assert(sizeof(GdnDecodeBatchParams) == 48, "GdnDecodeBatchParams ABI");

// Matches MLX `bf16_math.h` + `precise_sigmoid.metal.inc` for T = bfloat.
inline bfloat qwen4_precise_sigmoid_bf16(bfloat x) {
  bfloat ax = bfloat(metal::abs(float(x)));
  bfloat ex = bfloat(metal::precise::exp(float(ax)));
  bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}

// Matches `precise_sigmoid.metal.inc` for T = float.
inline float qwen4_precise_sigmoid_f32(float x) {
  float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

// Matches MLX `utils.h::log1p(float)` bit-for-bit under MLX JIT's
// `MTLMathModeSafe` + default `MTLMathFloatingPointFunctionsFast`.
inline float qwen4_log1p(float x) {
  float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::infinity()) {
    return metal::numeric_limits<float>::infinity();
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::fast::log(xp1) / (xp1 - 1.0f));
}

// Decode a lane's prior-step accepted node bitmask:
//   - prev_is_mask == 0: `raw_val` is an int32 count `pk` -> `(1u << pk) - 1u`.
//   - prev_is_mask != 0: `raw_val` is already a uint32 bitmask of accepted nodes.
inline uint qwen4_decode_prev_mask(int raw_val, uint flags) {
  if ((flags & 1u) != 0u) {
    return as_type<uint>(raw_val);
  }
  if (raw_val <= 0) {
    return 0u;
  }
  if (raw_val >= 32) {
    return ~0u;
  }
  return (1u << uint(raw_val)) - 1u;
}

// Return the `k`-th set bit index (ascending) in `mask` (Splash `splash_path_row`).
inline uint qwen4_path_row(uint mask, uint k) {
  uint rem = mask;
  for (uint i = 0u; i < k; ++i) {
    rem &= rem - 1u;
  }
  return ctz(rem);
}

// ============================================================================
// 1. AOT Multi-Lane / Solo Batched GDN Decode (`qwen4_gdn_decode_batch` + `_split`)
//    Bit-exact match to `gdn_complete.metal.inc` across L >= 1 lanes & M1-M5+!
// ============================================================================

[[kernel]] void qwen4_gdn_decode_batch(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* a [[buffer(2)]],
    const device float* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    const device float* norm_w [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device bfloat* conv_in [[buffer(9)]],
    device bfloat* out [[buffer(10)]],
    device float* state_out [[buffer(11)]],
    device bfloat* conv_out [[buffer(12)]],
    constant GdnDecodeBatchParams& params [[buffer(13)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = (ulong(l) * ulong(HV) + ulong(hv)) * 4096ul;
  // Prefetch all 4 FP32 state rows before conv1d so DRAM latency overlaps conv + Q/K/V/L2Norm.
  float4 sv0 = s_in4[state_base4 + ulong(sg * 4u + 0u) * 32ul + ulong(lane)];
  float4 sv1 = s_in4[state_base4 + ulong(sg * 4u + 1u) * 32ul + ulong(lane)];
  float4 sv2 = s_in4[state_base4 + ulong(sg * 4u + 2u) * 32ul + ulong(lane)];
  float4 sv3 = s_in4[state_base4 + ulong(sg * 4u + 3u) * 32ul + ulong(lane)];

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];
  alignas(16) threadgroup bfloat y_shared[128];

  const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
  const ulong qkv_base = ulong(l) * ulong(params.qkv_stride_t);

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const uint ch0 = vec * 128u + lane * 4u;
    float values[4];
    float total = 0.0f;
    if (kc == 4u && (params.qkv_stride_t & 3u) == 0u) {
      const bfloat4 x_new4 =
          *reinterpret_cast<const device bfloat4*>(qkv + qkv_base + ulong(ch0));
      const bfloat4 h0 =
          *reinterpret_cast<const device bfloat4*>(conv_in + conv_lane_base + ulong(ch0));
      const bfloat4 h1 =
          *reinterpret_cast<const device bfloat4*>(conv_in + conv_lane_base + ulong(W) + ulong(ch0));
      const bfloat4 h2 =
          *reinterpret_cast<const device bfloat4*>(conv_in + conv_lane_base + 2ul * ulong(W) + ulong(ch0));
      if (sg == 2u || owns_hk) {
        *reinterpret_cast<device bfloat4*>(conv_out + conv_lane_base + ulong(ch0)) = h1;
        *reinterpret_cast<device bfloat4*>(conv_out + conv_lane_base + ulong(W) + ulong(ch0)) = h2;
        *reinterpret_cast<device bfloat4*>(conv_out + conv_lane_base + 2ul * ulong(W) + ulong(ch0)) = x_new4;
      }
      const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
      const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
      const float h0a[4] = {float(h0.x), float(h0.y), float(h0.z), float(h0.w)};
      const float h1a[4] = {float(h1.x), float(h1.y), float(h1.z), float(h1.w)};
      const float h2a[4] = {float(h2.x), float(h2.y), float(h2.z), float(h2.w)};
      const float xna[4] = {float(x_new4.x), float(x_new4.y), float(x_new4.z), float(x_new4.w)};
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          c = (h0a[i] * w_arr[i].x) + c;
          c = (h1a[i] * w_arr[i].y) + c;
          c = (h2a[i] * w_arr[i].z) + c;
          c = (xna[i] * w_arr[i].w) + c;
        }
        bfloat raw = bfloat(c);
        bfloat sig = qwen4_precise_sigmoid_bf16(raw);
        bfloat activated = raw * sig;
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        const uint ch = ch0 + i;
        const bfloat x_new = qkv[qkv_base + ulong(ch)];
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0u; j < kc; ++j) {
            float x_val = float(j + 1u == kc
                                    ? x_new
                                    : conv_in[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)]);
            float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
            c = product + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat sig = qwen4_precise_sigmoid_bf16(raw);
        bfloat activated = raw * sig;
        values[i] = float(activated);
        total += values[i] * values[i];
        if (sg == 2u || owns_hk) {
          for (uint j = 0u; j < hist_len; ++j) {
            conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] =
                (j + 1u == hist_len)
                    ? x_new
                    : conv_in[conv_lane_base + ulong(j + 1u) * ulong(W) + ulong(ch)];
          }
        }
      }
    }
    if (sg < 2u) {
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total + 1e-6f);
      float4 out4;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat(values[i] / divisor);
        out4[i] = (sg == 0u)
            ? float(bfloat(normalized * bfloat(0.08838834764831845f)))
            : float(normalized);
      }
      if (sg == 0u) {
        reinterpret_cast<threadgroup float4*>(q_shared)[lane] = out4;
      } else {
        reinterpret_cast<threadgroup float4*>(k_shared)[lane] = out4;
      }
    } else {
      reinterpret_cast<threadgroup float4*>(v_shared)[lane] =
          float4(values[0], values[1], values[2], values[3]);
    }
  } else if (sg == 3u && lane == 0u) {
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    float ax = a[ulong(l) * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    gates[0] = metal::precise::exp(softplus * scale[hv]);
    gates[1] = qwen4_precise_sigmoid_f32(b[ulong(l) * b_st + ulong(hv)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float decay = gates[0];
  const float beta = gates[1];
  const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
  const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];

  float4 sv[4] = {sv0, sv1, sv2, sv3};
  float memory[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    sv[r] = sv[r] * decay;
    float m = 0.0f;
    m += sv[r].x * k4.x;
    m += sv[r].y * k4.y;
    m += sv[r].z * k4.z;
    m += sv[r].w * k4.w;
    memory[r] = m;
  }
  float delta[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    memory[r] = simd_sum(memory[r]);
    delta[r] = (v_shared[sg * 4u + r] - memory[r]) * beta;
  }
  float result[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = sg * 4u + r;
    sv[r] = sv[r] + k4 * delta[r];
    float acc = 0.0f;
    acc += sv[r].x * q4.x;
    acc += sv[r].y * q4.y;
    acc += sv[r].z * q4.z;
    acc += sv[r].w * q4.w;
    result[r] = acc;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    result[r] = simd_sum(result[r]);
  }
  if (lane == 0u) {
    reinterpret_cast<threadgroup bfloat4*>(y_shared)[sg] =
        bfloat4(bfloat(result[0]), bfloat(result[1]), bfloat(result[2]), bfloat(result[3]));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const bfloat4 yv = reinterpret_cast<const threadgroup bfloat4*>(y_shared)[lane];
    const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
    float total = 0.0f;
    total += values[0] * values[0];
    total += values[1] * values[1];
    total += values[2] * values[2];
    total += values[3] * values[3];
    total = simd_sum(total);
    const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
    const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
    const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
    const ulong obase4 = (ulong(l) * ulong(HV) + ulong(hv)) * 32ul;
    const ulong zbase = ulong(l) * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
    bfloat out_vals[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
      out_vals[i] =
          bfloat(float(normalized) *
                 qwen4_precise_sigmoid_f32(float(z[zbase + ulong(i)])));
    }
    reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
        bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
  }
}

[[kernel]] void qwen4_gdn_decode_batch_split(
    const device bfloat* qkv [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    const device float* dt [[buffer(5)]],
    const device float* state_in [[buffer(6)]],
    const device bfloat* conv_in [[buffer(7)]],
    device bfloat* y_tmp [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    device bfloat* conv_out [[buffer(10)]],
    constant GdnDecodeBatchParams& params [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];

  const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
  const ulong qkv_base = ulong(l) * ulong(params.qkv_stride_t);

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    float values[4];
    float total = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      const uint ch = vec * 128u + lane * 4u + i;
      const bfloat x_new = qkv[qkv_base + ulong(ch)];
      float c = 0.0f;
      {
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        for (uint j = 0u; j < kc; ++j) {
          float x_val = float(j + 1u == kc
                                  ? x_new
                                  : conv_in[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)]);
          float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
          c = product + c;
        }
      }
      bfloat raw = bfloat(c);
      bfloat sig = qwen4_precise_sigmoid_bf16(raw);
      bfloat activated = raw * sig;
      values[i] = float(activated);
      total += values[i] * values[i];
      if (is_primary && (sg == 2u || owns_hk)) {
        for (uint j = 0u; j < hist_len; ++j) {
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] =
              (j + 1u == hist_len)
                  ? x_new
                  : conv_in[conv_lane_base + ulong(j + 1u) * ulong(W) + ulong(ch)];
        }
      }
    }
    if (sg < 2u) {
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total + 1e-6f);
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat(values[i] / divisor);
        if (sg == 0u) {
          q_shared[lane * 4u + i] =
              float(bfloat(normalized * bfloat(0.08838834764831845f)));
        } else {
          k_shared[lane * 4u + i] = float(normalized);
        }
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        v_shared[lane * 4u + i] = values[i];
      }
    }
  }

  if (sg == 0u && lane == 0u) {
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    float ax = a[ulong(l) * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    gates[0] = metal::precise::exp(softplus * scale[hv]);
    gates[1] = qwen4_precise_sigmoid_f32(b[ulong(l) * b_st + ulong(hv)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = (ulong(l) * ulong(HV) + ulong(hv)) * 4096ul;
  const float decay = gates[0];
  const float beta = gates[1];
  const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
  const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];

  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }
  float memory[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    sv[r] = sv[r] * decay;
    float m = 0.0f;
    m += sv[r].x * k4.x;
    m += sv[r].y * k4.y;
    m += sv[r].z * k4.z;
    m += sv[r].w * k4.w;
    memory[r] = m;
  }
  float delta[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    memory[r] = simd_sum(memory[r]);
    delta[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * beta;
  }
  float result[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = sv[r] + k4 * delta[r];
    float acc = 0.0f;
    acc += sv[r].x * q4.x;
    acc += sv[r].y * q4.y;
    acc += sv[r].z * q4.z;
    acc += sv[r].w * q4.w;
    result[r] = acc;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    result[r] = simd_sum(result[r]);
  }
  const ulong ybase4 = (ulong(l) * ulong(HV) + ulong(hv)) * 32ul;
  if (lane == 0u) {
    reinterpret_cast<device bfloat4*>(y_tmp)[ybase4 + ulong((v_base >> 2u) + sg)] =
        bfloat4(bfloat(result[0]), bfloat(result[1]), bfloat(result[2]), bfloat(result[3]));
  }
}

// ============================================================================
// 2. Multi-Lane Deferred-Fold 1D Chain Verify (`prev_keep` OR `prev_path_mask`)
// ============================================================================

[[kernel]] void qwen4_gdn_verify_batch_deferred(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* a [[buffer(2)]],
    const device float* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    const device float* norm_w [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device bfloat* conv_in [[buffer(9)]],
    const device bfloat* prev_qkv [[buffer(10)]],
    const device bfloat* prev_k [[buffer(11)]],
    const device bfloat* prev_v [[buffer(12)]],
    const device float* prev_g [[buffer(13)]],
    const device float* prev_beta [[buffer(14)]],
    const device int* row_offsets [[buffer(15)]],
    const device int* prev_row_offsets [[buffer(16)]],
    const device int* prev_keep [[buffer(17)]],
    device bfloat* out [[buffer(18)]],
    device float* state_out [[buffer(19)]],
    device bfloat* conv_out [[buffer(20)]],
    device bfloat* k_tape [[buffer(21)]],
    device bfloat* v_tape [[buffer(22)]],
    device float* g_tape [[buffer(23)]],
    device float* beta_tape [[buffer(24)]],
    constant GdnVerifyBatchParams& params [[buffer(25)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];
  alignas(16) threadgroup bfloat y_shared[128];
  threadgroup bfloat conv_ring[7][384];

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = (ulong(l) * ulong(HV) + ulong(hv)) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  // Phase 1: Fold arbitrary prior accepted path (`prev_path_mask` or contiguous `prev_keep`).
  const uint pmask = qwen4_decode_prev_mask(prev_keep[l], params.flags);
  const uint pk = popcount(pmask);
  const int p_start = prev_row_offsets[l];
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint step_idx = ctz(rem);
    const ulong prow = ulong(p_start) + ulong(step_idx);
    if (sg == 0u) {
      const ulong kbase = (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        k_shared[lane * 4u + i] = float(prev_k[kbase + ulong(i)]);
      }
      if (lane == 0u) {
        gates[0] = prev_g[prow * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[prow * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        v_shared[lane * 4u + i] = float(prev_v[vbase + ulong(i)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = sg * 4u + r;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
    for (uint i = 0; i < 4u; ++i) {
      const uint col = sg * 128u + lane * 4u + i;
      const uint ch = vec * 128u + lane * 4u + i;
      for (uint j = 0; j < hist_len; ++j) {
        const uint src = pk + j;
        bfloat val;
        if (src < hist_len) {
          val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
        } else {
          const uint rel = qwen4_path_row(pmask, src - hist_len);
          const ulong prow = ulong(p_start) + ulong(rel);
          val = prev_qkv[prow * ulong(params.prev_qkv_stride_t) + ulong(ch)];
        }
        conv_ring[j][col] = val;
        if (sg == 2u || owns_hk) {
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }

  const int row_start = row_offsets[l];
  const int row_end = row_offsets[l + 1u];
  for (int cur = row_start; cur < row_end; ++cur) {
    const ulong cur_row = ulong(cur);
    if (sg < 3u) {
      const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
      float values[4];
      float total = 0.0f;
      for (uint i = 0; i < 4u; ++i) {
        const uint col = sg * 128u + lane * 4u + i;
        const uint ch = vec * 128u + lane * 4u + i;
        const bfloat x_new = qkv[cur_row * ulong(params.qkv_stride_t) + ulong(ch)];
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0; j < kc; ++j) {
            float x_val = float(j + 1u == kc ? x_new : conv_ring[j][col]);
            float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
            c = product + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat sig = qwen4_precise_sigmoid_bf16(raw);
        bfloat activated = raw * sig;
        values[i] = float(activated);
        total += values[i] * values[i];

        for (uint j = 0; j + 1u < hist_len; ++j) {
          conv_ring[j][col] = conv_ring[j + 1u][col];
        }
        if (hist_len > 0u) {
          conv_ring[hist_len - 1u][col] = x_new;
        }
      }
      if (sg < 2u) {
        total = simd_sum(total);
        float divisor = metal::precise::sqrt(total + 1e-6f);
        for (uint i = 0; i < 4u; ++i) {
          bfloat normalized = bfloat(values[i] / divisor);
          if (sg == 0u) {
            q_shared[lane * 4u + i] =
                float(bfloat(normalized * bfloat(0.08838834764831845f)));
          } else {
            k_shared[lane * 4u + i] = float(normalized);
            if (owns_hk) {
              k_tape[(cur_row * ulong(HK) + ulong(hk)) * 128ul +
                     ulong(lane * 4u + i)] = normalized;
            }
          }
        }
      } else {
        for (uint i = 0; i < 4u; ++i) {
          v_shared[lane * 4u + i] = values[i];
          v_tape[(cur_row * ulong(HV) + ulong(hv)) * 128ul +
                 ulong(lane * 4u + i)] = bfloat(values[i]);
        }
      }
    }

    if (sg == 0u && lane == 0u) {
      const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
      const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
      float ax = a[cur_row * a_st + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * b_st + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
      beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];
    float acc[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      acc[r] = m;
    }
    float delta[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[sg * 4u + r] - acc[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * delta[r];
      float yacc = 0.0f;
      yacc += sv[r].x * q4.x;
      yacc += sv[r].y * q4.y;
      yacc += sv[r].z * q4.z;
      yacc += sv[r].w * q4.w;
      acc[r] = yacc;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
      reinterpret_cast<threadgroup bfloat4*>(y_shared)[sg] =
          bfloat4(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const bfloat4 yv = reinterpret_cast<const threadgroup bfloat4*>(y_shared)[lane];
      const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
      float total = 0.0f;
      total += values[0] * values[0];
      total += values[1] * values[1];
      total += values[2] * values[2];
      total += values[3] * values[3];
      total = simd_sum(total);
      const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
      const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
      const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
      const ulong obase4 = (cur_row * ulong(HV) + ulong(hv)) * 32ul;
      const ulong zbase = cur_row * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
      bfloat out_vals[4];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
        out_vals[i] =
            bfloat(float(normalized) *
                   qwen4_precise_sigmoid_f32(float(z[zbase + ulong(i)])));
      }
      reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
          bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel]] void qwen4_gdn_verify_batch_deferred_split(
    const device bfloat* qkv [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    const device float* dt [[buffer(5)]],
    const device float* state_in [[buffer(6)]],
    const device bfloat* conv_in [[buffer(7)]],
    const device bfloat* prev_qkv [[buffer(8)]],
    const device bfloat* prev_k [[buffer(9)]],
    const device bfloat* prev_v [[buffer(10)]],
    const device float* prev_g [[buffer(11)]],
    const device float* prev_beta [[buffer(12)]],
    const device int* row_offsets [[buffer(13)]],
    const device int* prev_row_offsets [[buffer(14)]],
    const device int* prev_keep [[buffer(15)]],
    device bfloat* y_tmp [[buffer(16)]],
    device float* state_out [[buffer(17)]],
    device bfloat* conv_out [[buffer(18)]],
    device bfloat* k_tape [[buffer(19)]],
    device bfloat* v_tape [[buffer(20)]],
    device float* g_tape [[buffer(21)]],
    device float* beta_tape [[buffer(22)]],
    constant GdnVerifyBatchParams& params [[buffer(23)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];
  threadgroup bfloat conv_ring[7][384];

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = (ulong(l) * ulong(HV) + ulong(hv)) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  const uint pmask = qwen4_decode_prev_mask(prev_keep[l], params.flags);
  const uint pk = popcount(pmask);
  const int p_start = prev_row_offsets[l];
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint step_idx = ctz(rem);
    const ulong prow = ulong(p_start) + ulong(step_idx);
    if (sg == 0u) {
      const ulong kbase = (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        k_shared[lane * 4u + i] = float(prev_k[kbase + ulong(i)]);
      }
      if (lane == 0u) {
        gates[0] = prev_g[prow * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[prow * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        v_shared[lane * 4u + i] = float(prev_v[vbase + ulong(i)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
    for (uint i = 0; i < 4u; ++i) {
      const uint col = sg * 128u + lane * 4u + i;
      const uint ch = vec * 128u + lane * 4u + i;
      for (uint j = 0; j < hist_len; ++j) {
        const uint src = pk + j;
        bfloat val;
        if (src < hist_len) {
          val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
        } else {
          const uint rel = qwen4_path_row(pmask, src - hist_len);
          const ulong prow = ulong(p_start) + ulong(rel);
          val = prev_qkv[prow * ulong(params.prev_qkv_stride_t) + ulong(ch)];
        }
        conv_ring[j][col] = val;
        if (is_primary && (sg == 2u || owns_hk)) {
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }

  const int row_start = row_offsets[l];
  const int row_end = row_offsets[l + 1u];
  for (int cur = row_start; cur < row_end; ++cur) {
    const ulong cur_row = ulong(cur);
    if (sg < 3u) {
      const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
      float values[4];
      float total = 0.0f;
      for (uint i = 0; i < 4u; ++i) {
        const uint col = sg * 128u + lane * 4u + i;
        const uint ch = vec * 128u + lane * 4u + i;
        const bfloat x_new = qkv[cur_row * ulong(params.qkv_stride_t) + ulong(ch)];
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0; j < kc; ++j) {
            float x_val = float(j + 1u == kc ? x_new : conv_ring[j][col]);
            float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
            c = product + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat sig = qwen4_precise_sigmoid_bf16(raw);
        bfloat activated = raw * sig;
        values[i] = float(activated);
        total += values[i] * values[i];

        for (uint j = 0; j + 1u < hist_len; ++j) {
          conv_ring[j][col] = conv_ring[j + 1u][col];
        }
        if (hist_len > 0u) {
          conv_ring[hist_len - 1u][col] = x_new;
        }
      }
      if (sg < 2u) {
        total = simd_sum(total);
        float divisor = metal::precise::sqrt(total + 1e-6f);
        bfloat knorm[4];
        for (uint i = 0; i < 4u; ++i) {
          bfloat normalized = bfloat(values[i] / divisor);
          if (sg == 0u) {
            q_shared[lane * 4u + i] =
                float(bfloat(normalized * bfloat(0.08838834764831845f)));
          } else {
            k_shared[lane * 4u + i] = float(normalized);
            knorm[i] = normalized;
          }
        }
        if (sg == 1u && is_primary && owns_hk) {
          reinterpret_cast<device bfloat4*>(k_tape)[(cur_row * ulong(HK) + ulong(hk)) * 32ul +
                                                    ulong(lane)] =
              bfloat4(knorm[0], knorm[1], knorm[2], knorm[3]);
        }
      } else {
        for (uint i = 0; i < 4u; ++i) {
          v_shared[lane * 4u + i] = values[i];
        }
        if (is_primary) {
          reinterpret_cast<device bfloat4*>(v_tape)[(cur_row * ulong(HV) + ulong(hv)) * 32ul +
                                                    ulong(lane)] =
              bfloat4(bfloat(values[0]), bfloat(values[1]), bfloat(values[2]),
                      bfloat(values[3]));
        }
      }
    }

    if (sg == 0u && lane == 0u) {
      const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
      const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
      float ax = a[cur_row * a_st + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * b_st + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      if (is_primary) {
        g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
        beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];
    float acc[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      acc[r] = m;
    }
    float delta[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[v_base + sg * 4u + r] - acc[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * delta[r];
      float yacc = 0.0f;
      yacc += sv[r].x * q4.x;
      yacc += sv[r].y * q4.y;
      yacc += sv[r].z * q4.z;
      yacc += sv[r].w * q4.w;
      acc[r] = yacc;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
      const ulong ybase4 = (cur_row * ulong(HV) + ulong(hv)) * 32ul;
      reinterpret_cast<device bfloat4*>(y_tmp)[ybase4 + ulong((v_base >> 2u) + sg)] =
          bfloat4(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 2B. Zero-Concat Multi-Lane Deferred-Fold 1D Chain Verify (1..=4 lanes)
//     Takes separate per-lane state_in/state_out pointers (no state_batch
//     concat or slab retention), inline params (0 GPU metadata allocs),
//     indirect `conv_in_lane_idx[4]` (0 conv_in concat), inactive-lane
//     `write_state_mask` skip, vectorized bfloat4/float4 conv1d & tapes,
//     and SG 3 overlapped gate computation. Bit-exact (0 ULP) vs Section 2.
// ============================================================================

[[kernel]] void qwen4_gdn_verify_batch_deferred_lanes(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* a [[buffer(2)]],
    const device float* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    const device float* norm_w [[buffer(7)]],
    const device float* state_in_0 [[buffer(8)]],
    const device float* state_in_1 [[buffer(9)]],
    const device float* state_in_2 [[buffer(10)]],
    const device float* state_in_3 [[buffer(11)]],
    const device bfloat* conv_in [[buffer(12)]],
    const device bfloat* prev_qkv [[buffer(13)]],
    const device bfloat* prev_k [[buffer(14)]],
    const device bfloat* prev_v [[buffer(15)]],
    const device float* prev_g [[buffer(16)]],
    const device float* prev_beta [[buffer(17)]],
    device bfloat* out [[buffer(18)]],
    device float* state_out_0 [[buffer(19)]],
    device float* state_out_1 [[buffer(20)]],
    device float* state_out_2 [[buffer(21)]],
    device float* state_out_3 [[buffer(22)]],
    device bfloat* conv_out [[buffer(23)]],
    device bfloat* k_tape [[buffer(24)]],
    device bfloat* v_tape [[buffer(25)]],
    device float* g_tape [[buffer(26)]],
    device float* beta_tape [[buffer(27)]],
    constant GdnVerifyBatchLanesParams& params [[buffer(28)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes || l >= 4u) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const bool use_silu_gate = (params.flags & 2u) != 0u;

  const device float* state_in =
      (l == 0u) ? state_in_0 :
      (l == 1u) ? state_in_1 :
      (l == 2u) ? state_in_2 : state_in_3;
  device float* state_out =
      (l == 0u) ? state_out_0 :
      (l == 1u) ? state_out_1 :
      (l == 2u) ? state_out_2 : state_out_3;

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];
  alignas(16) threadgroup bfloat y_shared[128];
  alignas(16) threadgroup bfloat conv_ring[7][384];

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  // Phase 1: Fold arbitrary prior accepted path (`prev_masks[l]`).
  const uint pmask = params.prev_masks[l];
  const uint pk = popcount(pmask);
  const int p_start = params.prev_row_offsets[l];
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint step_idx = ctz(rem);
    const ulong prow = ulong(p_start) + ulong(step_idx);
    if (sg == 0u) {
      const ulong kbase = (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      const bfloat4 kv = *reinterpret_cast<const device bfloat4*>(prev_k + kbase);
      reinterpret_cast<threadgroup float4*>(k_shared)[lane] = float4(kv);
      if (lane == 0u) {
        gates[0] = prev_g[prow * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[prow * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      const bfloat4 vv = *reinterpret_cast<const device bfloat4*>(prev_v + vbase);
      reinterpret_cast<threadgroup float4*>(v_shared)[lane] = float4(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if ((params.write_state_mask & (1u << l)) != 0u) {
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
    }
  }

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = sg * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    const ulong conv_in_base = ulong(params.conv_in_lane_idx[l]) * ulong(hist_len) * ulong(W);
    const ulong conv_out_base = ulong(params.conv_out_lane_offset + l) * ulong(hist_len) * ulong(W);
    const bool write_conv_out = (sg == 2u || owns_hk);
    for (uint j = 0u; j < hist_len; ++j) {
      const uint src = pk + j;
      bfloat4 val4;
      if (src < hist_len) {
        val4 = *reinterpret_cast<const device bfloat4*>(
            conv_in + conv_in_base + ulong(src) * ulong(W) + ulong(ch0));
      } else {
        const uint rel = qwen4_path_row(pmask, src - hist_len);
        const ulong prow = ulong(p_start) + ulong(rel);
        const ulong p_off = prow * ulong(params.prev_qkv_stride_t) + ulong(ch0);
        if ((params.prev_qkv_stride_t & 3u) == 0u) {
          val4 = *reinterpret_cast<const device bfloat4*>(prev_qkv + p_off);
        } else {
          val4 = bfloat4(
              prev_qkv[p_off], prev_qkv[p_off + 1ul],
              prev_qkv[p_off + 2ul], prev_qkv[p_off + 3ul]);
        }
      }
      *reinterpret_cast<threadgroup bfloat4*>(conv_ring[j] + col0) = val4;
      if (write_conv_out) {
        *reinterpret_cast<device bfloat4*>(
            conv_out + conv_out_base + ulong(j) * ulong(W) + ulong(ch0)) = val4;
      }
    }
  }

  const bool fast_kc4 = (kc == 4u) && ((params.qkv_stride_t & 3u) == 0u);
  const int row_start = params.row_offsets[l];
  const int row_end = params.row_offsets[l + 1u];
  for (int cur = row_start; cur < row_end; ++cur) {
    const ulong cur_row = ulong(cur);
    if (sg < 3u) {
      const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
      const uint col0 = sg * 128u + lane * 4u;
      const uint ch0 = vec * 128u + lane * 4u;
      float values[4];
      float total = 0.0f;
      if (fast_kc4) {
        const bfloat4 x_new4 = *reinterpret_cast<const device bfloat4*>(
            qkv + cur_row * ulong(params.qkv_stride_t) + ulong(ch0));
        const bfloat4 h0 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[0] + col0);
        const bfloat4 h1 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[1] + col0);
        const bfloat4 h2 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[2] + col0);
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[0] + col0) = h1;
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[1] + col0) = h2;
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[2] + col0) = x_new4;
        const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
        const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
        const float h0a[4] = {float(h0.x), float(h0.y), float(h0.z), float(h0.w)};
        const float h1a[4] = {float(h1.x), float(h1.y), float(h1.z), float(h1.w)};
        const float h2a[4] = {float(h2.x), float(h2.y), float(h2.z), float(h2.w)};
        const float xna[4] = {float(x_new4.x), float(x_new4.y), float(x_new4.z), float(x_new4.w)};
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          float c = 0.0f;
          {
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            c = (h0a[i] * w_arr[i].x) + c;
            c = (h1a[i] * w_arr[i].y) + c;
            c = (h2a[i] * w_arr[i].z) + c;
            c = (xna[i] * w_arr[i].w) + c;
          }
          bfloat raw = bfloat(c);
          bfloat sig = qwen4_precise_sigmoid_bf16(raw);
          bfloat activated = raw * sig;
          values[i] = float(activated);
          total += values[i] * values[i];
        }
      } else {
        for (uint i = 0u; i < 4u; ++i) {
          const uint col = col0 + i;
          const uint ch = ch0 + i;
          const bfloat x_new = qkv[cur_row * ulong(params.qkv_stride_t) + ulong(ch)];
          float c = 0.0f;
          {
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            for (uint j = 0u; j < kc; ++j) {
              float x_val = float(j + 1u == kc ? x_new : conv_ring[j][col]);
              float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
              c = product + c;
            }
          }
          bfloat raw = bfloat(c);
          bfloat sig = qwen4_precise_sigmoid_bf16(raw);
          bfloat activated = raw * sig;
          values[i] = float(activated);
          total += values[i] * values[i];

          for (uint j = 0u; j + 1u < hist_len; ++j) {
            conv_ring[j][col] = conv_ring[j + 1u][col];
          }
          if (hist_len > 0u) {
            conv_ring[hist_len - 1u][col] = x_new;
          }
        }
      }
      if (sg < 2u) {
        total = simd_sum(total);
        float divisor = metal::precise::sqrt(total + 1e-6f);
        float4 sh4;
        bfloat4 knorm4;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          bfloat normalized = bfloat(values[i] / divisor);
          if (sg == 0u) {
            sh4[i] = float(bfloat(normalized * bfloat(0.08838834764831845f)));
          } else {
            sh4[i] = float(normalized);
            knorm4[i] = normalized;
          }
        }
        if (sg == 0u) {
          reinterpret_cast<threadgroup float4*>(q_shared)[lane] = sh4;
        } else {
          reinterpret_cast<threadgroup float4*>(k_shared)[lane] = sh4;
          if (owns_hk) {
            reinterpret_cast<device bfloat4*>(k_tape)[(cur_row * ulong(HK) + ulong(hk)) * 32ul +
                                                      ulong(lane)] = knorm4;
          }
        }
      } else {
        reinterpret_cast<threadgroup float4*>(v_shared)[lane] =
            float4(values[0], values[1], values[2], values[3]);
        reinterpret_cast<device bfloat4*>(v_tape)[(cur_row * ulong(HV) + ulong(hv)) * 32ul +
                                                  ulong(lane)] =
            bfloat4(bfloat(values[0]), bfloat(values[1]), bfloat(values[2]), bfloat(values[3]));
      }
    } else if (sg == 3u && lane == 0u) {
      const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
      const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
      float ax = a[cur_row * a_st + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * b_st + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
      beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];
    float acc[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      acc[r] = m;
    }
    float delta[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[sg * 4u + r] - acc[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * delta[r];
      float yacc = 0.0f;
      yacc += sv[r].x * q4.x;
      yacc += sv[r].y * q4.y;
      yacc += sv[r].z * q4.z;
      yacc += sv[r].w * q4.w;
      acc[r] = yacc;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
      reinterpret_cast<threadgroup bfloat4*>(y_shared)[sg] =
          bfloat4(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      const bfloat4 yv = reinterpret_cast<const threadgroup bfloat4*>(y_shared)[lane];
      const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
      float total = 0.0f;
      total += values[0] * values[0];
      total += values[1] * values[1];
      total += values[2] * values[2];
      total += values[3] * values[3];
      total = simd_sum(total);
      const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
      const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
      const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
      const ulong obase4 = (cur_row * ulong(HV) + ulong(hv)) * 32ul;
      const ulong zbase = cur_row * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
      bfloat out_vals[4];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
        const float zv = float(z[zbase + ulong(i)]);
        const float sig = qwen4_precise_sigmoid_f32(zv);
        const float g = use_silu_gate ? (zv * sig) : sig;
        out_vals[i] = bfloat(float(normalized) * g);
      }
      reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
          bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel]] void qwen4_gdn_verify_batch_deferred_lanes_split(
    const device bfloat* qkv [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    const device float* dt [[buffer(5)]],
    const device float* state_in_0 [[buffer(6)]],
    const device float* state_in_1 [[buffer(7)]],
    const device float* state_in_2 [[buffer(8)]],
    const device float* state_in_3 [[buffer(9)]],
    const device bfloat* conv_in [[buffer(10)]],
    const device bfloat* prev_qkv [[buffer(11)]],
    const device bfloat* prev_k [[buffer(12)]],
    const device bfloat* prev_v [[buffer(13)]],
    const device float* prev_g [[buffer(14)]],
    const device float* prev_beta [[buffer(15)]],
    device bfloat* y_tmp [[buffer(16)]],
    device float* state_out_0 [[buffer(17)]],
    device float* state_out_1 [[buffer(18)]],
    device float* state_out_2 [[buffer(19)]],
    device float* state_out_3 [[buffer(20)]],
    device bfloat* conv_out [[buffer(21)]],
    device bfloat* k_tape [[buffer(22)]],
    device bfloat* v_tape [[buffer(23)]],
    device float* g_tape [[buffer(24)]],
    device float* beta_tape [[buffer(25)]],
    constant GdnVerifyBatchLanesParams& params [[buffer(26)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes || l >= 4u) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  const device float* state_in =
      (l == 0u) ? state_in_0 :
      (l == 1u) ? state_in_1 :
      (l == 2u) ? state_in_2 : state_in_3;
  device float* state_out =
      (l == 0u) ? state_out_0 :
      (l == 1u) ? state_out_1 :
      (l == 2u) ? state_out_2 : state_out_3;

  alignas(16) threadgroup float q_shared[128];
  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];
  alignas(16) threadgroup bfloat conv_ring[7][384];

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  const uint pmask = params.prev_masks[l];
  const uint pk = popcount(pmask);
  const int p_start = params.prev_row_offsets[l];
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint step_idx = ctz(rem);
    const ulong prow = ulong(p_start) + ulong(step_idx);
    if (sg == 0u) {
      const ulong kbase = (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      const bfloat4 kv = *reinterpret_cast<const device bfloat4*>(prev_k + kbase);
      reinterpret_cast<threadgroup float4*>(k_shared)[lane] = float4(kv);
      if (lane == 0u) {
        gates[0] = prev_g[prow * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[prow * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      const bfloat4 vv = *reinterpret_cast<const device bfloat4*>(prev_v + vbase);
      reinterpret_cast<threadgroup float4*>(v_shared)[lane] = float4(vv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if ((params.write_state_mask & (1u << l)) != 0u) {
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
    }
  }

  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = sg * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    const ulong conv_in_base = ulong(params.conv_in_lane_idx[l]) * ulong(hist_len) * ulong(W);
    const ulong conv_out_base = ulong(params.conv_out_lane_offset + l) * ulong(hist_len) * ulong(W);
    const bool write_conv_out = is_primary && (sg == 2u || owns_hk);
    for (uint j = 0u; j < hist_len; ++j) {
      const uint src = pk + j;
      bfloat4 val4;
      if (src < hist_len) {
        val4 = *reinterpret_cast<const device bfloat4*>(
            conv_in + conv_in_base + ulong(src) * ulong(W) + ulong(ch0));
      } else {
        const uint rel = qwen4_path_row(pmask, src - hist_len);
        const ulong prow = ulong(p_start) + ulong(rel);
        const ulong p_off = prow * ulong(params.prev_qkv_stride_t) + ulong(ch0);
        if ((params.prev_qkv_stride_t & 3u) == 0u) {
          val4 = *reinterpret_cast<const device bfloat4*>(prev_qkv + p_off);
        } else {
          val4 = bfloat4(
              prev_qkv[p_off], prev_qkv[p_off + 1ul],
              prev_qkv[p_off + 2ul], prev_qkv[p_off + 3ul]);
        }
      }
      *reinterpret_cast<threadgroup bfloat4*>(conv_ring[j] + col0) = val4;
      if (write_conv_out) {
        *reinterpret_cast<device bfloat4*>(
            conv_out + conv_out_base + ulong(j) * ulong(W) + ulong(ch0)) = val4;
      }
    }
  }

  const bool fast_kc4 = (kc == 4u) && ((params.qkv_stride_t & 3u) == 0u);
  const int row_start = params.row_offsets[l];
  const int row_end = params.row_offsets[l + 1u];
  for (int cur = row_start; cur < row_end; ++cur) {
    const ulong cur_row = ulong(cur);
    if (sg < 3u) {
      const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
      const uint col0 = sg * 128u + lane * 4u;
      const uint ch0 = vec * 128u + lane * 4u;
      float values[4];
      float total = 0.0f;
      if (fast_kc4) {
        const bfloat4 x_new4 = *reinterpret_cast<const device bfloat4*>(
            qkv + cur_row * ulong(params.qkv_stride_t) + ulong(ch0));
        const bfloat4 h0 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[0] + col0);
        const bfloat4 h1 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[1] + col0);
        const bfloat4 h2 = *reinterpret_cast<const threadgroup bfloat4*>(conv_ring[2] + col0);
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[0] + col0) = h1;
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[1] + col0) = h2;
        *reinterpret_cast<threadgroup bfloat4*>(conv_ring[2] + col0) = x_new4;
        const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
        const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
        const float h0a[4] = {float(h0.x), float(h0.y), float(h0.z), float(h0.w)};
        const float h1a[4] = {float(h1.x), float(h1.y), float(h1.z), float(h1.w)};
        const float h2a[4] = {float(h2.x), float(h2.y), float(h2.z), float(h2.w)};
        const float xna[4] = {float(x_new4.x), float(x_new4.y), float(x_new4.z), float(x_new4.w)};
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          float c = 0.0f;
          {
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            c = (h0a[i] * w_arr[i].x) + c;
            c = (h1a[i] * w_arr[i].y) + c;
            c = (h2a[i] * w_arr[i].z) + c;
            c = (xna[i] * w_arr[i].w) + c;
          }
          bfloat raw = bfloat(c);
          bfloat sig = qwen4_precise_sigmoid_bf16(raw);
          bfloat activated = raw * sig;
          values[i] = float(activated);
          total += values[i] * values[i];
        }
      } else {
        for (uint i = 0u; i < 4u; ++i) {
          const uint col = col0 + i;
          const uint ch = ch0 + i;
          const bfloat x_new = qkv[cur_row * ulong(params.qkv_stride_t) + ulong(ch)];
          float c = 0.0f;
          {
            #pragma clang fp contract(off)
            #pragma clang fp reassociate(off)
            for (uint j = 0u; j < kc; ++j) {
              float x_val = float(j + 1u == kc ? x_new : conv_ring[j][col]);
              float product = x_val * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
              c = product + c;
            }
          }
          bfloat raw = bfloat(c);
          bfloat sig = qwen4_precise_sigmoid_bf16(raw);
          bfloat activated = raw * sig;
          values[i] = float(activated);
          total += values[i] * values[i];

          for (uint j = 0u; j + 1u < hist_len; ++j) {
            conv_ring[j][col] = conv_ring[j + 1u][col];
          }
          if (hist_len > 0u) {
            conv_ring[hist_len - 1u][col] = x_new;
          }
        }
      }
      if (sg < 2u) {
        total = simd_sum(total);
        float divisor = metal::precise::sqrt(total + 1e-6f);
        float4 sh4;
        bfloat4 knorm4;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
          bfloat normalized = bfloat(values[i] / divisor);
          if (sg == 0u) {
            sh4[i] = float(bfloat(normalized * bfloat(0.08838834764831845f)));
          } else {
            sh4[i] = float(normalized);
            knorm4[i] = normalized;
          }
        }
        if (sg == 0u) {
          reinterpret_cast<threadgroup float4*>(q_shared)[lane] = sh4;
        } else {
          reinterpret_cast<threadgroup float4*>(k_shared)[lane] = sh4;
          if (is_primary && owns_hk) {
            reinterpret_cast<device bfloat4*>(k_tape)[(cur_row * ulong(HK) + ulong(hk)) * 32ul +
                                                      ulong(lane)] = knorm4;
          }
        }
      } else {
        reinterpret_cast<threadgroup float4*>(v_shared)[lane] =
            float4(values[0], values[1], values[2], values[3]);
        if (is_primary) {
          reinterpret_cast<device bfloat4*>(v_tape)[(cur_row * ulong(HV) + ulong(hv)) * 32ul +
                                                    ulong(lane)] =
              bfloat4(bfloat(values[0]), bfloat(values[1]), bfloat(values[2]), bfloat(values[3]));
        }
      }
    } else if (sg == 3u && lane == 0u) {
      const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
      const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
      float ax = a[cur_row * a_st + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * b_st + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      if (is_primary) {
        g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
        beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    const float4 q4 = reinterpret_cast<const threadgroup float4*>(q_shared)[lane];
    float acc[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      acc[r] = m;
    }
    float delta[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[v_base + sg * 4u + r] - acc[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * delta[r];
      float yacc = 0.0f;
      yacc += sv[r].x * q4.x;
      yacc += sv[r].y * q4.y;
      yacc += sv[r].z * q4.z;
      yacc += sv[r].w * q4.w;
      acc[r] = yacc;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
      const ulong ybase4 = (cur_row * ulong(HV) + ulong(hv)) * 32ul;
      reinterpret_cast<device bfloat4*>(y_tmp)[ybase4 + ulong((v_base >> 2u) + sg)] =
          bfloat4(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// 3. WS3 Solo Tree Verify Deferred (`qwen4_gdn_verify_tree_deferred` + `_split`)
//    Supports arbitrary verify trees T <= 16 with ZERO state copies via Splash's
//    backward `gdn_decode_transform`, plus deferred `prev_path_mask` settlement.
//    Grid: (1, v_splits, 48), TG: (32, 32 / v_splits, 1).
// ============================================================================

template <bool SPLIT>
inline void qwen4_gdn_verify_tree_impl(
    const device bfloat* qkv,
    const device bfloat* z,
    const device float* a,
    const device float* b,
    const device float* conv_w,
    const device float* scale,
    const device float* dt,
    const device float* norm_w,
    const device float* state_in,
    const device bfloat* conv_in,
    const device bfloat* prev_qkv,
    const device bfloat* prev_k,
    const device bfloat* prev_v,
    const device float* prev_g,
    const device float* prev_beta,
    const device uint* prev_path_mask,
    const device uint* tree_ancestors,
    const device int* conv_taps,
    device bfloat* out,
    device float* state_out,
    device bfloat* conv_out,
    device bfloat* k_tape,
    device bfloat* v_tape,
    device float* g_tape,
    device float* beta_tape,
    device bfloat* y_tmp,
    constant GdnVerifyBatchParams& params,
    threadgroup float* qk_buf,
    threadgroup bfloat* v_all,
    threadgroup bfloat* conv_y_buf,
    threadgroup float* coeff,
    threadgroup float* decay_all,
    threadgroup float* beta_all,
    threadgroup uint* paths,
    threadgroup float* gates,
    uint3 tg_pos,
    uint sg,
    uint lane) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint hv = tg_pos.z;
  if (hv >= HV) {
    return;
  }
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint T = params.total_rows; // 1..=16
  const uint v_splits = SPLIT ? params.v_splits : 1u;
  const uint num_sgs = 32u / v_splits;
  const uint v_chunk = 128u / v_splits;
  const uint v_base = SPLIT ? (tg_pos.y * v_chunk) : 0u;
  const bool is_primary = !SPLIT || (tg_pos.y == 0u);

  // Shared memory (~18.6 KB total, allocated by calling kernel):
  //   qk_buf holds q_all[16][128] + k_all[16][128] (bf16, 8 KB) during prologue
  //   and transform, then z_trans[16][128] (f32, 8 KB) during scan!
  //   conv_y_buf holds conv_ring[7][384] (bf16, 5.37 KB) during conv1d, then
  //   y_all[16][128] (bf16, 4 KB) during scan & gate (full kernel only)!
  threadgroup bfloat* q_all = reinterpret_cast<threadgroup bfloat*>(qk_buf);
  threadgroup bfloat* k_all = q_all + 16u * 128u;
  threadgroup float* z_trans = qk_buf;
  threadgroup bfloat* y_all = conv_y_buf;

  // -------------------------------------------------------------------------
  // Phase 1: Settle prior accepted tree path (`prev_path_mask[0]`) into S & conv.
  // -------------------------------------------------------------------------
  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  const uint pmask = prev_path_mask[0];
  const uint pk = popcount(pmask);
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint prow = ctz(rem);
    if (sg == 0u) {
      const ulong kbase = (ulong(prow) * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0u; i < 4u; ++i) {
        qk_buf[lane * 4u + i] = float(prev_k[kbase + ulong(i)]);
      }
      if (lane == 0u) {
        gates[0] = prev_g[ulong(prow) * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[ulong(prow) * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (ulong(prow) * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0u; i < 4u; ++i) {
        qk_buf[128u + lane * 4u + i] = float(prev_v[vbase + ulong(i)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(qk_buf)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (qk_buf[128u + v_base + sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write settled recurrent state ONCE (never touched again by tree speculation!).
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }

  // Advance conv history by `pmask` into `conv_y_buf` and write settled `conv_out` ONCE.
  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    for (uint i = 0u; i < 4u; ++i) {
      const uint col = sg * 128u + lane * 4u + i;
      const uint ch = vec * 128u + lane * 4u + i;
      for (uint j = 0u; j < hist_len; ++j) {
        const uint src = pk + j;
        bfloat val;
        if (src < hist_len) {
          val = conv_in[ulong(src) * ulong(W) + ulong(ch)];
        } else {
          const uint rel = qwen4_path_row(pmask, src - hist_len);
          val = prev_qkv[ulong(rel) * ulong(params.prev_qkv_stride_t) + ulong(ch)];
        }
        conv_y_buf[j * 384u + col] = val;
        if (is_primary && (sg == 2u || owns_hk)) {
          conv_out[ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }
  if (sg == 0u && lane < T) {
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    paths[lane] = tree_ancestors[lane];
    float ax = a[ulong(lane) * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    float dec = metal::precise::exp(softplus * scale[hv]);
    float bet = qwen4_precise_sigmoid_f32(b[ulong(lane) * b_st + ulong(hv)]);
    decay_all[lane] = dec;
    beta_all[lane] = bet;
    if (is_primary) {
      g_tape[ulong(lane) * ulong(HV) + ulong(hv)] = dec;
      beta_tape[ulong(lane) * ulong(HV) + ulong(hv)] = bet;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // -------------------------------------------------------------------------
  // Phase 2A: Tree Conv1d + Q/K L2 Norm along `conv_taps[row * kc + 0..kc]`
  //           (does NOT mutate settled `conv_y_buf`!).
  // -------------------------------------------------------------------------
  for (uint row = 0u; row < T; ++row) {
    if (sg < 3u) {
      const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
      float values[4];
      float total = 0.0f;
      for (uint i = 0u; i < 4u; ++i) {
        const uint col = sg * 128u + lane * 4u + i;
        const uint ch = vec * 128u + lane * 4u + i;
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0u; j < kc; ++j) {
            const int tap = conv_taps[row * kc + j];
            bfloat xv = bfloat(0.0f);
            if (tap >= 0) {
              xv = qkv[ulong(tap) * ulong(params.qkv_stride_t) + ulong(ch)];
            } else {
              const int h_idx = int(hist_len) + tap;
              if (h_idx >= 0 && h_idx < int(hist_len)) {
                xv = conv_y_buf[uint(h_idx) * 384u + col];
              }
            }
            float product = float(xv) * conv_w[ulong(ch) * ulong(kc) + ulong(j)];
            c = product + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat sig = qwen4_precise_sigmoid_bf16(raw);
        bfloat activated = raw * sig;
        values[i] = float(activated);
        total += values[i] * values[i];
      }
      if (sg < 2u) {
        total = simd_sum(total);
        float divisor = metal::precise::sqrt(total + 1e-6f);
        for (uint i = 0u; i < 4u; ++i) {
          bfloat normalized = bfloat(values[i] / divisor);
          if (sg == 0u) {
            q_all[row * 128u + lane * 4u + i] =
                bfloat(normalized * bfloat(0.08838834764831845f));
          } else {
            k_all[row * 128u + lane * 4u + i] = normalized;
            if (is_primary && owns_hk) {
              k_tape[(ulong(row) * ulong(HK) + ulong(hk)) * 128ul +
                     ulong(lane * 4u + i)] = normalized;
            }
          }
        }
      } else {
        for (uint i = 0u; i < 4u; ++i) {
          bfloat vb = bfloat(values[i]);
          v_all[row * 128u + lane * 4u + i] = vb;
          if (is_primary) {
            v_tape[(ulong(row) * ulong(HV) + ulong(hv)) * 128ul +
                   ulong(lane * 4u + i)] = vb;
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // -------------------------------------------------------------------------
  // Phase 2B: Backward Query Transform (`gdn_decode_transform`, Splash math)
  //           Computes `z_trans[token]` & `coeff[token][row]` in registers,
  //           then overwrites `qk_buf` with `z_trans` after a single barrier.
  // -------------------------------------------------------------------------
  float z_reg[4][4];
  float c_reg[4];
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint token = sg + pass * num_sgs;
    c_reg[pass] = 0.0f;
    if (token >= T) continue;
    for (uint i = 0u; i < 4u; ++i) {
      z_reg[pass][i] = float(q_all[token * 128u + lane * 4u + i]);
    }
    uint up = paths[token];
    while (up != 0u) {
      const uint anc = 31u - clz(up);
      up ^= (1u << anc);
      float prod = 0.0f;
      for (uint i = 0u; i < 4u; ++i) {
        prod += float(k_all[anc * 128u + lane * 4u + i]) * z_reg[pass][i];
      }
      const float c = beta_all[anc] * simd_sum(prod);
      const float d = decay_all[anc];
      for (uint i = 0u; i < 4u; ++i) {
        z_reg[pass][i] = d * (z_reg[pass][i] - c * float(k_all[anc * 128u + lane * 4u + i]));
      }
      if (lane == anc) {
        c_reg[pass] = c;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint token = sg + pass * num_sgs;
    if (token >= T) continue;
    for (uint i = 0u; i < 4u; ++i) {
      z_trans[token * 128u + lane * 4u + i] = z_reg[pass][i];
    }
    if (lane < 16u) {
      coeff[token * 16u + lane] = c_reg[pass];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // -------------------------------------------------------------------------
  // Phase 2C: Single-Pass Scan over Settled `sv[4]` in Registers (ZERO copy!)
  //           y[token][v] = S_settled[v] . z_trans[token] + sum_anc c * v_all[anc][v]
  // -------------------------------------------------------------------------
  const threadgroup float4* z_trans4 =
      reinterpret_cast<const threadgroup float4*>(z_trans);
  for (uint token = 0u; token < T; ++token) {
    const uint anc_mask = paths[token];
    const bool on_path = (lane < T) && (((anc_mask >> lane) & 1u) != 0u);
    const float c_lane = (lane < 16u) ? coeff[token * 16u + lane] : 0.0f;
    float acc[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      acc[r] = on_path ? (c_lane * float(v_all[lane * 128u + v])) : 0.0f;
    }
    const float4 zv4 = z_trans4[token * 32u + lane];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] += sv[r].x * zv4.x;
      acc[r] += sv[r].y * zv4.y;
      acc[r] += sv[r].z * zv4.z;
      acc[r] += sv[r].w * zv4.w;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
    }
    if (lane == 0u) {
      const bfloat4 yvec =
          bfloat4(bfloat(acc[0]), bfloat(acc[1]), bfloat(acc[2]), bfloat(acc[3]));
      if constexpr (SPLIT) {
        const ulong ybase4 = (ulong(token) * ulong(HV) + ulong(hv)) * 32ul;
        reinterpret_cast<device bfloat4*>(y_tmp)[ybase4 + ulong((v_base >> 2u) + sg)] =
            yvec;
      } else {
        reinterpret_cast<threadgroup bfloat4*>(y_all)[token * 32u + sg] = yvec;
      }
    }
  }

  if constexpr (!SPLIT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel RMSNorm + sigmoid/silu gate across all T <= 16 tokens (1 SG/token!).
    if (sg < T) {
      const bool use_silu_gate = (params.flags & 2u) != 0u;
      const uint token = sg;
      const bfloat4 yv =
          reinterpret_cast<const threadgroup bfloat4*>(y_all)[token * 32u + lane];
      const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
      float total = 0.0f;
      total += values[0] * values[0];
      total += values[1] * values[1];
      total += values[2] * values[2];
      total += values[3] * values[3];
      total = simd_sum(total);
      const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
      const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
      const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
      const ulong obase4 = (ulong(token) * ulong(HV) + ulong(hv)) * 32ul;
      const ulong zbase =
          ulong(token) * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
      bfloat out_vals[4];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
        const float zv = float(z[zbase + ulong(i)]);
        const float sig = qwen4_precise_sigmoid_f32(zv);
        const float g = use_silu_gate ? (zv * sig) : sig;
        out_vals[i] = bfloat(float(normalized) * g);
      }
      reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
          bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
    }
  }
}

[[kernel]] void qwen4_gdn_verify_tree_deferred(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* a [[buffer(2)]],
    const device float* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    const device float* norm_w [[buffer(7)]],
    const device float* state_in [[buffer(8)]],
    const device bfloat* conv_in [[buffer(9)]],
    const device bfloat* prev_qkv [[buffer(10)]],
    const device bfloat* prev_k [[buffer(11)]],
    const device bfloat* prev_v [[buffer(12)]],
    const device float* prev_g [[buffer(13)]],
    const device float* prev_beta [[buffer(14)]],
    const device uint* prev_path_mask [[buffer(15)]],
    const device uint* tree_ancestors [[buffer(16)]],
    const device int* conv_taps [[buffer(17)]],
    device bfloat* out [[buffer(18)]],
    device float* state_out [[buffer(19)]],
    device bfloat* conv_out [[buffer(20)]],
    device bfloat* k_tape [[buffer(21)]],
    device bfloat* v_tape [[buffer(22)]],
    device float* g_tape [[buffer(23)]],
    device float* beta_tape [[buffer(24)]],
    constant GdnVerifyBatchParams& params [[buffer(25)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  // Optimized 32-SG (1024-thread) solo verify tree kernel:
  //   - Parallel conv history carry across `3 * hist_len` SGs + parallel gates in SG 31.
  //   - Parallel Phase 2A conv1d + SiLU + L2 norm across `3 * T` SGs with `kc == 4` unrolled fast path.
  //   - Transposed `v_all[v * 16 + row]` (0 bank conflicts, 1 register `lv` per state row).
  //   - 1-pass Phase 2B (`sg < T`) overlapped with parallel pending `prev_k`/`prev_v` prefetch (`sg 16..31`).
  //   - 2-row state streaming (`sv0`, `sv1`) halving register pressure at 1024 threads/TG.
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;
  const uint hv = tg_pos.z;
  if (hv >= HV) {
    return;
  }
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint T = params.total_rows; // 1..=16
  const bool use_silu_gate = (params.flags & 2u) != 0u;

  alignas(16) threadgroup float qk_buf[16 * 128];
  alignas(16) threadgroup bfloat v_all[128 * 16];
  alignas(16) threadgroup bfloat conv_y_buf[7 * 384];
  alignas(16) threadgroup bfloat y_all[16 * 128];
  threadgroup float coeff[16 * 16];
  threadgroup float decay_all[16];
  threadgroup float beta_all[16];
  threadgroup uint paths[16];
  threadgroup float pend_g[8];
  threadgroup float pend_b[8];

  threadgroup bfloat* q_all = reinterpret_cast<threadgroup bfloat*>(qk_buf);
  threadgroup bfloat* k_all = q_all + 16u * 128u;
  threadgroup float* z_trans = qk_buf;

  const uint pmask = prev_path_mask[0];
  const uint pk = popcount(pmask);

  // Parallel conv history carry across `3 * hist_len` SGs (<= 21 SGs for kc <= 8).
  if (sg < 3u * hist_len) {
    const uint j = sg / 3u;
    const uint kind = sg - j * 3u;
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    const uint src = pk + j;
    bfloat4 val4;
    if (src < hist_len) {
      val4 = *reinterpret_cast<const device bfloat4*>(
          conv_in + ulong(src) * ulong(W) + ulong(ch0));
    } else {
      const uint rel = qwen4_path_row(pmask, src - hist_len);
      const ulong p_off = ulong(rel) * ulong(params.prev_qkv_stride_t) + ulong(ch0);
      if ((params.prev_qkv_stride_t & 3u) == 0u) {
        val4 = *reinterpret_cast<const device bfloat4*>(prev_qkv + p_off);
      } else {
        val4 = bfloat4(
            prev_qkv[p_off], prev_qkv[p_off + 1ul],
            prev_qkv[p_off + 2ul], prev_qkv[p_off + 3ul]);
      }
    }
    *reinterpret_cast<threadgroup bfloat4*>(conv_y_buf + j * 384u + col0) = val4;
    if (kind == 2u || owns_hk) {
      *reinterpret_cast<device bfloat4*>(conv_out + ulong(j) * ulong(W) + ulong(ch0)) = val4;
    }
  } else if (sg == 31u && lane < T) {
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    paths[lane] = tree_ancestors[lane];
    float ax = a[ulong(lane) * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    float dec = metal::precise::exp(softplus * scale[hv]);
    float bet = qwen4_precise_sigmoid_f32(b[ulong(lane) * b_st + ulong(hv)]);
    decay_all[lane] = dec;
    beta_all[lane] = bet;
    g_tape[ulong(lane) * ulong(HV) + ulong(hv)] = dec;
    beta_tape[ulong(lane) * ulong(HV) + ulong(hv)] = bet;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2A: Parallel tree conv1d + SiLU + Q/K L2 norm across `3 * T` SGs.
  const bool fast_kc4 = (kc == 4u) && ((params.qkv_stride_t & 3u) == 0u);
  for (uint task = sg; task < 3u * T; task += 32u) {
    const uint row = task / 3u;
    const uint kind = task - row * 3u;
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    float values[4];
    float total = 0.0f;
    if (fast_kc4) {
      auto load_tap4 = [&](int tap) -> bfloat4 {
        if (tap >= 0) {
          return *reinterpret_cast<const device bfloat4*>(
              qkv + ulong(tap) * ulong(params.qkv_stride_t) + ulong(ch0));
        }
        const int h_idx = 3 + tap;
        return (h_idx >= 0 && h_idx < 3)
            ? *reinterpret_cast<const threadgroup bfloat4*>(conv_y_buf + uint(h_idx) * 384u + col0)
            : bfloat4(bfloat(0.0f));
      };
      const bfloat4 t0 = load_tap4(conv_taps[row * 4u + 0u]);
      const bfloat4 t1 = load_tap4(conv_taps[row * 4u + 1u]);
      const bfloat4 t2 = load_tap4(conv_taps[row * 4u + 2u]);
      const bfloat4 t3 = load_tap4(conv_taps[row * 4u + 3u]);
      const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
      const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
      const float a0[4] = {float(t0.x), float(t0.y), float(t0.z), float(t0.w)};
      const float a1[4] = {float(t1.x), float(t1.y), float(t1.z), float(t1.w)};
      const float a2[4] = {float(t2.x), float(t2.y), float(t2.z), float(t2.w)};
      const float a3[4] = {float(t3.x), float(t3.y), float(t3.z), float(t3.w)};
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          c = (a0[i] * w_arr[i].x) + c;
          c = (a1[i] * w_arr[i].y) + c;
          c = (a2[i] * w_arr[i].z) + c;
          c = (a3[i] * w_arr[i].w) + c;
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        const uint ch = ch0 + i;
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0u; j < kc; ++j) {
            const int tap = conv_taps[row * kc + j];
            bfloat xv = bfloat(0.0f);
            if (tap >= 0) {
              xv = qkv[ulong(tap) * ulong(params.qkv_stride_t) + ulong(ch)];
            } else {
              const int h_idx = int(hist_len) + tap;
              if (h_idx >= 0 && h_idx < int(hist_len)) {
                xv = conv_y_buf[uint(h_idx) * 384u + col0 + i];
              }
            }
            c = (float(xv) * conv_w[ulong(ch) * ulong(kc) + ulong(j)]) + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    }
    if (kind < 2u) {
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total + 1e-6f);
      bfloat4 out4;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat(values[i] / divisor);
        out4[i] = (kind == 0u)
            ? bfloat(normalized * bfloat(0.08838834764831845f))
            : normalized;
      }
      if (kind == 0u) {
        *reinterpret_cast<threadgroup bfloat4*>(q_all + row * 128u + lane * 4u) = out4;
      } else {
        *reinterpret_cast<threadgroup bfloat4*>(k_all + row * 128u + lane * 4u) = out4;
        if (owns_hk) {
          *reinterpret_cast<device bfloat4*>(
              k_tape + (ulong(row) * ulong(HK) + ulong(hk)) * 128ul + ulong(lane * 4u)) = out4;
        }
      }
    } else {
      bfloat4 v4 = bfloat4(
          bfloat(values[0]), bfloat(values[1]), bfloat(values[2]), bfloat(values[3]));
      *reinterpret_cast<device bfloat4*>(
          v_tape + (ulong(row) * ulong(HV) + ulong(hv)) * 128ul + ulong(lane * 4u)) = v4;
      // Store transposed `v_all[v * 16 + row]` for bank-conflict-free Phase 2C lane loads.
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        v_all[(lane * 4u + i) * 16u + row] = v4[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2B (SG 0..T-1) overlapped with parallel pending prev_k/prev_v prefetch (SG 16..31).
  // `conv_y_buf` (2688 bf16) is no longer needed after Phase 2A and holds up to 8 pending steps (2048 bf16).
  float4 z_reg = float4(0.0f);
  float c_reg = 0.0f;
  const uint n_first = min(pk, 8u);
  threadgroup bfloat* pk_tg = conv_y_buf;
  threadgroup bfloat* pv_tg = conv_y_buf + 8u * 128u;
  if (sg < T) {
    z_reg = float4(*reinterpret_cast<const threadgroup bfloat4*>(q_all + sg * 128u + lane * 4u));
    uint up = paths[sg];
    while (up != 0u) {
      const uint anc = 31u - clz(up);
      up ^= (1u << anc);
      const float4 kv =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(k_all + anc * 128u + lane * 4u));
      float prod = 0.0f;
      prod += kv.x * z_reg.x;
      prod += kv.y * z_reg.y;
      prod += kv.z * z_reg.z;
      prod += kv.w * z_reg.w;
      const float c = beta_all[anc] * simd_sum(prod);
      const float d = decay_all[anc];
      z_reg.x = d * (z_reg.x - c * kv.x);
      z_reg.y = d * (z_reg.y - c * kv.y);
      z_reg.z = d * (z_reg.z - c * kv.z);
      z_reg.w = d * (z_reg.w - c * kv.w);
      if (lane == anc) {
        c_reg = c;
      }
    }
  } else if (sg >= 16u && sg < 16u + n_first) {
    const uint idx = sg - 16u;
    const uint prow = qwen4_path_row(pmask, idx);
    *reinterpret_cast<threadgroup bfloat4*>(pk_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_k + (ulong(prow) * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul);
    if (lane == 0u) {
      pend_g[idx] = prev_g[ulong(prow) * ulong(HV) + ulong(hv)];
      pend_b[idx] = prev_beta[ulong(prow) * ulong(HV) + ulong(hv)];
    }
  } else if (sg >= 24u && sg < 24u + n_first) {
    const uint idx = sg - 24u;
    const uint prow = qwen4_path_row(pmask, idx);
    *reinterpret_cast<threadgroup bfloat4*>(pv_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_v + (ulong(prow) * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < T) {
    reinterpret_cast<threadgroup float4*>(z_trans)[sg * 32u + lane] = z_reg;
    if (lane < 16u) {
      coeff[sg * 16u + lane] = c_reg;
    }
  }

  // Phase 1 + Phase 2C fused via 2-row state streaming (`sv0`, `sv1`).
  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  const threadgroup float4* z_trans4 = reinterpret_cast<const threadgroup float4*>(z_trans);

  float4 sv0 = s_in4[state_base4 + ulong(sg * 4u + 0u) * 32ul + ulong(lane)];
  float4 sv1 = s_in4[state_base4 + ulong(sg * 4u + 1u) * 32ul + ulong(lane)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint half_r = 0u; half_r < 2u; ++half_r) {
    const uint v0 = sg * 4u + half_r * 2u;
    const uint v1 = v0 + 1u;
    if (half_r == 1u) {
      sv0 = s_in4[state_base4 + ulong(v0) * 32ul + ulong(lane)];
      sv1 = s_in4[state_base4 + ulong(v1) * 32ul + ulong(lane)];
    }
    for (uint c_idx = 0u; c_idx < n_first; ++c_idx) {
      const float decay = pend_g[c_idx];
      const float beta = pend_b[c_idx];
      const float4 k4 =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(pk_tg + c_idx * 128u + lane * 4u));
      const float v_a = float(pv_tg[c_idx * 128u + v0]);
      const float v_b = float(pv_tg[c_idx * 128u + v1]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }
    for (uint c_idx = 8u; c_idx < pk; ++c_idx) {
      const uint prow = qwen4_path_row(pmask, c_idx);
      const float decay = prev_g[ulong(prow) * ulong(HV) + ulong(hv)];
      const float beta = prev_beta[ulong(prow) * ulong(HV) + ulong(hv)];
      const float4 k4 = float4(*reinterpret_cast<const device bfloat4*>(
          prev_k + (ulong(prow) * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul));
      const float v_a = float(prev_v[(ulong(prow) * ulong(HV) + ulong(hv)) * 128ul + ulong(v0)]);
      const float v_b = float(prev_v[(ulong(prow) * ulong(HV) + ulong(hv)) * 128ul + ulong(v1)]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }

    s_out4[state_base4 + ulong(v0) * 32ul + ulong(lane)] = sv0;
    s_out4[state_base4 + ulong(v1) * 32ul + ulong(lane)] = sv1;

    const float lv0 = (lane < T) ? float(v_all[v0 * 16u + lane]) : 0.0f;
    const float lv1 = (lane < T) ? float(v_all[v1 * 16u + lane]) : 0.0f;
    for (uint token = 0u; token < T; ++token) {
      const uint anc_mask = paths[token];
      const bool on_path = (lane < T) && (((anc_mask >> lane) & 1u) != 0u);
      const float c_lane = (lane < 16u) ? coeff[token * 16u + lane] : 0.0f;
      const float4 zv4 = z_trans4[token * 32u + lane];
      float a0 = on_path ? (c_lane * lv0) : 0.0f;
      a0 += sv0.x * zv4.x;
      a0 += sv0.y * zv4.y;
      a0 += sv0.z * zv4.z;
      a0 += sv0.w * zv4.w;
      float a1 = on_path ? (c_lane * lv1) : 0.0f;
      a1 += sv1.x * zv4.x;
      a1 += sv1.y * zv4.y;
      a1 += sv1.z * zv4.z;
      a1 += sv1.w * zv4.w;
      a0 = simd_sum(a0);
      a1 = simd_sum(a1);
      if (lane == 0u) {
        y_all[token * 128u + v0] = bfloat(a0);
        y_all[token * 128u + v1] = bfloat(a1);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < T) {
    const uint token = sg;
    const bfloat4 yv = reinterpret_cast<const threadgroup bfloat4*>(y_all)[token * 32u + lane];
    const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
    float total = 0.0f;
    total += values[0] * values[0];
    total += values[1] * values[1];
    total += values[2] * values[2];
    total += values[3] * values[3];
    total = simd_sum(total);
    const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
    const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
    const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
    const ulong obase4 = (ulong(token) * ulong(HV) + ulong(hv)) * 32ul;
    const ulong zbase =
        ulong(token) * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
    bfloat out_vals[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
      const float zv = float(z[zbase + ulong(i)]);
      const float sig = qwen4_precise_sigmoid_f32(zv);
      const float g = use_silu_gate ? (zv * sig) : sig;
      out_vals[i] = bfloat(float(normalized) * g);
    }
    reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
        bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
  }
}

[[kernel]] void qwen4_gdn_verify_tree_deferred_split(
    const device bfloat* qkv [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    const device float* dt [[buffer(5)]],
    const device float* state_in [[buffer(6)]],
    const device bfloat* conv_in [[buffer(7)]],
    const device bfloat* prev_qkv [[buffer(8)]],
    const device bfloat* prev_k [[buffer(9)]],
    const device bfloat* prev_v [[buffer(10)]],
    const device float* prev_g [[buffer(11)]],
    const device float* prev_beta [[buffer(12)]],
    const device uint* prev_path_mask [[buffer(13)]],
    const device uint* tree_ancestors [[buffer(14)]],
    const device int* conv_taps [[buffer(15)]],
    device bfloat* y_tmp [[buffer(16)]],
    device float* state_out [[buffer(17)]],
    device bfloat* conv_out [[buffer(18)]],
    device bfloat* k_tape [[buffer(19)]],
    device bfloat* v_tape [[buffer(20)]],
    device float* g_tape [[buffer(21)]],
    device float* beta_tape [[buffer(22)]],
    constant GdnVerifyBatchParams& params [[buffer(23)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float qk_buf[16 * 128];
  alignas(16) threadgroup bfloat v_all[16 * 128];
  alignas(16) threadgroup bfloat conv_y_buf[7 * 384];
  threadgroup float coeff[16 * 16];
  threadgroup float decay_all[16];
  threadgroup float beta_all[16];
  threadgroup uint paths[16];
  threadgroup float gates[2];
  qwen4_gdn_verify_tree_impl<true>(
      qkv, nullptr, a, b, conv_w, scale, dt, nullptr, state_in, conv_in,
      prev_qkv, prev_k, prev_v, prev_g, prev_beta, prev_path_mask,
      tree_ancestors, conv_taps, nullptr, state_out, conv_out,
      k_tape, v_tape, g_tape, beta_tape, y_tmp, params,
      qk_buf, v_all, conv_y_buf, coeff, decay_all, beta_all, paths, gates,
      tg_pos, sg, lane);
}

// ============================================================================
// 3B. Zero-Concat Multi-Lane Deferred-Fold Tree Verify (1..=4 lanes/chunk)
//     Combines `qwen4_gdn_verify_batch_deferred_lanes`'s zero-concat buffer
//     ABI (`0..=28` full, `0..=26` split) and inline `GdnVerifyTreeLanesParams`
//     with `qwen4_gdn_verify_tree_deferred`'s Splash backward query transform,
//     transposed `v_all`, overlapped `prev_k`/`prev_v` prefetch, and 2-row
//     state streaming. Supports arbitrary ragged per-lane trees (`T_l in 1..=16`,
//     including `T_l == 1` AR peers mixed into a tree wave) with `T_tot <= 32`.
//     Grid: (1, v_splits, chunk_lanes * hv), TG: (32, 32 / v_splits, 1).
// ============================================================================

[[kernel]] void qwen4_gdn_verify_tree_deferred_lanes(
    const device bfloat* qkv [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* a [[buffer(2)]],
    const device float* b [[buffer(3)]],
    const device float* conv_w [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    const device float* norm_w [[buffer(7)]],
    const device float* state_in_0 [[buffer(8)]],
    const device float* state_in_1 [[buffer(9)]],
    const device float* state_in_2 [[buffer(10)]],
    const device float* state_in_3 [[buffer(11)]],
    const device bfloat* conv_in [[buffer(12)]],
    const device bfloat* prev_qkv [[buffer(13)]],
    const device bfloat* prev_k [[buffer(14)]],
    const device bfloat* prev_v [[buffer(15)]],
    const device float* prev_g [[buffer(16)]],
    const device float* prev_beta [[buffer(17)]],
    device bfloat* out [[buffer(18)]],
    device float* state_out_0 [[buffer(19)]],
    device float* state_out_1 [[buffer(20)]],
    device float* state_out_2 [[buffer(21)]],
    device float* state_out_3 [[buffer(22)]],
    device bfloat* conv_out [[buffer(23)]],
    device bfloat* k_tape [[buffer(24)]],
    device bfloat* v_tape [[buffer(25)]],
    device float* g_tape [[buffer(26)]],
    device float* beta_tape [[buffer(27)]],
    constant GdnVerifyTreeLanesParams& params [[buffer(28)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes || l >= 4u) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const bool use_silu_gate = (params.flags & 2u) != 0u;

  const int row_start_i = params.row_offsets[l];
  const int row_end_i = params.row_offsets[l + 1u];
  const uint row_start = uint(max(row_start_i, 0));
  const uint T_l = (row_end_i > row_start_i) ? min(uint(row_end_i - row_start_i), 16u) : 0u;

  const device float* state_in =
      (l == 0u) ? state_in_0 :
      (l == 1u) ? state_in_1 :
      (l == 2u) ? state_in_2 : state_in_3;
  device float* state_out =
      (l == 0u) ? state_out_0 :
      (l == 1u) ? state_out_1 :
      (l == 2u) ? state_out_2 : state_out_3;
  const bool write_state = (params.write_state_mask & (1u << l)) != 0u;

  alignas(16) threadgroup float qk_buf[16 * 128];
  alignas(16) threadgroup bfloat v_all[128 * 16];
  alignas(16) threadgroup bfloat conv_y_buf[7 * 384];
  alignas(16) threadgroup bfloat y_all[16 * 128];
  threadgroup float coeff[16 * 16];
  threadgroup float decay_all[16];
  threadgroup float beta_all[16];
  threadgroup uint paths[16];
  threadgroup float pend_g[8];
  threadgroup float pend_b[8];

  threadgroup bfloat* q_all = reinterpret_cast<threadgroup bfloat*>(qk_buf);
  threadgroup bfloat* k_all = q_all + 16u * 128u;
  threadgroup float* z_trans = qk_buf;

  const uint pmask = params.prev_masks[l];
  const uint pk = popcount(pmask);
  const int p_start = params.prev_row_offsets[l];

  // Phase 1 prologue: parallel conv history carry across `3 * hist_len` SGs
  // (<= 21 SGs for kc <= 8) overlapped with gate & tree-ancestor load on SG 31.
  if (sg < 3u * hist_len) {
    const uint j = sg / 3u;
    const uint kind = sg - j * 3u;
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    const ulong conv_in_base = ulong(params.conv_in_lane_idx[l]) * ulong(hist_len) * ulong(W);
    const ulong conv_out_base = ulong(params.conv_out_lane_offset + l) * ulong(hist_len) * ulong(W);
    const uint src = pk + j;
    bfloat4 val4;
    if (src < hist_len) {
      val4 = *reinterpret_cast<const device bfloat4*>(
          conv_in + conv_in_base + ulong(src) * ulong(W) + ulong(ch0));
    } else {
      const uint rel = qwen4_path_row(pmask, src - hist_len);
      const ulong prow = ulong(p_start) + ulong(rel);
      const ulong p_off = prow * ulong(params.prev_qkv_stride_t) + ulong(ch0);
      if ((params.prev_qkv_stride_t & 3u) == 0u) {
        val4 = *reinterpret_cast<const device bfloat4*>(prev_qkv + p_off);
      } else {
        val4 = bfloat4(
            prev_qkv[p_off], prev_qkv[p_off + 1ul],
            prev_qkv[p_off + 2ul], prev_qkv[p_off + 3ul]);
      }
    }
    *reinterpret_cast<threadgroup bfloat4*>(conv_y_buf + j * 384u + col0) = val4;
    if (kind == 2u || owns_hk) {
      *reinterpret_cast<device bfloat4*>(
          conv_out + conv_out_base + ulong(j) * ulong(W) + ulong(ch0)) = val4;
    }
  } else if (sg == 31u && lane < T_l) {
    const ulong grow = ulong(row_start + lane);
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    paths[lane] = uint(params.tree_ancestors[row_start + lane]);
    float ax = a[grow * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    float dec = metal::precise::exp(softplus * scale[hv]);
    float bet = qwen4_precise_sigmoid_f32(b[grow * b_st + ulong(hv)]);
    decay_all[lane] = dec;
    beta_all[lane] = bet;
    g_tape[grow * ulong(HV) + ulong(hv)] = dec;
    beta_tape[grow * ulong(HV) + ulong(hv)] = bet;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2A: Parallel tree conv1d + SiLU + Q/K L2 norm across `3 * T_l` SGs.
  const bool fast_kc4 = (kc == 4u) && ((params.qkv_stride_t & 3u) == 0u);
  for (uint task = sg; task < 3u * T_l; task += 32u) {
    const uint row = task / 3u;
    const uint kind = task - row * 3u;
    const uint grow_u = row_start + row;
    const ulong grow = ulong(grow_u);
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    float values[4];
    float total = 0.0f;
    if (fast_kc4) {
      auto load_tap4 = [&](int tap) -> bfloat4 {
        if (tap >= 0) {
          return *reinterpret_cast<const device bfloat4*>(
              qkv + ulong(row_start + uint(tap)) * ulong(params.qkv_stride_t) + ulong(ch0));
        }
        const int h_idx = 3 + tap;
        return (h_idx >= 0 && h_idx < 3)
            ? *reinterpret_cast<const threadgroup bfloat4*>(conv_y_buf + uint(h_idx) * 384u + col0)
            : bfloat4(bfloat(0.0f));
      };
      const bfloat4 t0 = load_tap4(int(params.conv_taps[grow_u * 4u + 0u]));
      const bfloat4 t1 = load_tap4(int(params.conv_taps[grow_u * 4u + 1u]));
      const bfloat4 t2 = load_tap4(int(params.conv_taps[grow_u * 4u + 2u]));
      const bfloat4 t3 = load_tap4(int(params.conv_taps[grow_u * 4u + 3u]));
      const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
      const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
      const float a0[4] = {float(t0.x), float(t0.y), float(t0.z), float(t0.w)};
      const float a1[4] = {float(t1.x), float(t1.y), float(t1.z), float(t1.w)};
      const float a2[4] = {float(t2.x), float(t2.y), float(t2.z), float(t2.w)};
      const float a3[4] = {float(t3.x), float(t3.y), float(t3.z), float(t3.w)};
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          c = (a0[i] * w_arr[i].x) + c;
          c = (a1[i] * w_arr[i].y) + c;
          c = (a2[i] * w_arr[i].z) + c;
          c = (a3[i] * w_arr[i].w) + c;
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        const uint ch = ch0 + i;
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0u; j < kc; ++j) {
            const int tap = int(params.conv_taps[grow_u * kc + j]);
            bfloat xv = bfloat(0.0f);
            if (tap >= 0) {
              xv = qkv[ulong(row_start + uint(tap)) * ulong(params.qkv_stride_t) + ulong(ch)];
            } else {
              const int h_idx = int(hist_len) + tap;
              if (h_idx >= 0 && h_idx < int(hist_len)) {
                xv = conv_y_buf[uint(h_idx) * 384u + col0 + i];
              }
            }
            c = (float(xv) * conv_w[ulong(ch) * ulong(kc) + ulong(j)]) + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    }
    if (kind < 2u) {
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total + 1e-6f);
      bfloat4 out4;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat(values[i] / divisor);
        out4[i] = (kind == 0u)
            ? bfloat(normalized * bfloat(0.08838834764831845f))
            : normalized;
      }
      if (kind == 0u) {
        *reinterpret_cast<threadgroup bfloat4*>(q_all + row * 128u + lane * 4u) = out4;
      } else {
        *reinterpret_cast<threadgroup bfloat4*>(k_all + row * 128u + lane * 4u) = out4;
        if (owns_hk) {
          *reinterpret_cast<device bfloat4*>(
              k_tape + (grow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane * 4u)) = out4;
        }
      }
    } else {
      bfloat4 v4 = bfloat4(
          bfloat(values[0]), bfloat(values[1]), bfloat(values[2]), bfloat(values[3]));
      *reinterpret_cast<device bfloat4*>(
          v_tape + (grow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane * 4u)) = v4;
      // Store transposed `v_all[v * 16 + row]` for bank-conflict-free Phase 2C lane loads.
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        v_all[(lane * 4u + i) * 16u + row] = v4[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2B (SG 0..T_l-1) overlapped with parallel pending prev_k/prev_v prefetch (SG 16..31).
  float4 z_reg = float4(0.0f);
  float c_reg = 0.0f;
  const uint n_first = min(pk, 8u);
  threadgroup bfloat* pk_tg = conv_y_buf;
  threadgroup bfloat* pv_tg = conv_y_buf + 8u * 128u;
  if (sg < T_l) {
    z_reg = float4(*reinterpret_cast<const threadgroup bfloat4*>(q_all + sg * 128u + lane * 4u));
    uint up = paths[sg];
    while (up != 0u) {
      const uint anc = 31u - clz(up);
      up ^= (1u << anc);
      const float4 kv =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(k_all + anc * 128u + lane * 4u));
      float prod = 0.0f;
      prod += kv.x * z_reg.x;
      prod += kv.y * z_reg.y;
      prod += kv.z * z_reg.z;
      prod += kv.w * z_reg.w;
      const float c = beta_all[anc] * simd_sum(prod);
      const float d = decay_all[anc];
      z_reg.x = d * (z_reg.x - c * kv.x);
      z_reg.y = d * (z_reg.y - c * kv.y);
      z_reg.z = d * (z_reg.z - c * kv.z);
      z_reg.w = d * (z_reg.w - c * kv.w);
      if (lane == anc) {
        c_reg = c;
      }
    }
  } else if (sg >= 16u && sg < 16u + n_first) {
    const uint idx = sg - 16u;
    const ulong prow = ulong(p_start) + ulong(qwen4_path_row(pmask, idx));
    *reinterpret_cast<threadgroup bfloat4*>(pk_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_k + (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul);
    if (lane == 0u) {
      pend_g[idx] = prev_g[prow * ulong(HV) + ulong(hv)];
      pend_b[idx] = prev_beta[prow * ulong(HV) + ulong(hv)];
    }
  } else if (sg >= 24u && sg < 24u + n_first) {
    const uint idx = sg - 24u;
    const ulong prow = ulong(p_start) + ulong(qwen4_path_row(pmask, idx));
    *reinterpret_cast<threadgroup bfloat4*>(pv_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_v + (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg < T_l) {
    reinterpret_cast<threadgroup float4*>(z_trans)[sg * 32u + lane] = z_reg;
    if (lane < 16u) {
      coeff[sg * 16u + lane] = c_reg;
    }
  }

  // Phase 1 + Phase 2C fused via 2-row state streaming (`sv0`, `sv1`).
  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  const threadgroup float4* z_trans4 = reinterpret_cast<const threadgroup float4*>(z_trans);

  float4 sv0 = s_in4[state_base4 + ulong(sg * 4u + 0u) * 32ul + ulong(lane)];
  float4 sv1 = s_in4[state_base4 + ulong(sg * 4u + 1u) * 32ul + ulong(lane)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint half_r = 0u; half_r < 2u; ++half_r) {
    const uint v0 = sg * 4u + half_r * 2u;
    const uint v1 = v0 + 1u;
    if (half_r == 1u) {
      sv0 = s_in4[state_base4 + ulong(v0) * 32ul + ulong(lane)];
      sv1 = s_in4[state_base4 + ulong(v1) * 32ul + ulong(lane)];
    }
    for (uint c_idx = 0u; c_idx < n_first; ++c_idx) {
      const float decay = pend_g[c_idx];
      const float beta = pend_b[c_idx];
      const float4 k4 =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(pk_tg + c_idx * 128u + lane * 4u));
      const float v_a = float(pv_tg[c_idx * 128u + v0]);
      const float v_b = float(pv_tg[c_idx * 128u + v1]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }
    for (uint c_idx = 8u; c_idx < pk; ++c_idx) {
      const ulong prow = ulong(p_start) + ulong(qwen4_path_row(pmask, c_idx));
      const float decay = prev_g[prow * ulong(HV) + ulong(hv)];
      const float beta = prev_beta[prow * ulong(HV) + ulong(hv)];
      const float4 k4 = float4(*reinterpret_cast<const device bfloat4*>(
          prev_k + (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul));
      const float v_a = float(prev_v[(prow * ulong(HV) + ulong(hv)) * 128ul + ulong(v0)]);
      const float v_b = float(prev_v[(prow * ulong(HV) + ulong(hv)) * 128ul + ulong(v1)]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }

    if (write_state) {
      s_out4[state_base4 + ulong(v0) * 32ul + ulong(lane)] = sv0;
      s_out4[state_base4 + ulong(v1) * 32ul + ulong(lane)] = sv1;
    }

    const float lv0 = (lane < T_l) ? float(v_all[v0 * 16u + lane]) : 0.0f;
    const float lv1 = (lane < T_l) ? float(v_all[v1 * 16u + lane]) : 0.0f;
    for (uint token = 0u; token < T_l; ++token) {
      const uint anc_mask = paths[token];
      const bool on_path = (lane < T_l) && (((anc_mask >> lane) & 1u) != 0u);
      const float c_lane = (lane < 16u) ? coeff[token * 16u + lane] : 0.0f;
      const float4 zv4 = z_trans4[token * 32u + lane];
      float a0 = on_path ? (c_lane * lv0) : 0.0f;
      a0 += sv0.x * zv4.x;
      a0 += sv0.y * zv4.y;
      a0 += sv0.z * zv4.z;
      a0 += sv0.w * zv4.w;
      float a1 = on_path ? (c_lane * lv1) : 0.0f;
      a1 += sv1.x * zv4.x;
      a1 += sv1.y * zv4.y;
      a1 += sv1.z * zv4.z;
      a1 += sv1.w * zv4.w;
      a0 = simd_sum(a0);
      a1 = simd_sum(a1);
      if (lane == 0u) {
        y_all[token * 128u + v0] = bfloat(a0);
        y_all[token * 128u + v1] = bfloat(a1);
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < T_l) {
    const uint token = sg;
    const ulong grow = ulong(row_start + token);
    const bfloat4 yv = reinterpret_cast<const threadgroup bfloat4*>(y_all)[token * 32u + lane];
    const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
    float total = 0.0f;
    total += values[0] * values[0];
    total += values[1] * values[1];
    total += values[2] * values[2];
    total += values[3] * values[3];
    total = simd_sum(total);
    const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
    const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
    const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
    const ulong obase4 = (grow * ulong(HV) + ulong(hv)) * 32ul;
    const ulong zbase =
        grow * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
    bfloat out_vals[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
      const float zv = float(z[zbase + ulong(i)]);
      const float sig = qwen4_precise_sigmoid_f32(zv);
      const float g = use_silu_gate ? (zv * sig) : sig;
      out_vals[i] = bfloat(float(normalized) * g);
    }
    reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
        bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
  }
}

[[kernel]] void qwen4_gdn_verify_tree_deferred_lanes_split(
    const device bfloat* qkv [[buffer(0)]],
    const device float* a [[buffer(1)]],
    const device float* b [[buffer(2)]],
    const device float* conv_w [[buffer(3)]],
    const device float* scale [[buffer(4)]],
    const device float* dt [[buffer(5)]],
    const device float* state_in_0 [[buffer(6)]],
    const device float* state_in_1 [[buffer(7)]],
    const device float* state_in_2 [[buffer(8)]],
    const device float* state_in_3 [[buffer(9)]],
    const device bfloat* conv_in [[buffer(10)]],
    const device bfloat* prev_qkv [[buffer(11)]],
    const device bfloat* prev_k [[buffer(12)]],
    const device bfloat* prev_v [[buffer(13)]],
    const device float* prev_g [[buffer(14)]],
    const device float* prev_beta [[buffer(15)]],
    device bfloat* y_tmp [[buffer(16)]],
    device float* state_out_0 [[buffer(17)]],
    device float* state_out_1 [[buffer(18)]],
    device float* state_out_2 [[buffer(19)]],
    device float* state_out_3 [[buffer(20)]],
    device bfloat* conv_out [[buffer(21)]],
    device bfloat* k_tape [[buffer(22)]],
    device bfloat* v_tape [[buffer(23)]],
    device float* g_tape [[buffer(24)]],
    device float* beta_tape [[buffer(25)]],
    constant GdnVerifyTreeLanesParams& params [[buffer(26)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes || l >= 4u) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_splits = params.v_splits;
  const uint num_sgs = 32u / v_splits;
  const uint v_chunk = 128u / v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  const int row_start_i = params.row_offsets[l];
  const int row_end_i = params.row_offsets[l + 1u];
  const uint row_start = uint(max(row_start_i, 0));
  const uint T_l = (row_end_i > row_start_i) ? min(uint(row_end_i - row_start_i), 16u) : 0u;

  const device float* state_in =
      (l == 0u) ? state_in_0 :
      (l == 1u) ? state_in_1 :
      (l == 2u) ? state_in_2 : state_in_3;
  device float* state_out =
      (l == 0u) ? state_out_0 :
      (l == 1u) ? state_out_1 :
      (l == 2u) ? state_out_2 : state_out_3;
  const bool write_state = (params.write_state_mask & (1u << l)) != 0u;

  alignas(16) threadgroup float qk_buf[16 * 128];
  alignas(16) threadgroup bfloat v_all[128 * 16];
  alignas(16) threadgroup bfloat conv_y_buf[7 * 384];
  threadgroup float coeff[16 * 16];
  threadgroup float decay_all[16];
  threadgroup float beta_all[16];
  threadgroup uint paths[16];
  threadgroup float pend_g[8];
  threadgroup float pend_b[8];

  threadgroup bfloat* q_all = reinterpret_cast<threadgroup bfloat*>(qk_buf);
  threadgroup bfloat* k_all = q_all + 16u * 128u;
  threadgroup float* z_trans = qk_buf;

  const uint pmask = params.prev_masks[l];
  const uint pk = popcount(pmask);
  const int p_start = params.prev_row_offsets[l];

  // Phase 1 prologue: parallel conv history carry + gate/path load (handles any v_splits in 1,2,4,8).
  for (uint task = sg; task < 3u * hist_len; task += num_sgs) {
    const uint j = task / 3u;
    const uint kind = task - j * 3u;
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    const ulong conv_in_base = ulong(params.conv_in_lane_idx[l]) * ulong(hist_len) * ulong(W);
    const ulong conv_out_base = ulong(params.conv_out_lane_offset + l) * ulong(hist_len) * ulong(W);
    const uint src = pk + j;
    bfloat4 val4;
    if (src < hist_len) {
      val4 = *reinterpret_cast<const device bfloat4*>(
          conv_in + conv_in_base + ulong(src) * ulong(W) + ulong(ch0));
    } else {
      const uint rel = qwen4_path_row(pmask, src - hist_len);
      const ulong prow = ulong(p_start) + ulong(rel);
      const ulong p_off = prow * ulong(params.prev_qkv_stride_t) + ulong(ch0);
      if ((params.prev_qkv_stride_t & 3u) == 0u) {
        val4 = *reinterpret_cast<const device bfloat4*>(prev_qkv + p_off);
      } else {
        val4 = bfloat4(
            prev_qkv[p_off], prev_qkv[p_off + 1ul],
            prev_qkv[p_off + 2ul], prev_qkv[p_off + 3ul]);
      }
    }
    *reinterpret_cast<threadgroup bfloat4*>(conv_y_buf + j * 384u + col0) = val4;
    if (is_primary && (kind == 2u || owns_hk)) {
      *reinterpret_cast<device bfloat4*>(
          conv_out + conv_out_base + ulong(j) * ulong(W) + ulong(ch0)) = val4;
    }
  }
  if (sg == num_sgs - 1u && lane < T_l) {
    const ulong grow = ulong(row_start + lane);
    const ulong a_st = ulong(params.a_stride_t != 0u ? params.a_stride_t : HV);
    const ulong b_st = ulong(params.b_stride_t != 0u ? params.b_stride_t : HV);
    paths[lane] = uint(params.tree_ancestors[row_start + lane]);
    float ax = a[grow * a_st + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    float dec = metal::precise::exp(softplus * scale[hv]);
    float bet = qwen4_precise_sigmoid_f32(b[grow * b_st + ulong(hv)]);
    decay_all[lane] = dec;
    beta_all[lane] = bet;
    if (is_primary) {
      g_tape[grow * ulong(HV) + ulong(hv)] = dec;
      beta_tape[grow * ulong(HV) + ulong(hv)] = bet;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2A: Parallel tree conv1d + SiLU + Q/K L2 norm across `3 * T_l` tasks.
  const bool fast_kc4 = (kc == 4u) && ((params.qkv_stride_t & 3u) == 0u);
  for (uint task = sg; task < 3u * T_l; task += num_sgs) {
    const uint row = task / 3u;
    const uint kind = task - row * 3u;
    const uint grow_u = row_start + row;
    const ulong grow = ulong(grow_u);
    const uint vec = kind == 0u ? hk : (kind == 1u ? (HK + hk) : (2u * HK + hv));
    const uint col0 = kind * 128u + lane * 4u;
    const uint ch0 = vec * 128u + lane * 4u;
    float values[4];
    float total = 0.0f;
    if (fast_kc4) {
      auto load_tap4 = [&](int tap) -> bfloat4 {
        if (tap >= 0) {
          return *reinterpret_cast<const device bfloat4*>(
              qkv + ulong(row_start + uint(tap)) * ulong(params.qkv_stride_t) + ulong(ch0));
        }
        const int h_idx = 3 + tap;
        return (h_idx >= 0 && h_idx < 3)
            ? *reinterpret_cast<const threadgroup bfloat4*>(conv_y_buf + uint(h_idx) * 384u + col0)
            : bfloat4(bfloat(0.0f));
      };
      const bfloat4 t0 = load_tap4(int(params.conv_taps[grow_u * 4u + 0u]));
      const bfloat4 t1 = load_tap4(int(params.conv_taps[grow_u * 4u + 1u]));
      const bfloat4 t2 = load_tap4(int(params.conv_taps[grow_u * 4u + 2u]));
      const bfloat4 t3 = load_tap4(int(params.conv_taps[grow_u * 4u + 3u]));
      const device float4* cw4 = reinterpret_cast<const device float4*>(conv_w) + ulong(ch0);
      const float4 w_arr[4] = {cw4[0], cw4[1], cw4[2], cw4[3]};
      const float a0[4] = {float(t0.x), float(t0.y), float(t0.z), float(t0.w)};
      const float a1[4] = {float(t1.x), float(t1.y), float(t1.z), float(t1.w)};
      const float a2[4] = {float(t2.x), float(t2.y), float(t2.z), float(t2.w)};
      const float a3[4] = {float(t3.x), float(t3.y), float(t3.z), float(t3.w)};
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          c = (a0[i] * w_arr[i].x) + c;
          c = (a1[i] * w_arr[i].y) + c;
          c = (a2[i] * w_arr[i].z) + c;
          c = (a3[i] * w_arr[i].w) + c;
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    } else {
      for (uint i = 0u; i < 4u; ++i) {
        const uint ch = ch0 + i;
        float c = 0.0f;
        {
          #pragma clang fp contract(off)
          #pragma clang fp reassociate(off)
          for (uint j = 0u; j < kc; ++j) {
            const int tap = int(params.conv_taps[grow_u * kc + j]);
            bfloat xv = bfloat(0.0f);
            if (tap >= 0) {
              xv = qkv[ulong(row_start + uint(tap)) * ulong(params.qkv_stride_t) + ulong(ch)];
            } else {
              const int h_idx = int(hist_len) + tap;
              if (h_idx >= 0 && h_idx < int(hist_len)) {
                xv = conv_y_buf[uint(h_idx) * 384u + col0 + i];
              }
            }
            c = (float(xv) * conv_w[ulong(ch) * ulong(kc) + ulong(j)]) + c;
          }
        }
        bfloat raw = bfloat(c);
        bfloat activated = raw * qwen4_precise_sigmoid_bf16(raw);
        values[i] = float(activated);
        total += values[i] * values[i];
      }
    }
    if (kind < 2u) {
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total + 1e-6f);
      bfloat4 out4;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        bfloat normalized = bfloat(values[i] / divisor);
        out4[i] = (kind == 0u)
            ? bfloat(normalized * bfloat(0.08838834764831845f))
            : normalized;
      }
      if (kind == 0u) {
        *reinterpret_cast<threadgroup bfloat4*>(q_all + row * 128u + lane * 4u) = out4;
      } else {
        *reinterpret_cast<threadgroup bfloat4*>(k_all + row * 128u + lane * 4u) = out4;
        if (is_primary && owns_hk) {
          *reinterpret_cast<device bfloat4*>(
              k_tape + (grow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane * 4u)) = out4;
        }
      }
    } else {
      bfloat4 v4 = bfloat4(
          bfloat(values[0]), bfloat(values[1]), bfloat(values[2]), bfloat(values[3]));
      if (is_primary) {
        *reinterpret_cast<device bfloat4*>(
            v_tape + (grow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane * 4u)) = v4;
      }
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        v_all[(lane * 4u + i) * 16u + row] = v4[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Phase 2B: Multi-pass Splash backward query transform (supports num_sgs >= 4)
  // + parallel pending prev_k/prev_v prefetch into reused `conv_y_buf`.
  float4 z_reg[4];
  float c_reg[4];
  const uint n_first = min(pk, 8u);
  threadgroup bfloat* pk_tg = conv_y_buf;
  threadgroup bfloat* pv_tg = conv_y_buf + 8u * 128u;
  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint token = sg + pass * num_sgs;
    z_reg[pass] = float4(0.0f);
    c_reg[pass] = 0.0f;
    if (token >= T_l) {
      continue;
    }
    float4 zr =
        float4(*reinterpret_cast<const threadgroup bfloat4*>(q_all + token * 128u + lane * 4u));
    float cr = 0.0f;
    uint up = paths[token];
    while (up != 0u) {
      const uint anc = 31u - clz(up);
      up ^= (1u << anc);
      const float4 kv =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(k_all + anc * 128u + lane * 4u));
      float prod = 0.0f;
      prod += kv.x * zr.x;
      prod += kv.y * zr.y;
      prod += kv.z * zr.z;
      prod += kv.w * zr.w;
      const float c = beta_all[anc] * simd_sum(prod);
      const float d = decay_all[anc];
      zr.x = d * (zr.x - c * kv.x);
      zr.y = d * (zr.y - c * kv.y);
      zr.z = d * (zr.z - c * kv.z);
      zr.w = d * (zr.w - c * kv.w);
      if (lane == anc) {
        cr = c;
      }
    }
    z_reg[pass] = zr;
    c_reg[pass] = cr;
  }
  for (uint idx = sg; idx < n_first; idx += num_sgs) {
    const ulong prow = ulong(p_start) + ulong(qwen4_path_row(pmask, idx));
    *reinterpret_cast<threadgroup bfloat4*>(pk_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_k + (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul);
    *reinterpret_cast<threadgroup bfloat4*>(pv_tg + idx * 128u + lane * 4u) =
        *reinterpret_cast<const device bfloat4*>(
            prev_v + (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul);
    if (lane == 0u) {
      pend_g[idx] = prev_g[prow * ulong(HV) + ulong(hv)];
      pend_b[idx] = prev_beta[prow * ulong(HV) + ulong(hv)];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint pass = 0u; pass < 4u; ++pass) {
    const uint token = sg + pass * num_sgs;
    if (token >= T_l) {
      continue;
    }
    reinterpret_cast<threadgroup float4*>(z_trans)[token * 32u + lane] = z_reg[pass];
    if (lane < 16u) {
      coeff[token * 16u + lane] = c_reg[pass];
    }
  }

  // Phase 1 + Phase 2C fused via 2-row state streaming (`sv0`, `sv1`).
  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = ulong(hv) * 4096ul;
  const threadgroup float4* z_trans4 = reinterpret_cast<const threadgroup float4*>(z_trans);

  float4 sv0 = s_in4[state_base4 + ulong(v_base + sg * 4u + 0u) * 32ul + ulong(lane)];
  float4 sv1 = s_in4[state_base4 + ulong(v_base + sg * 4u + 1u) * 32ul + ulong(lane)];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint half_r = 0u; half_r < 2u; ++half_r) {
    const uint v0 = v_base + sg * 4u + half_r * 2u;
    const uint v1 = v0 + 1u;
    if (half_r == 1u) {
      sv0 = s_in4[state_base4 + ulong(v0) * 32ul + ulong(lane)];
      sv1 = s_in4[state_base4 + ulong(v1) * 32ul + ulong(lane)];
    }
    for (uint c_idx = 0u; c_idx < n_first; ++c_idx) {
      const float decay = pend_g[c_idx];
      const float beta = pend_b[c_idx];
      const float4 k4 =
          float4(*reinterpret_cast<const threadgroup bfloat4*>(pk_tg + c_idx * 128u + lane * 4u));
      const float v_a = float(pv_tg[c_idx * 128u + v0]);
      const float v_b = float(pv_tg[c_idx * 128u + v1]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }
    for (uint c_idx = 8u; c_idx < pk; ++c_idx) {
      const ulong prow = ulong(p_start) + ulong(qwen4_path_row(pmask, c_idx));
      const float decay = prev_g[prow * ulong(HV) + ulong(hv)];
      const float beta = prev_beta[prow * ulong(HV) + ulong(hv)];
      const float4 k4 = float4(*reinterpret_cast<const device bfloat4*>(
          prev_k + (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul));
      const float v_a = float(prev_v[(prow * ulong(HV) + ulong(hv)) * 128ul + ulong(v0)]);
      const float v_b = float(prev_v[(prow * ulong(HV) + ulong(hv)) * 128ul + ulong(v1)]);
      sv0 = sv0 * decay;
      sv1 = sv1 * decay;
      float m0 = 0.0f;
      m0 += sv0.x * k4.x;
      m0 += sv0.y * k4.y;
      m0 += sv0.z * k4.z;
      m0 += sv0.w * k4.w;
      float m1 = 0.0f;
      m1 += sv1.x * k4.x;
      m1 += sv1.y * k4.y;
      m1 += sv1.z * k4.z;
      m1 += sv1.w * k4.w;
      sv0 = sv0 + k4 * ((v_a - simd_sum(m0)) * beta);
      sv1 = sv1 + k4 * ((v_b - simd_sum(m1)) * beta);
    }

    if (write_state) {
      s_out4[state_base4 + ulong(v0) * 32ul + ulong(lane)] = sv0;
      s_out4[state_base4 + ulong(v1) * 32ul + ulong(lane)] = sv1;
    }

    const float lv0 = (lane < T_l) ? float(v_all[v0 * 16u + lane]) : 0.0f;
    const float lv1 = (lane < T_l) ? float(v_all[v1 * 16u + lane]) : 0.0f;
    for (uint token = 0u; token < T_l; ++token) {
      const uint anc_mask = paths[token];
      const bool on_path = (lane < T_l) && (((anc_mask >> lane) & 1u) != 0u);
      const float c_lane = (lane < 16u) ? coeff[token * 16u + lane] : 0.0f;
      const float4 zv4 = z_trans4[token * 32u + lane];
      float a0 = on_path ? (c_lane * lv0) : 0.0f;
      a0 += sv0.x * zv4.x;
      a0 += sv0.y * zv4.y;
      a0 += sv0.z * zv4.z;
      a0 += sv0.w * zv4.w;
      float a1 = on_path ? (c_lane * lv1) : 0.0f;
      a1 += sv1.x * zv4.x;
      a1 += sv1.y * zv4.y;
      a1 += sv1.z * zv4.z;
      a1 += sv1.w * zv4.w;
      a0 = simd_sum(a0);
      a1 = simd_sum(a1);
      if (lane == 0u) {
        const ulong ybase = (ulong(row_start + token) * ulong(HV) + ulong(hv)) * 128ul;
        y_tmp[ybase + ulong(v0)] = bfloat(a0);
        y_tmp[ybase + ulong(v1)] = bfloat(a1);
      }
    }
  }
}

// ============================================================================
// 4. Pass 2 RMSNorm + Gate for ALL Split-V Kernels (`qwen4_gdn_rms_gate`)
// ============================================================================

[[kernel]] void qwen4_gdn_rms_gate(
    const device bfloat* y_tmp [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant GdnVerifyBatchParams& params [[buffer(4)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HV = params.hv;
  const uint hv = tg_pos.y;
  const uint cur_row = tg_pos.z;
  if (cur_row >= params.total_rows || hv >= HV) {
    return;
  }
  const bool use_silu_gate = (params.flags & 2u) != 0u;
  const ulong obase4 = (ulong(cur_row) * ulong(HV) + ulong(hv)) * 32ul;
  const ulong zbase =
      ulong(cur_row) * ulong(params.z_stride_t) + ulong(hv) * 128ul + ulong(lane) * 4ul;
  const bfloat4 yv = reinterpret_cast<const device bfloat4*>(y_tmp)[obase4 + ulong(lane)];
  const float values[4] = {float(yv.x), float(yv.y), float(yv.z), float(yv.w)};
  float total = 0.0f;
  total += values[0] * values[0];
  total += values[1] * values[1];
  total += values[2] * values[2];
  total += values[3] * values[3];
  total = simd_sum(total);
  const float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
  const float4 nw = float4(reinterpret_cast<const device packed_float4*>(norm_w)[lane]);
  const float nw_arr[4] = {nw.x, nw.y, nw.z, nw.w};
  bfloat out_vals[4];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    bfloat normalized = bfloat((values[i] / divisor) * nw_arr[i]);
    const float zv = float(z[zbase + ulong(i)]);
    const float sig = qwen4_precise_sigmoid_f32(zv);
    const float g = use_silu_gate ? (zv * sig) : sig;
    out_vals[i] = bfloat(float(normalized) * g);
  }
  reinterpret_cast<device bfloat4*>(out)[obase4 + ulong(lane)] =
      bfloat4(out_vals[0], out_vals[1], out_vals[2], out_vals[3]);
}

// ============================================================================
// 5. Lazy Deferred Settle (`qwen4_gdn_replay_settle`, `prev_keep` OR `prev_path_mask`)
// ============================================================================

[[kernel]] void qwen4_gdn_replay_settle(
    const device float* state_in [[buffer(0)]],
    const device bfloat* conv_in [[buffer(1)]],
    const device bfloat* prev_qkv [[buffer(2)]],
    const device bfloat* prev_k [[buffer(3)]],
    const device bfloat* prev_v [[buffer(4)]],
    const device float* prev_g [[buffer(5)]],
    const device float* prev_beta [[buffer(6)]],
    const device int* prev_row_offsets [[buffer(7)]],
    const device int* prev_keep [[buffer(8)]],
    device float* state_out [[buffer(9)]],
    device bfloat* conv_out [[buffer(10)]],
    constant GdnReplaySettleParams& params [[buffer(11)]],
    uint3 tg_pos [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint HK = params.hk;
  const uint HV = params.hv;
  const uint W = (2u * HK + HV) * 128u;
  const uint kv_ratio = HV / HK;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / kv_ratio);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % kv_ratio) == 0u);
  const uint hist_len = params.kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  alignas(16) threadgroup float k_shared[128];
  alignas(16) threadgroup float v_shared[128];
  threadgroup float gates[2];

  const device float4* s_in4 = reinterpret_cast<const device float4*>(state_in);
  device float4* s_out4 = reinterpret_cast<device float4*>(state_out);
  const ulong state_base4 = (ulong(l) * ulong(HV) + ulong(hv)) * 4096ul;
  float4 sv[4];
  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    sv[r] = s_in4[state_base4 + ulong(v) * 32ul + ulong(lane)];
  }

  const uint pmask = qwen4_decode_prev_mask(prev_keep[l], params.flags);
  const uint pk = popcount(pmask);
  const int p_start = prev_row_offsets[l];
  for (uint rem = pmask; rem != 0u; rem &= rem - 1u) {
    const uint step_idx = ctz(rem);
    const ulong prow = ulong(p_start) + ulong(step_idx);
    if (sg == 0u) {
      const ulong kbase = (prow * ulong(HK) + ulong(hk)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        k_shared[lane * 4u + i] = float(prev_k[kbase + ulong(i)]);
      }
      if (lane == 0u) {
        gates[0] = prev_g[prow * ulong(HV) + ulong(hv)];
        gates[1] = prev_beta[prow * ulong(HV) + ulong(hv)];
      }
    } else if (sg == 1u) {
      const ulong vbase = (prow * ulong(HV) + ulong(hv)) * 128ul + ulong(lane) * 4ul;
      for (uint i = 0; i < 4u; ++i) {
        v_shared[lane * 4u + i] = float(prev_v[vbase + ulong(i)]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float decay = gates[0];
    const float beta = gates[1];
    const float4 k4 = reinterpret_cast<const threadgroup float4*>(k_shared)[lane];
    float memory[4];
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] * decay;
      float m = 0.0f;
      m += sv[r].x * k4.x;
      m += sv[r].y * k4.y;
      m += sv[r].z * k4.z;
      m += sv[r].w * k4.w;
      memory[r] = m;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * beta;
    }
    #pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      sv[r] = sv[r] + k4 * memory[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint r = 0u; r < 4u; ++r) {
    const uint v = v_base + sg * 4u + r;
    s_out4[state_base4 + ulong(v) * 32ul + ulong(lane)] = sv[r];
  }

  if (is_primary && sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
    if (sg == 2u || owns_hk) {
      for (uint i = 0; i < 4u; ++i) {
        const uint ch = vec * 128u + lane * 4u + i;
        for (uint j = 0; j < hist_len; ++j) {
          const uint src = pk + j;
          bfloat val;
          if (src < hist_len) {
            val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
          } else {
            const uint rel = qwen4_path_row(pmask, src - hist_len);
            const ulong prow = ulong(p_start) + ulong(rel);
            val = prev_qkv[prow * ulong(params.prev_qkv_stride_t) + ulong(ch)];
          }
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }
}
