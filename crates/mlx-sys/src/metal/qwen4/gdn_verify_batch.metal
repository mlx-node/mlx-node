// AOT Batched Multi-Lane GDN Decode, Deferred-Fold Chain Verify & Tree Verify
// kernels for Qwen3.8-Flash-Next (qwen4_exp).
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
//   - Key-head map: `hk = tiled_heads ? (hv % 16) : (hv / 3)`.
//   - Gates (FP32): `softplus = max(ax, 0) + log1p(precise::exp(-abs(ax)))`;
//     `decay = precise::exp(softplus * scale[hv])`;
//     `beta = precise_sigmoid_f32(b[hv])` (FP32, NOT BF16).
//   - Recurrence: FP32 state [L, 48, 128, 128], 4 value rows per SIMD group.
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
};

struct GdnReplaySettleParams {
  uint32_t num_lanes;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  uint32_t v_splits;
  uint32_t flags; // bit 0: prev_is_mask (1=u32 bitmask, 0=i32 count)
};

struct GdnDecodeBatchParams {
  uint32_t num_lanes;
  uint32_t kc;
  uint32_t tiled_heads;
  float    eps;
  uint32_t v_splits;
  uint32_t _pad0;
};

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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;

  threadgroup float q_shared[128];
  threadgroup float k_shared[128];
  threadgroup float v_shared[128];
  threadgroup float gates[2];
  threadgroup bfloat y_shared[128];

  const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
  const ulong qkv_base = ulong(l) * ulong(W);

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
      if (sg == 2u || owns_hk) {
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
    float ax = a[ulong(l) * ulong(HV) + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    gates[0] = metal::precise::exp(softplus * scale[hv]);
    gates[1] = qwen4_precise_sigmoid_f32(b[ulong(l) * ulong(HV) + ulong(hv)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  float s[4][4];
  float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)] * gates[0];
      memory[r] += s[r][i] * k_shared[k];
    }
  }
  float delta[4];
  for (uint r = 0u; r < 4u; ++r) {
    memory[r] = simd_sum(memory[r]);
    delta[r] = (v_shared[sg * 4u + r] - memory[r]) * gates[1];
  }
  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      s[r][i] = s[r][i] + k_shared[k] * delta[r];
      result[r] += s[r][i] * q_shared[k];
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
  }
  for (uint r = 0u; r < 4u; ++r) {
    result[r] = simd_sum(result[r]);
    if (lane == 0u) {
      y_shared[sg * 4u + r] = bfloat(result[r]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    float values[4];
    float total = 0.0f;
    for (uint i = 0u; i < 4u; ++i) {
      values[i] = float(y_shared[lane * 4u + i]);
      total += values[i] * values[i];
    }
    total = simd_sum(total);
    float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
    const ulong obase = (ulong(l) * ulong(HV) + ulong(hv)) * 128ul;
    for (uint i = 0u; i < 4u; ++i) {
      const uint d = lane * 4u + i;
      bfloat normalized = bfloat((values[i] / divisor) * norm_w[d]);
      out[obase + ulong(d)] =
          bfloat(float(normalized) *
                 qwen4_precise_sigmoid_f32(float(z[obase + ulong(d)])));
    }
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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  threadgroup float q_shared[128];
  threadgroup float k_shared[128];
  threadgroup float v_shared[128];
  threadgroup float gates[2];

  const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
  const ulong qkv_base = ulong(l) * ulong(W);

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
    float ax = a[ulong(l) * ulong(HV) + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    gates[0] = metal::precise::exp(softplus * scale[hv]);
    gates[1] = qwen4_precise_sigmoid_f32(b[ulong(l) * ulong(HV) + ulong(hv)]);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  float s[4][4];
  float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)] * gates[0];
      memory[r] += s[r][i] * k_shared[k];
    }
  }
  float delta[4];
  for (uint r = 0u; r < 4u; ++r) {
    memory[r] = simd_sum(memory[r]);
    delta[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * gates[1];
  }
  float result[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s[r][i] = s[r][i] + k_shared[k] * delta[r];
      result[r] += s[r][i] * q_shared[k];
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
  }
  const ulong ybase = (ulong(l) * ulong(HV) + ulong(hv)) * 128ul;
  for (uint r = 0u; r < 4u; ++r) {
    result[r] = simd_sum(result[r]);
    if (lane == 0u) {
      y_tmp[ybase + ulong(v_base + sg * 4u + r)] = bfloat(result[r]);
    }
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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;

  threadgroup float q_shared[128];
  threadgroup float k_shared[128];
  threadgroup float v_shared[128];
  threadgroup float gates[2];
  threadgroup bfloat y_shared[128];
  threadgroup bfloat conv_ring[7][384];

  float s[4][4];
  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)];
    }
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

    float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        memory[r] += s[r][i] * k_shared[k];
      }
    }
    for (uint r = 0; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[sg * 4u + r] - memory[r]) * gates[1];
    }
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] + k_shared[k] * memory[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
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
          val = prev_qkv[prow * ulong(W) + ulong(ch)];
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
        const bfloat x_new = qkv[cur_row * ulong(W) + ulong(ch)];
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
      float ax = a[cur_row * ulong(HV) + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * ulong(HV) + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
      beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        acc[r] += s[r][i] * k_shared[k];
      }
    }
    float delta[4];
    for (uint r = 0; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[sg * 4u + r] - acc[r]) * gates[1];
      acc[r] = 0.0f;
    }
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] + k_shared[k] * delta[r];
        acc[r] += s[r][i] * q_shared[k];
      }
    }
    for (uint r = 0; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      if (lane == 0u) {
        y_shared[sg * 4u + r] = bfloat(acc[r]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float values[4];
      float total = 0.0f;
      for (uint i = 0; i < 4u; ++i) {
        values[i] = float(y_shared[lane * 4u + i]);
        total += values[i] * values[i];
      }
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
      const ulong obase = (cur_row * ulong(HV) + ulong(hv)) * 128ul;
      for (uint i = 0; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        bfloat normalized = bfloat((values[i] / divisor) * norm_w[d]);
        out[obase + ulong(d)] =
            bfloat(float(normalized) *
                   qwen4_precise_sigmoid_f32(float(z[obase + ulong(d)])));
      }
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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  threadgroup float q_shared[128];
  threadgroup float k_shared[128];
  threadgroup float v_shared[128];
  threadgroup float gates[2];
  threadgroup bfloat conv_ring[7][384];

  float s[4][4];
  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)];
    }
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

    float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        memory[r] += s[r][i] * k_shared[k];
      }
    }
    for (uint r = 0; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * gates[1];
    }
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] + k_shared[k] * memory[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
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
          val = prev_qkv[prow * ulong(W) + ulong(ch)];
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
        const bfloat x_new = qkv[cur_row * ulong(W) + ulong(ch)];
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
            if (is_primary && owns_hk) {
              k_tape[(cur_row * ulong(HK) + ulong(hk)) * 128ul +
                     ulong(lane * 4u + i)] = normalized;
            }
          }
        }
      } else {
        for (uint i = 0; i < 4u; ++i) {
          v_shared[lane * 4u + i] = values[i];
          if (is_primary) {
            v_tape[(cur_row * ulong(HV) + ulong(hv)) * 128ul +
                   ulong(lane * 4u + i)] = bfloat(values[i]);
          }
        }
      }
    }

    if (sg == 0u && lane == 0u) {
      float ax = a[cur_row * ulong(HV) + ulong(hv)] + dt[hv];
      float softplus =
          metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
      float decay = metal::precise::exp(softplus * scale[hv]);
      float beta = qwen4_precise_sigmoid_f32(b[cur_row * ulong(HV) + ulong(hv)]);
      gates[0] = decay;
      gates[1] = beta;
      if (is_primary) {
        g_tape[cur_row * ulong(HV) + ulong(hv)] = decay;
        beta_tape[cur_row * ulong(HV) + ulong(hv)] = beta;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        acc[r] += s[r][i] * k_shared[k];
      }
    }
    float delta[4];
    for (uint r = 0; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      delta[r] = (v_shared[v_base + sg * 4u + r] - acc[r]) * gates[1];
      acc[r] = 0.0f;
    }
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] + k_shared[k] * delta[r];
        acc[r] += s[r][i] * q_shared[k];
      }
    }
    const ulong ybase = (cur_row * ulong(HV) + ulong(hv)) * 128ul;
    for (uint r = 0; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      if (lane == 0u) {
        y_tmp[ybase + ulong(v_base + sg * 4u + r)] = bfloat(acc[r]);
      }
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
    device bfloat* out_or_ytmp,
    device float* state_out,
    device bfloat* conv_out,
    device bfloat* k_tape,
    device bfloat* v_tape,
    device float* g_tape,
    device float* beta_tape,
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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint hv = tg_pos.z;
  if (hv >= HV) {
    return;
  }
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint kc = params.kc;
  const uint hist_len = kc - 1u;
  const uint T = params.total_rows; // 1..=16
  const uint v_splits = SPLIT ? params.v_splits : 1u;
  const uint num_sgs = 32u / v_splits;
  const uint v_chunk = 128u / v_splits;
  const uint v_base = SPLIT ? (tg_pos.y * v_chunk) : 0u;
  const bool is_primary = !SPLIT || (tg_pos.y == 0u);
  const bool use_silu_gate = (params.flags & 2u) != 0u;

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
  float s[4][4];
  const ulong state_base = ulong(hv) * 16384ul;
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)];
    }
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

    float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0u; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0u; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        memory[r] += s[r][i] * qk_buf[k];
      }
    }
    for (uint r = 0u; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (qk_buf[128u + v_base + sg * 4u + r] - memory[r]) * gates[1];
    }
    for (uint i = 0u; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0u; r < 4u; ++r) {
        s[r][i] = s[r][i] + qk_buf[k] * memory[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Write settled recurrent state ONCE (never touched again by tree speculation!).
  for (uint i = 0u; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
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
          val = prev_qkv[ulong(rel) * ulong(W) + ulong(ch)];
        }
        conv_y_buf[j * 384u + col] = val;
        if (is_primary && (sg == 2u || owns_hk)) {
          conv_out[ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }
  if (sg == 0u && lane < T) {
    paths[lane] = tree_ancestors[lane];
    float ax = a[ulong(lane) * ulong(HV) + ulong(hv)] + dt[hv];
    float softplus =
        metal::max(ax, 0.0f) + qwen4_log1p(metal::precise::exp(-metal::abs(ax)));
    float dec = metal::precise::exp(softplus * scale[hv]);
    float bet = qwen4_precise_sigmoid_f32(b[ulong(lane) * ulong(HV) + ulong(hv)]);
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
              xv = qkv[ulong(tap) * ulong(W) + ulong(ch)];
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
  // Phase 2C: Single-Pass Scan over Settled `s[4][4]` in Registers (ZERO copy!)
  //           y[token][v] = S_settled[v] . z_trans[token] + sum_anc c * v_all[anc][v]
  // -------------------------------------------------------------------------
  for (uint token = 0u; token < T; ++token) {
    const uint anc_mask = paths[token];
    const bool on_path = (lane < T) && (((anc_mask >> lane) & 1u) != 0u);
    const float c_lane = (lane < 16u) ? coeff[token * 16u + lane] : 0.0f;
    float acc[4];
    for (uint r = 0u; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      acc[r] = on_path ? (c_lane * float(v_all[lane * 128u + v])) : 0.0f;
    }
    for (uint i = 0u; i < 4u; ++i) {
      const float zv = z_trans[token * 128u + lane * 4u + i];
      for (uint r = 0u; r < 4u; ++r) {
        acc[r] += s[r][i] * zv;
      }
    }
    const ulong ybase = (ulong(token) * ulong(HV) + ulong(hv)) * 128ul;
    for (uint r = 0u; r < 4u; ++r) {
      acc[r] = simd_sum(acc[r]);
      if (lane == 0u) {
        if constexpr (SPLIT) {
          out_or_ytmp[ybase + ulong(v_base + sg * 4u + r)] = bfloat(acc[r]);
        } else {
          y_all[token * 128u + sg * 4u + r] = bfloat(acc[r]);
        }
      }
    }
  }

  if constexpr (!SPLIT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Parallel RMSNorm + sigmoid/silu gate across all T <= 16 tokens (1 SG/token!).
    if (sg < T) {
      const uint token = sg;
      float values[4];
      float total = 0.0f;
      for (uint i = 0u; i < 4u; ++i) {
        values[i] = float(y_all[token * 128u + lane * 4u + i]);
        total += values[i] * values[i];
      }
      total = simd_sum(total);
      float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
      const ulong obase = (ulong(token) * ulong(HV) + ulong(hv)) * 128ul;
      for (uint i = 0u; i < 4u; ++i) {
        const uint d = lane * 4u + i;
        bfloat normalized = bfloat((values[i] / divisor) * norm_w[d]);
        const float zv = float(z[obase + ulong(d)]);
        const float sig = qwen4_precise_sigmoid_f32(zv);
        const float g = use_silu_gate ? (zv * sig) : sig;
        out_or_ytmp[obase + ulong(d)] = bfloat(float(normalized) * g);
      }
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
  alignas(16) threadgroup float qk_buf[16 * 128];
  alignas(16) threadgroup bfloat v_all[16 * 128];
  alignas(16) threadgroup bfloat conv_y_buf[7 * 384];
  threadgroup float coeff[16 * 16];
  threadgroup float decay_all[16];
  threadgroup float beta_all[16];
  threadgroup uint paths[16];
  threadgroup float gates[2];
  qwen4_gdn_verify_tree_impl<false>(
      qkv, z, a, b, conv_w, scale, dt, norm_w, state_in, conv_in,
      prev_qkv, prev_k, prev_v, prev_g, prev_beta, prev_path_mask,
      tree_ancestors, conv_taps, out, state_out, conv_out,
      k_tape, v_tape, g_tape, beta_tape, params,
      qk_buf, v_all, conv_y_buf, coeff, decay_all, beta_all, paths, gates,
      tg_pos, sg, lane);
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
      tree_ancestors, conv_taps, y_tmp, state_out, conv_out,
      k_tape, v_tape, g_tape, beta_tape, params,
      qk_buf, v_all, conv_y_buf, coeff, decay_all, beta_all, paths, gates,
      tg_pos, sg, lane);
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
  constexpr uint HV = 48u;
  const uint hv = tg_pos.y;
  const uint cur_row = tg_pos.z;
  if (cur_row >= params.total_rows || hv >= HV) {
    return;
  }
  const bool use_silu_gate = (params.flags & 2u) != 0u;
  const ulong obase = (ulong(cur_row) * ulong(HV) + ulong(hv)) * 128ul;
  float values[4];
  float total = 0.0f;
  for (uint i = 0; i < 4u; ++i) {
    values[i] = float(y_tmp[obase + ulong(lane * 4u + i)]);
    total += values[i] * values[i];
  }
  total = simd_sum(total);
  float divisor = metal::precise::sqrt(total / 128.0f + params.eps);
  for (uint i = 0; i < 4u; ++i) {
    const uint d = lane * 4u + i;
    bfloat normalized = bfloat((values[i] / divisor) * norm_w[d]);
    const float zv = float(z[obase + ulong(d)]);
    const float sig = qwen4_precise_sigmoid_f32(zv);
    const float g = use_silu_gate ? (zv * sig) : sig;
    out[obase + ulong(d)] = bfloat(float(normalized) * g);
  }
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
  constexpr uint W = 10240u;
  constexpr uint HV = 48u;
  constexpr uint HK = 16u;

  const uint gid = tg_pos.z;
  const uint l = gid / HV;
  if (l >= params.num_lanes) {
    return;
  }
  const uint hv = gid - l * HV;
  const uint hk = params.tiled_heads ? (hv % HK) : (hv / 3u);
  const bool owns_hk = params.tiled_heads ? (hv < HK) : ((hv % 3u) == 0u);
  const uint hist_len = params.kc - 1u;
  const uint v_chunk = 128u / params.v_splits;
  const uint v_base = tg_pos.y * v_chunk;
  const bool is_primary = (tg_pos.y == 0u);

  threadgroup float k_shared[128];
  threadgroup float v_shared[128];
  threadgroup float gates[2];

  float s[4][4];
  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)];
    }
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

    float memory[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] * gates[0];
        memory[r] += s[r][i] * k_shared[k];
      }
    }
    for (uint r = 0; r < 4u; ++r) {
      memory[r] = simd_sum(memory[r]);
      memory[r] = (v_shared[v_base + sg * 4u + r] - memory[r]) * gates[1];
    }
    for (uint i = 0; i < 4u; ++i) {
      const uint k = lane * 4u + i;
      for (uint r = 0; r < 4u; ++r) {
        s[r][i] = s[r][i] + k_shared[k] * memory[r];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = v_base + sg * 4u + r;
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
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
            val = prev_qkv[prow * ulong(W) + ulong(ch)];
          }
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }
}
