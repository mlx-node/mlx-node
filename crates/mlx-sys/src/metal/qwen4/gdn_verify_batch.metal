// AOT Batched Multi-Lane Deferred-Fold GDN kernels for Qwen3.8-Flash-Next (qwen4_exp).
// Compiled into `paged_attn.metallib` (0 JIT).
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
//   - Recurrence: FP32 state [L, 48, 128, 128], 4 value rows per SIMD group
//     (32 SGs = 1024 threads/TG), matching `gdn_complete.metal.inc:62-90`.
//   - Output norm + gate: `divisor = metal::precise::sqrt(total / 128.0f + eps)`;
//     `n = bfloat((v / divisor) * norm_w[d])`;
//     `out = bfloat(float(n) * precise_sigmoid_f32(float(z)))` (sigmoid gate).
//
// Kernels:
//   1. `qwen4_gdn_verify_batch_deferred`:
//      - Grid: (1, 1, L * 48), TG: (32, 32, 1) -> 1 dispatch per GDN layer across
//        all L lanes (36 dispatches/wave instead of 576).
//      - Phase 1: Loads `state_in[l, hv]` ONCE, folds prior accepted `0..prev_keep[l]`
//        rows in registers (and advances `conv_in[l]` by `prev_keep[l]` rows),
//        writes settled `state_out[l, hv]` and `conv_out[l]` ONCE.
//      - Phase 2: Speculates `r_l = row_offsets[l+1] - row_offsets[l]` rows strictly
//        in registers + threadgroup conv ring (`conv_ring[7][384]`), writing BF16
//        `out` and tiny tape (`k_tape`, `v_tape`, `g_tape`, `beta_tape`).
//        NEVER writes speculative recurrent states or speculative conv history to DRAM.
//   2. `qwen4_gdn_replay_settle`:
//      - Exact Phase-1 fold for `0..prev_keep[l]` rows, writing settled
//        `(state_out, conv_out)` lazily when a lane exits speculative verify.

#include <metal_stdlib>
#include <metal_simdgroup>

using namespace metal;

struct GdnVerifyBatchParams {
  uint32_t num_lanes;
  uint32_t total_rows;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  float eps;
  uint32_t v_splits;
  uint32_t pad1;
};

struct GdnReplaySettleParams {
  uint32_t num_lanes;
  uint32_t prev_total_rows;
  uint32_t kc;
  uint32_t tiled_heads;
  uint32_t v_splits;
  uint32_t pad0;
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
// `MTLMathModeSafe` + default `MTLMathFloatingPointFunctionsFast` (where
// unqualified `metal::log` lowers to `air.fast_log.f32`, whereas AOT
// `-fno-fast-math` would otherwise lower it to `air.log.f32`).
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
  // Keeps the (kc - 1 <= 7)-row conv ring in on-chip SRAM so thread register
  // count stays identical to `gdn_complete.metal.inc` (fits 1024 threads/TG).
  threadgroup bfloat conv_ring[7][384];

  // -------------------------------------------------------------------------
  // Phase 1: Load `state_in[l, hv]`, fold prior accepted `0..prev_keep[l]`
  //          in registers, and write settled `state_out[l, hv]` & `conv_out[l]`.
  // -------------------------------------------------------------------------
  float s[4][4];
  const ulong state_base = (ulong(l) * ulong(HV) + ulong(hv)) * 16384ul;
  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      s[r][i] = state_in[state_base + ulong(v) * 128ul + ulong(k)];
    }
  }

  const int pk = prev_keep[l];
  const int p_start = prev_row_offsets[l];
  for (int step = 0; step < pk; ++step) {
    const ulong prow = ulong(p_start + step);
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

  // Write settled recurrent state ONCE.
  for (uint i = 0; i < 4u; ++i) {
    const uint k = lane * 4u + i;
    for (uint r = 0; r < 4u; ++r) {
      const uint v = sg * 4u + r;
      state_out[state_base + ulong(v) * 128ul + ulong(k)] = s[r][i];
    }
  }

  // Advance conv history by `pk` rows into threadgroup `conv_ring`, and write
  // settled `conv_out[l]` ONCE (race-free via `sg == 2 || owns_hk`).
  if (sg < 3u) {
    const uint vec = sg == 0u ? hk : (sg == 1u ? (HK + hk) : (2u * HK + hv));
    const ulong conv_lane_base = ulong(l) * ulong(hist_len) * ulong(W);
    for (uint i = 0; i < 4u; ++i) {
      const uint col = sg * 128u + lane * 4u + i;
      const uint ch = vec * 128u + lane * 4u + i;
      for (uint j = 0; j < hist_len; ++j) {
        const uint src = uint(pk) + j;
        bfloat val;
        if (src < hist_len) {
          val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
        } else {
          const ulong prow = ulong(p_start) + ulong(src - hist_len);
          val = prev_qkv[prow * ulong(W) + ulong(ch)];
        }
        conv_ring[j][col] = val;
        if (sg == 2u || owns_hk) {
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }

  // -------------------------------------------------------------------------
  // Phase 2: Speculate `row_offsets[l]..row_offsets[l+1]` strictly in
  //          registers + threadgroup SRAM. NEVER writes speculative `state`
  //          or speculative `conv` history to DRAM!
  // -------------------------------------------------------------------------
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
          // Match `gdn_complete.metal.inc:21-29`: materialize F32 products
          // before the column sum without FMA contraction or reassociation.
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

        // Shift per-channel conv ring in threadgroup SRAM (no DRAM write!).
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

// Split-V variant of `qwen4_gdn_verify_batch_deferred` for GPUs whose pipeline
// `maxTotalThreadsPerThreadgroup` is < 1024 (Apple7-9 / M1-M4).
// Splits the 128 value rows across `params.v_splits` in {2, 4, 8} threadgroups
// (`tg_pos.y in 0..v_splits`, TG = (32, 32 / v_splits, 1) = 512 / 256 / 128
// threads) so every thread keeps the exact `float s[4][4]` register footprint
// and 0-ULP accumulation order, writing pre-norm `y_tmp` for `qwen4_gdn_rms_gate`.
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

  const int pk = prev_keep[l];
  const int p_start = prev_row_offsets[l];
  for (int step = 0; step < pk; ++step) {
    const ulong prow = ulong(p_start + step);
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
        const uint src = uint(pk) + j;
        bfloat val;
        if (src < hist_len) {
          val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
        } else {
          const ulong prow = ulong(p_start) + ulong(src - hist_len);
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

// Pass 2 for `qwen4_gdn_verify_batch_deferred_split`: bit-exact 32-thread
// per-(row, hv) RMSNorm + sigmoid gate matching `qwen4_gdn_verify_batch_deferred`.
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
    out[obase + ulong(d)] =
        bfloat(float(normalized) *
               qwen4_precise_sigmoid_f32(float(z[obase + ulong(d)])));
  }
}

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

  const int pk = prev_keep[l];
  const int p_start = prev_row_offsets[l];
  for (int step = 0; step < pk; ++step) {
    const ulong prow = ulong(p_start + step);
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
          const uint src = uint(pk) + j;
          bfloat val;
          if (src < hist_len) {
            val = conv_in[conv_lane_base + ulong(src) * ulong(W) + ulong(ch)];
          } else {
            const ulong prow = ulong(p_start) + ulong(src - hist_len);
            val = prev_qkv[prow * ulong(W) + ulong(ch)];
          }
          conv_out[conv_lane_base + ulong(j) * ulong(W) + ulong(ch)] = val;
        }
      }
    }
  }
}
