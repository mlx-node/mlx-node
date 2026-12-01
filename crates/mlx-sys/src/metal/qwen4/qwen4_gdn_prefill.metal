// AOT 3-Dispatch Fused GDN Prefill kernels for Qwen3.8-Flash-Next (`qwen4_exp`).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Exact `qwen4_exp` math contract (matches `gdn_verify_batch.metal:4-20`):
//   1. `qwen4_gdn_prefill_prologue_conv`:
//      - 4-tap causal depthwise conv (`vec` outer, `t` inner for `conv_w` L1 reuse)
//        with `#pragma clang fp contract(off)` + `reassociate(off)`, BF16 SiLU
//      - Q/K L2 norm: `divisor = precise::sqrt(acc + 1e-6f)`,
//        `q = bfloat(v/div) * bfloat(0.08838834764831845f)`, `k = bfloat(v/div)`
//      - FP32 gates: pre-negated `scale`, `softplus = max(ax, 0) + qwen4_log1p(exp(-abs(ax)))`,
//        `decay = precise::exp(softplus * scale)`, FP32 `beta = precise_sigmoid_f32(b)`
//      - Accepts BF16 or FP32 `a`/`b` (`a_is_bf16`) and strided `qkv`/`a`/`b` views
//      - Writes `history_out [3, W]` directly at `t == 0` (handles `T < 3` cleanly)
//   2. `qwen4_gdn_prefill_scan`:
//      - 16 state rows/TG (128 threads = 4 SGs, 384 TGs for Hv=48, Dv=128)
//      - `Block = 16` double-buffered TG staging (17,536 B TG SRAM), overlapped prefetch
//      - FP32 `beta`, bit-exact `(s0+s1)+(s2+s3)` + 3 XOR-shuffles (`1, 2, 4`)
//        matching AGX 32-lane `simd_sum`
//      - Writes BF16 `out [1, T, Hv * 128]` + FP32 `state_out [1, Hv, 128, 128]`
//   3. `qwen4_gdn_prefill_tail`:
//      - In-place per-(t, hv) RMSNorm with FP32 `norm_w[128]` + `sigmoid`/`silu` gate

#include "qwen4_gdn_prefill_abi.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

namespace {

constant constexpr uint kGdnDk = 128u;
constant constexpr uint kGdnDv = 128u;
constant constexpr uint kGdnPerLane = 4u;
constant constexpr uint kGdnScanRows = 16u;
constant constexpr uint kGdnScanThreads = 8u * kGdnScanRows; // 128
constant constexpr uint kGdnScanBlock = 16u;
constant constexpr float kGdnQScale = 0.08838834764831845f; // 1 / sqrt(128)

// Matches MLX `bf16_math.h` + `precise_sigmoid.metal.inc` for T = bfloat.
inline bfloat qwen4_gdn_precise_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(metal::abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}

// Matches `precise_sigmoid.metal.inc` for T = float.
inline float qwen4_gdn_precise_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

// Matches `gdn_verify_batch.metal:80-89` (`qwen4_log1p`) bit-for-bit.
inline float qwen4_gdn_log1p(float x) {
  const float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::infinity()) {
    return metal::numeric_limits<float>::infinity();
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::fast::log(xp1) / (xp1 - 1.0f));
}

} // namespace

// Grid: (ceil(max((2*Hk + Hv)*T*32, T*Hv) / 256), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_gdn_prefill_prologue_conv(
    const device bfloat* qkv [[buffer(0)]],
    const device float* conv_w [[buffer(1)]],
    const device bfloat* history [[buffer(2)]],
    const device uchar* a_raw [[buffer(3)]],
    const device uchar* b_raw [[buffer(4)]],
    const device float* scale [[buffer(5)]],
    const device float* dt [[buffer(6)]],
    device bfloat* qn [[buffer(7)]],
    device bfloat* kn [[buffer(8)]],
    device bfloat* v_out [[buffer(9)]],
    device float* g [[buffer(10)]],
    device float* beta [[buffer(11)]],
    device bfloat* history_out [[buffer(12)]],
    constant Qwen4GdnPrefillParams& p [[buffer(13)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint T = p.T;
  const uint Hk = p.hk;
  const uint Hv = p.hv;
  const uint num_vecs = 2u * Hk + Hv;
  const uint W = num_vecs * kGdnDk;

  const uint task = gid / 32u;
  if (task < num_vecs * T) {
    // `vec` outer, `t` inner for L1 reuse of 4-tap `conv_w` across tokens.
    const uint vec = task / T;
    const uint t = task % T;
    bfloat acts[kGdnPerLane];
    for (uint i = 0u; i < kGdnPerLane; ++i) {
      const uint s_idx = kGdnPerLane * lane + i;
      const uint ch = vec * kGdnDk + s_idx;
      float total = 0.0f;
      {
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        for (uint tap = 0u; tap < 4u; ++tap) {
          const uint row = t + tap;
          const bfloat tap_val = (row < 3u)
              ? (p.has_history
                     ? history[ulong(row) * ulong(p.hist_stride_r) + ulong(ch)]
                     : bfloat(0.0f))
              : qkv[ulong(row - 3u) * ulong(p.qkv_stride_t) + ulong(ch)];
          const float product =
              float(tap_val) * conv_w[ulong(ch) * 4ul + ulong(tap)];
          total = product + total;
        }
      }
      const bfloat raw = bfloat(total);
      acts[i] = raw * qwen4_gdn_precise_sigmoid_bf16(raw);
      if (t == 0u) {
        for (uint row = 0u; row < 3u; ++row) {
          const uint source = T + row;
          history_out[ulong(row) * ulong(W) + ulong(ch)] = (source < 3u)
              ? (p.has_history
                     ? history[ulong(source) * ulong(p.hist_stride_r) + ulong(ch)]
                     : bfloat(0.0f))
              : qkv[ulong(source - 3u) * ulong(p.qkv_stride_t) + ulong(ch)];
        }
      }
    }

    if (vec < 2u * Hk) {
      float fx[kGdnPerLane];
      float acc = 0.0f;
      for (uint i = 0u; i < kGdnPerLane; ++i) {
        fx[i] = float(acts[i]);
        acc += fx[i] * fx[i];
      }
      acc = simd_sum(acc);
      const float divisor = metal::precise::sqrt(acc + 1e-6f);
      const bool is_q = (vec < Hk);
      const uint kh = is_q ? vec : (vec - Hk);
      device bfloat* dst = (is_q ? qn : kn) +
          (ulong(t) * ulong(Hk) + ulong(kh)) * ulong(kGdnDk);
      for (uint i = 0u; i < kGdnPerLane; ++i) {
        const uint s_idx = kGdnPerLane * lane + i;
        const bfloat normalized = bfloat(fx[i] / divisor);
        dst[s_idx] = is_q
            ? bfloat(normalized * bfloat(kGdnQScale))
            : normalized;
      }
    } else {
      const uint vh = vec - 2u * Hk;
      device bfloat* dst =
          v_out + (ulong(t) * ulong(Hv) + ulong(vh)) * ulong(kGdnDv);
      for (uint i = 0u; i < kGdnPerLane; ++i) {
        const uint s_idx = kGdnPerLane * lane + i;
        dst[s_idx] = acts[i];
      }
    }
  }

  if (gid < T * Hv) {
    const uint t = gid / Hv;
    const uint hv_idx = gid % Hv;
    const ulong a_idx = ulong(t) * ulong(p.a_stride_t) + ulong(hv_idx);
    const ulong b_idx = ulong(t) * ulong(p.b_stride_t) + ulong(hv_idx);
    const float a_val = p.a_is_bf16
        ? float(reinterpret_cast<const device bfloat*>(a_raw)[a_idx])
        : reinterpret_cast<const device float*>(a_raw)[a_idx];
    const float b_val = p.a_is_bf16
        ? float(reinterpret_cast<const device bfloat*>(b_raw)[b_idx])
        : reinterpret_cast<const device float*>(b_raw)[b_idx];
    const float ax = a_val + dt[hv_idx];
    const float softplus = metal::max(ax, 0.0f) +
        qwen4_gdn_log1p(metal::precise::exp(-metal::abs(ax)));
    g[gid] = metal::precise::exp(softplus * scale[hv_idx]);
    beta[gid] = qwen4_gdn_precise_sigmoid_f32(b_val);
  }
}

// Grid: (Hv * (128 / 16), 1, 1) = (384, 1, 1), TG: (128, 1, 1) (4 SGs).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_gdn_prefill_scan(
    const device bfloat* qn [[buffer(0)]],
    const device bfloat* kn [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant Qwen4GdnPrefillParams& p [[buffer(8)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint Rows = kGdnScanRows;
  constexpr uint Threads = kGdnScanThreads;
  constexpr uint Block = kGdnScanBlock;
  constexpr uint Columns = 16u;
  constexpr uint LanesPerRow = kGdnDk / Columns; // 8
  constexpr uint GroupsPerHead = kGdnDv / Rows;  // 8
  static_assert(
      Rows == (Threads / 32u) * (32u / LanesPerRow),
      "simdgroups cover threadgroup state rows");
  static_assert(
      Block * kGdnDk == Threads * 16u,
      "every thread stages 16 keys and 16 queries");
  static_assert(
      Block * Rows == 32u * 8u,
      "first simdgroup stages the value block");

  // 17,536 B threadgroup staging: pre-widened float4 k/q (16 KiB), float4 v
  // (1 KiB), and scalar FP32 gates (128 B).
  threadgroup float4 k_sh[Block * (kGdnDk / 4u)];
  threadgroup float4 q_sh[Block * (kGdnDk / 4u)];
  threadgroup float4 v_sh[Block * (Rows / 4u)];
  threadgroup float g_sh[Block];
  threadgroup float beta_sh[Block];

  const uint T = p.T;
  const uint Hk = p.hk;
  const uint Hv = p.hv;
  const uint hv_idx = group / GroupsPerHead;
  const uint row_base = (group % GroupsPerHead) * Rows;
  const uint hk_idx = p.tiled_heads ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));
  const uint v_stride_t = Hv * kGdnDv;

  // 8 lanes per row, 4 rows per simdgroup: lane q owns contiguous columns
  // [q*16 .. q*16+15], matching 4 old 32-lane chunks so (s0+s1)+(s2+s3) plus
  // 3 xor shuffles reproduces AGX 32-lane simd_sum bit for bit.
  const uint row = sg * 4u + (lane >> 3u);
  const uint q = lane & 7u;
  const uint col_base = q * Columns;
  const ulong state_offset =
      (ulong(hv_idx) * ulong(kGdnDv) + ulong(row_base + row)) * ulong(kGdnDk) +
      ulong(col_base);

  float4 state[4];
  if (p.has_state != 0u) {
    const device float4* st_in =
        reinterpret_cast<const device float4*>(state_in + state_offset);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      state[c] = st_in[c];
    }
  } else {
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
      state[c] = float4(0.0f);
    }
  }

  bfloat4 key_fetch[2][2] = {};
  bfloat4 query_fetch[2][2] = {};
  bfloat4 value_fetch[2] = {};
  float g_fetch = 0.0f;
  float beta_fetch = 0.0f;

  auto fetch = [&](uint start) {
    for (uint n = 0u; n < 2u; ++n) {
      const uint element = (n * Threads + tid) * 8u;
      const uint token = start + element / kGdnDk;
      if (token < T) {
        const ulong base =
            (ulong(token) * ulong(Hk) + ulong(hk_idx)) * ulong(kGdnDk) +
            ulong(element % kGdnDk);
        const device bfloat4* kp =
            reinterpret_cast<const device bfloat4*>(kn + base);
        const device bfloat4* qp =
            reinterpret_cast<const device bfloat4*>(qn + base);
        key_fetch[n][0] = kp[0];
        key_fetch[n][1] = kp[1];
        query_fetch[n][0] = qp[0];
        query_fetch[n][1] = qp[1];
      }
    }
    if (tid < 32u) {
      const uint element = tid * 8u;
      const uint token = start + element / Rows;
      if (token < T) {
        const ulong base = ulong(token) * ulong(v_stride_t) +
            ulong(hv_idx * kGdnDv + row_base + (element % Rows));
        const device bfloat4* vp =
            reinterpret_cast<const device bfloat4*>(v + base);
        value_fetch[0] = vp[0];
        value_fetch[1] = vp[1];
      }
    }
    if (tid < Block && start + tid < T) {
      const ulong gate_idx = ulong(start + tid) * ulong(Hv) + ulong(hv_idx);
      g_fetch = g[gate_idx];
      beta_fetch = beta[gate_idx];
    }
  };

  auto stage = [&]() {
    for (uint n = 0u; n < 2u; ++n) {
      const uint idx4 = (n * Threads + tid) * 2u;
      k_sh[idx4 + 0u] = float4(key_fetch[n][0]);
      k_sh[idx4 + 1u] = float4(key_fetch[n][1]);
      q_sh[idx4 + 0u] = float4(query_fetch[n][0]);
      q_sh[idx4 + 1u] = float4(query_fetch[n][1]);
    }
    if (tid < 32u) {
      v_sh[tid * 2u + 0u] = float4(value_fetch[0]);
      v_sh[tid * 2u + 1u] = float4(value_fetch[1]);
    }
    if (tid < Block) {
      g_sh[tid] = g_fetch;
      beta_sh[tid] = beta_fetch;
    }
  };

  fetch(0u);
  stage();
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint start = 0u; start < T; start += Block) {
    const bool more = (start + Block) < T;
    if (more) {
      fetch(start + Block);
    }
    const uint count = min(Block, T - start);
    for (uint j = 0u; j < count; ++j) {
      const float decay = g_sh[j];
      const float bt = beta_sh[j];
      const float val =
          reinterpret_cast<const threadgroup float*>(v_sh)[j * Rows + row];
      const threadgroup float4* key_ptr = k_sh + j * (kGdnDk / 4u) + q * 4u;
      const float4 key[4] = {key_ptr[0], key_ptr[1], key_ptr[2], key_ptr[3]};

      #pragma unroll
      for (uint c = 0u; c < 4u; ++c) {
        state[c] *= decay;
      }

      float kv;
      {
        #pragma clang fp reassociate(off)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        s0 += state[0].x * key[0].x;
        s1 += state[1].x * key[1].x;
        s2 += state[2].x * key[2].x;
        s3 += state[3].x * key[3].x;
        s0 += state[0].y * key[0].y;
        s1 += state[1].y * key[1].y;
        s2 += state[2].y * key[2].y;
        s3 += state[3].y * key[3].y;
        s0 += state[0].z * key[0].z;
        s1 += state[1].z * key[1].z;
        s2 += state[2].z * key[2].z;
        s3 += state[3].z * key[3].z;
        s0 += state[0].w * key[0].w;
        s1 += state[1].w * key[1].w;
        s2 += state[2].w * key[2].w;
        s3 += state[3].w * key[3].w;
        kv = (s0 + s1) + (s2 + s3);
      }
      kv += simd_shuffle_xor(kv, ushort(1));
      kv += simd_shuffle_xor(kv, ushort(2));
      kv += simd_shuffle_xor(kv, ushort(4));
      const float delta = (val - kv) * bt;

      const threadgroup float4* query_ptr = q_sh + j * (kGdnDk / 4u) + q * 4u;
      const float4 query[4] = {
          query_ptr[0], query_ptr[1], query_ptr[2], query_ptr[3]};

      float out_val;
      {
        #pragma clang fp reassociate(off)
        state[0] = state[0] + key[0] * delta;
        state[1] = state[1] + key[1] * delta;
        state[2] = state[2] + key[2] * delta;
        state[3] = state[3] + key[3] * delta;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        o0 += state[0].x * query[0].x;
        o1 += state[1].x * query[1].x;
        o2 += state[2].x * query[2].x;
        o3 += state[3].x * query[3].x;
        o0 += state[0].y * query[0].y;
        o1 += state[1].y * query[1].y;
        o2 += state[2].y * query[2].y;
        o3 += state[3].y * query[3].y;
        o0 += state[0].z * query[0].z;
        o1 += state[1].z * query[1].z;
        o2 += state[2].z * query[2].z;
        o3 += state[3].z * query[3].z;
        o0 += state[0].w * query[0].w;
        o1 += state[1].w * query[1].w;
        o2 += state[2].w * query[2].w;
        o3 += state[3].w * query[3].w;
        out_val = (o0 + o1) + (o2 + o3);
      }
      out_val += simd_shuffle_xor(out_val, ushort(1));
      out_val += simd_shuffle_xor(out_val, ushort(2));
      out_val += simd_shuffle_xor(out_val, ushort(4));
      if (q == 0u) {
        out[(ulong(start + j) * ulong(Hv) + ulong(hv_idx)) * ulong(kGdnDv) +
            ulong(row_base + row)] = bfloat(out_val);
      }
    }
    if (more) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      stage();
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  device float4* st_out =
      reinterpret_cast<device float4*>(state_out + state_offset);
  #pragma unroll
  for (uint c = 0u; c < 4u; ++c) {
    st_out[c] = state[c];
  }
}

// In-place RMSNorm (FP32 `norm_w`) + `sigmoid`/`silu` gate on `out [1, T, Hv * 128]`.
// Grid: (ceil(T * Hv * 32 / 256), 1, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_gdn_prefill_tail(
    device bfloat* out [[buffer(0)]],
    const device bfloat* z [[buffer(1)]],
    const device float* norm_w [[buffer(2)]],
    constant Qwen4GdnPrefillParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint T = p.T;
  const uint Hv = p.hv;
  const uint task = gid / 32u;
  if (task >= T * Hv) {
    return;
  }
  const uint t = task / Hv;
  const uint hv_idx = task % Hv;
  device bfloat* row =
      out + (ulong(t) * ulong(Hv) + ulong(hv_idx)) * ulong(kGdnDv) + ulong(lane * 4u);
  float values[4];
  float total = 0.0f;
  for (uint i = 0u; i < 4u; ++i) {
    values[i] = float(row[i]);
    total += values[i] * values[i];
  }
  total = simd_sum(total);
  const float divisor = metal::precise::sqrt(total / float(kGdnDv) + p.eps);
  const device bfloat* z_row = z + ulong(t) * ulong(p.z_stride_t) +
      ulong(hv_idx) * ulong(kGdnDv) + ulong(lane * 4u);
  for (uint i = 0u; i < 4u; ++i) {
    const uint d = lane * 4u + i;
    const bfloat normalized = bfloat((values[i] / divisor) * norm_w[d]);
    const float zf = float(z_row[i]);
    const float gate = p.sigmoid_gate
        ? qwen4_gdn_precise_sigmoid_f32(zf)
        : (zf * qwen4_gdn_precise_sigmoid_f32(zf));
    row[i] = bfloat(float(normalized) * gate);
  }
}
