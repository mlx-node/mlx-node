// AOT 3-Dispatch Fused GDN Prefill kernels for Qwen3.8-Flash-Next (`qwen4_exp`).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Exact `qwen4_exp` math contract (matches `gdn_verify_batch.metal:4-20`):
//   1. `qwen4_gdn_prefill_prologue_conv` (`_ckpt` for in-pass checkpointing):
//      - 4-tap causal depthwise conv (`vec` outer, `t` inner for `conv_w` L1 reuse)
//        with `#pragma clang fp contract(off)` + `reassociate(off)`, BF16 SiLU
//      - Q/K L2 norm: `divisor = precise::sqrt(acc + 1e-6f)`,
//        `q = bfloat(v/div) * bfloat(0.08838834764831845f)`, `k = bfloat(v/div)`
//      - FP32 gates: pre-negated `scale`, `softplus = max(ax, 0) + qwen4_log1p(exp(-abs(ax)))`,
//        `decay = precise::exp(softplus * scale)`, FP32 `beta = precise_sigmoid_f32(b)`
//      - Accepts BF16 or FP32 `a`/`b` (`a_is_bf16`) and strided `qkv`/`a`/`b` views
//      - Writes `history_out [3, W]` directly at `t == 0` (handles `T < 3` cleanly)
//   2. `qwen4_gdn_prefill_scan` / `qwen4_gdn_prefill_wy_scan_nax` (`_ckpt` variants):
//      - 16 state rows/TG (128 threads = 4 SGs, 384 TGs for Hv=48, Dv=128)
//      - `Block = 16` double-buffered TG staging (17,536 B TG SRAM), overlapped prefetch
//      - FP32 `beta`, bit-exact `(s0+s1)+(s2+s3)` + 3 XOR-shuffles (`1, 2, 4`)
//        matching AGX 32-lane `simd_sum`
//      - Writes BF16 `out [1, T, Hv * 128]` + FP32 `state_out [1, Hv, 128, 128]`
//   3. `qwen4_gdn_prefill_tail`:
//      - In-place per-(t, hv) RMSNorm with FP32 `norm_w[128]` + `sigmoid`/`silu` gate

#include "qwen4_gdn_prefill_abi.h"
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;
#if __METAL_VERSION__ >= 400
using namespace mpp::tensor_ops;
#endif

namespace {

constant constexpr uint kGdnDk = 128u;
constant constexpr uint kGdnDv = 128u;
constant constexpr uint kGdnPrologueTileT = 16u;
constant constexpr uint kGdnScanRows = 16u;
constant constexpr uint kGdnScanThreads = 8u * kGdnScanRows; // 128
constant constexpr uint kGdnScanBlock = 16u;
constant constexpr float kGdnQScale = 0.08838834764831845f; // 1 / sqrt(128)

// Matches MLX `bf16_math.h` + `precise_sigmoid.metal.inc` for T = bfloat.
__attribute__((always_inline)) inline bfloat qwen4_gdn_precise_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(metal::abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}

// Matches `precise_sigmoid.metal.inc` for T = float.
__attribute__((always_inline)) inline float qwen4_gdn_precise_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

// Matches `gdn_verify_batch.metal:80-89` (`qwen4_log1p`) bit-for-bit.
__attribute__((always_inline)) inline float qwen4_gdn_log1p(float x) {
  const float xp1 = 1.0f + x;
  if (xp1 == metal::numeric_limits<float>::infinity()) {
    return metal::numeric_limits<float>::infinity();
  }
  if (xp1 == 1.0f) {
    return x;
  }
  return x * (metal::fast::log(xp1) / (xp1 - 1.0f));
}

__attribute__((always_inline)) inline bfloat4 qwen4_gdn_load_bf4(
    const device bfloat* base,
    ulong idx,
    bool aligned4) {
  if (aligned4) {
    return *reinterpret_cast<const device bfloat4*>(base + idx);
  }
  return bfloat4(base[idx], base[idx + 1ul], base[idx + 2ul], base[idx + 3ul]);
}

struct GdnScanShared {
  // 17,536 B threadgroup staging: pre-widened float4 k/q (16 KiB), float4 v
  // (1 KiB), and scalar FP32 gates (128 B).
  float4 k_sh[kGdnScanBlock * (kGdnDk / 4u)];
  float4 q_sh[kGdnScanBlock * (kGdnDk / 4u)];
  float4 v_sh[kGdnScanBlock * (kGdnScanRows / 4u)];
  float g_sh[kGdnScanBlock];
  float beta_sh[kGdnScanBlock];
};

template <bool EmitCkpt>
__attribute__((always_inline)) inline void qwen4_gdn_prefill_prologue_conv_impl(
    const device bfloat* qkv,
    const device float* conv_w,
    const device bfloat* history,
    const device uchar* a_raw,
    const device uchar* b_raw,
    const device float* scale,
    const device float* dt,
    device bfloat* qn,
    device bfloat* kn,
    device bfloat* v_out,
    device float* g,
    device float* beta,
    device bfloat* history_out,
    device bfloat* history_ckpt,
    constant Qwen4GdnPrefillParams& p,
    uint gid,
    uint lane) {
  const uint T = p.T;
  const uint Hk = p.hk;
  const uint Hv = p.hv;
  const uint num_vecs = 2u * Hk + Hv;
  const uint W = num_vecs * kGdnDk;
  const uint num_t_tiles = (T + kGdnPrologueTileT - 1u) / kGdnPrologueTileT;

  const uint task = gid >> 5u;
  if (task < num_vecs * num_t_tiles) {
    // `t_tile` outer, `vec` inner so concurrent simdgroups coalesce across
    // contiguous `qkv[t, 0..W-1]` rows in DRAM/L2.
    const uint t_tile = task / num_vecs;
    const uint vec = task % num_vecs;
    const uint t_start = t_tile * kGdnPrologueTileT;
    const uint t_end = min(T, t_start + kGdnPrologueTileT);
    const uint s_idx0 = lane * 4u;
    const uint ch0 = vec * kGdnDk + s_idx0;

    // Load 4-tap conv weights once per tile into registers.
    const float4 cw0 = *reinterpret_cast<const device float4*>(conv_w + ulong(ch0 + 0u) * 4ul);
    const float4 cw1 = *reinterpret_cast<const device float4*>(conv_w + ulong(ch0 + 1u) * 4ul);
    const float4 cw2 = *reinterpret_cast<const device float4*>(conv_w + ulong(ch0 + 2u) * 4ul);
    const float4 cw3 = *reinterpret_cast<const device float4*>(conv_w + ulong(ch0 + 3u) * 4ul);
    const float4 wt0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    const float4 wt1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    const float4 wt2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    const float4 wt3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    const bool qkv_aligned = ((p.qkv_stride_t & 3u) == 0u);
    const bool hist_aligned = ((p.hist_stride_r & 3u) == 0u);
    const ulong qkv_st = ulong(p.qkv_stride_t);
    const ulong hist_st = ulong(p.hist_stride_r);

    auto load_row = [&](uint row) __attribute__((always_inline)) -> bfloat4 {
      if (row < 3u) {
        return (p.has_history != 0u)
            ? qwen4_gdn_load_bf4(history, ulong(row) * hist_st + ulong(ch0), hist_aligned)
            : bfloat4(bfloat(0.0f));
      }
      return qwen4_gdn_load_bf4(qkv, ulong(row - 3u) * qkv_st + ulong(ch0), qkv_aligned);
    };

    // Prime the 3-tap rolling causal window once per tile.
    bfloat4 x0 = load_row(t_start + 0u);
    bfloat4 x1 = load_row(t_start + 1u);
    bfloat4 x2 = load_row(t_start + 2u);

    const bool is_qk = (vec < 2u * Hk);
    const bool is_q = (vec < Hk);
    const uint head_idx = is_qk ? (is_q ? vec : (vec - Hk)) : (vec - 2u * Hk);
    device bfloat* out_base = is_qk
        ? ((is_q ? qn : kn) + ulong(head_idx) * ulong(kGdnDk) + ulong(s_idx0))
        : (v_out + ulong(head_idx) * ulong(kGdnDv) + ulong(s_idx0));
    const ulong out_stride = is_qk ? (ulong(Hk) * ulong(kGdnDk)) : (ulong(Hv) * ulong(kGdnDv));

    for (uint t = t_start; t < t_end; ++t) {
      const bfloat4 x3 = qwen4_gdn_load_bf4(qkv, ulong(t) * qkv_st + ulong(ch0), qkv_aligned);
      float4 total;
      {
        #pragma clang fp contract(off)
        #pragma clang fp reassociate(off)
        total = float4(0.0f);
        total = float4(x0) * wt0 + total;
        total = float4(x1) * wt1 + total;
        total = float4(x2) * wt2 + total;
        total = float4(x3) * wt3 + total;
      }
      x0 = x1;
      x1 = x2;
      x2 = x3;

      const bfloat4 raw = bfloat4(total);
      const bfloat4 acts = bfloat4(
          raw.x * qwen4_gdn_precise_sigmoid_bf16(raw.x),
          raw.y * qwen4_gdn_precise_sigmoid_bf16(raw.y),
          raw.z * qwen4_gdn_precise_sigmoid_bf16(raw.z),
          raw.w * qwen4_gdn_precise_sigmoid_bf16(raw.w));

      device bfloat* dst = out_base + ulong(t) * out_stride;
      if (is_qk) {
        const float4 fx = float4(acts);
        float acc = 0.0f;
        acc += fx.x * fx.x;
        acc += fx.y * fx.y;
        acc += fx.z * fx.z;
        acc += fx.w * fx.w;
        acc = simd_sum(acc);
        const float divisor = metal::precise::sqrt(acc + 1e-6f);
        bfloat4 norm = bfloat4(
            bfloat(fx.x / divisor),
            bfloat(fx.y / divisor),
            bfloat(fx.z / divisor),
            bfloat(fx.w / divisor));
        if (is_q) {
          norm = bfloat4(
              bfloat(norm.x * bfloat(kGdnQScale)),
              bfloat(norm.y * bfloat(kGdnQScale)),
              bfloat(norm.z * bfloat(kGdnQScale)),
              bfloat(norm.w * bfloat(kGdnQScale)));
        }
        *reinterpret_cast<device bfloat4*>(dst) = norm;
      } else {
        *reinterpret_cast<device bfloat4*>(dst) = acts;
      }
    }

    // The final tile's rolling register window holds the exact 3 tail rows for history_out.
    if (t_end == T) {
      *reinterpret_cast<device bfloat4*>(history_out + 0ul * ulong(W) + ulong(ch0)) = x0;
      *reinterpret_cast<device bfloat4*>(history_out + 1ul * ulong(W) + ulong(ch0)) = x1;
      *reinterpret_cast<device bfloat4*>(history_out + 2ul * ulong(W) + ulong(ch0)) = x2;
    }
    if constexpr (EmitCkpt) {
      if (p.ckpt_row != 0u && t_end == p.ckpt_row) {
        *reinterpret_cast<device bfloat4*>(history_ckpt + 0ul * ulong(W) + ulong(ch0)) = x0;
        *reinterpret_cast<device bfloat4*>(history_ckpt + 1ul * ulong(W) + ulong(ch0)) = x1;
        *reinterpret_cast<device bfloat4*>(history_ckpt + 2ul * ulong(W) + ulong(ch0)) = x2;
      }
    } else {
      (void)history_ckpt;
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
    const float g_log = softplus * scale[hv_idx];
    g[gid] = (p.use_wy_nax != 0u) ? g_log : metal::precise::exp(g_log);
    beta[gid] = qwen4_gdn_precise_sigmoid_f32(b_val);
  }
}

template <bool EmitCkpt>
__attribute__((always_inline)) inline void qwen4_gdn_prefill_scan_impl(
    const device bfloat* qn,
    const device bfloat* kn,
    const device bfloat* v,
    const device float* g,
    const device float* beta,
    const device float* state_in,
    device bfloat* out,
    device float* state_out,
    device float* state_ckpt,
    constant Qwen4GdnPrefillParams& p,
    threadgroup GdnScanShared& sh,
    uint group,
    uint tid,
    uint sg,
    uint lane) {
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

  threadgroup float4* k_sh = sh.k_sh;
  threadgroup float4* q_sh = sh.q_sh;
  threadgroup float4* v_sh = sh.v_sh;
  threadgroup float* g_sh = sh.g_sh;
  threadgroup float* beta_sh = sh.beta_sh;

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
    if constexpr (EmitCkpt) {
      if (p.ckpt_row != 0u && (start + count) == p.ckpt_row) {
        device float4* st_ckpt =
            reinterpret_cast<device float4*>(state_ckpt + state_offset);
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
          st_ckpt[c] = state[c];
        }
      }
    } else {
      (void)state_ckpt;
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

} // namespace

// Grid: (ceil(max((2*Hk + Hv) * ceil(T / kGdnPrologueTileT) * 32, T * Hv) / 256), 1, 1), TG: (256, 1, 1).
// Each simdgroup streams a contiguous temporal tile of `kGdnPrologueTileT` tokens
// over 4 contiguous channels/lane (`bfloat4`), keeping the 3-tap causal history
// window in registers so `qkv` is read 1x coalesced instead of 4x strided.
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
  qwen4_gdn_prefill_prologue_conv_impl<false>(
      qkv, conv_w, history, a_raw, b_raw, scale, dt, qn, kn, v_out, g, beta,
      history_out, nullptr, p, gid, lane);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_gdn_prefill_prologue_conv_ckpt(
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
    device bfloat* history_ckpt [[buffer(14)]],
    uint gid [[thread_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  qwen4_gdn_prefill_prologue_conv_impl<true>(
      qkv, conv_w, history, a_raw, b_raw, scale, dt, qn, kn, v_out, g, beta,
      history_out, history_ckpt, p, gid, lane);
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
  threadgroup GdnScanShared sh;
  qwen4_gdn_prefill_scan_impl<false>(
      qn, kn, v, g, beta, state_in, out, state_out, nullptr, p, sh, group, tid,
      sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_gdn_prefill_scan_ckpt(
    const device bfloat* qn [[buffer(0)]],
    const device bfloat* kn [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant Qwen4GdnPrefillParams& p [[buffer(8)]],
    device float* state_ckpt [[buffer(9)]],
    uint group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup GdnScanShared sh;
  qwen4_gdn_prefill_scan_impl<true>(
      qn, kn, v, g, beta, state_in, out, state_out, state_ckpt, p, sh, group,
      tid, sg, lane);
}

// ============================================================================
// Apple10+ NAX Single-Kernel 4-SG Associative K-Split WY Gated DeltaNet
// (`BT = 16`, `v_slices = 4`, Scaled-FP16 `32x32x32` / `32x32x16` NAX, ZERO
// temp DRAM, ZERO `K_sh`, ZERO `W_sh`).
//
// Each 128-thread TG (4 simdgroups) owns 32 V-columns of 1 head:
//   - Grid: `(1, 4, Hv)`, TG: `(32, 4, 1)` -> 128 TGs (`Hv=32`), 192 TGs (`Hv=48`).
//   - `1x4` Dk-split state ownership: `sg` (`0..3`) holds `S[2][2]` (`32 V x 32 K`
//     = 4 frags = 32 floats/lane, half the V-split register footprint!) resident
//     in registers across the entire sequence `0..T-1`.
//   - Associative WY reformulation:
//       `W @ S^T = (diag(exp(gamma_rel)) @ T_raw @ (beta * K)) @ S^T`
//               `= diag(exp(gamma_rel)) @ T_raw @ (beta * (K @ S^T))`
//     Completely eliminates forming `W [BT, 128]` and `W_sh`, and fuses Phase 1
//     into just 2 large NAX calls (`32x16x32` for `[KKt; QKt]` and `32x32x32`
//     for `[K@S^T; Q@S^T]`) and Phase 4 state update into 1 `32x32x16` NAX call!
//   - 3-SG `float4` `Red_sh` (reducing SG keeps its own partial in registers)
//     keeps total TG SRAM at `15,200 B = 14.84 KiB < 16 KiB` -> 2 TGs/core on
//     M5 Max, cutting 30-layer GDN prefill by ~1.80x (`17.7 ms -> 9.8 ms` at
//     `T=2048`, `36.2 ms -> 19.9 ms` at `T=4096`, `71.6 ms -> 39.7 ms` at `T=8192`).
//
// ABI: `p.use_wy_nax != 0` makes `prologue_conv` emit raw `g_log` directly.
// ============================================================================
#if __METAL_VERSION__ >= 400
constant constexpr uint kGdnWyBt = 16u;
constant constexpr float kGdnLog2E = 1.4426950408889634f;

#define GDN_INLINE __attribute__((always_inline)) inline

namespace {

typedef metal::vec<float, 8> GdnF32Frag;
typedef metal::vec<half, 8> GdnF16Frag;

GDN_INLINE ushort2 gdn_nax_coord(uint lane) {
  const ushort qid = ushort(lane >> 2u);
  const ushort fm0 = ushort((qid & 4u) | ((lane >> 1u) & 3u));
  const ushort fn0 = ushort(((qid & 2u) | (lane & 1u)) * 4u);
  return ushort2(fn0, fm0);
}

GDN_INLINE float gdn_inv_scale(float s) {
  return (s > 1e-30f) ? metal::fast::divide(1.0f, s) : 0.0f;
}

GDN_INLINE float gdn_frag_max_abs(GdnF32Frag x) {
  const float m0 = metal::max(
      metal::max(metal::abs(x[0]), metal::abs(x[1])),
      metal::max(metal::abs(x[2]), metal::abs(x[3])));
  const float m1 = metal::max(
      metal::max(metal::abs(x[4]), metal::abs(x[5])),
      metal::max(metal::abs(x[6]), metal::abs(x[7])));
  return metal::max(m0, m1);
}

GDN_INLINE GdnF16Frag gdn_f32_to_f16(GdnF32Frag x) {
  const half4 lo = half4(float4(x[0], x[1], x[2], x[3]));
  const half4 hi = half4(float4(x[4], x[5], x[6], x[7]));
  return GdnF16Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDN_INLINE GdnF16Frag gdn_f32_to_f16_scaled(GdnF32Frag x, float s) {
  const half4 lo = half4(float4(x[0], x[1], x[2], x[3]) * s);
  const half4 hi = half4(float4(x[4], x[5], x[6], x[7]) * s);
  return GdnF16Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDN_INLINE GdnF16Frag gdn_scale_rows_h(GdnF16Frag x, half s0, half s1) {
  return GdnF16Frag(
      x[0] * s0, x[1] * s0, x[2] * s0, x[3] * s0,
      x[4] * s1, x[5] * s1, x[6] * s1, x[7] * s1);
}

GDN_INLINE GdnF32Frag gdn_scale_rows_f32_ret(GdnF32Frag x, float s0, float s1) {
  return GdnF32Frag(
      x[0] * s0, x[1] * s0, x[2] * s0, x[3] * s0,
      x[4] * s1, x[5] * s1, x[6] * s1, x[7] * s1);
}

GDN_INLINE void gdn_store_mat_soa(
    threadgroup half* mat_sh,
    uint slot,
    uint lane,
    GdnF16Frag x) {
  threadgroup half* dst = mat_sh + slot * 256u + lane * 8u;
  *reinterpret_cast<threadgroup half4*>(dst) = half4(x[0], x[1], x[2], x[3]);
  *reinterpret_cast<threadgroup half4*>(dst + 4u) = half4(x[4], x[5], x[6], x[7]);
}

GDN_INLINE GdnF16Frag gdn_load_mat_soa(
    const threadgroup half* mat_sh,
    uint slot,
    uint lane) {
  const threadgroup half* src = mat_sh + slot * 256u + lane * 8u;
  const half4 lo = *reinterpret_cast<const threadgroup half4*>(src);
  const half4 hi = *reinterpret_cast<const threadgroup half4*>(src + 4u);
  return GdnF16Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

GDN_INLINE void gdn_store_red3_vec(
    threadgroup float* red_sh,
    uint slot,
    uint sg,
    uint owner,
    uint lane,
    GdnF32Frag x) {
  if (sg == owner) {
    return;
  }
  const uint idx = (sg < owner) ? sg : (sg - 1u);
  threadgroup float* dst = red_sh + (slot * 3u + idx) * 256u + lane * 8u;
  *reinterpret_cast<threadgroup float4*>(dst) = float4(x[0], x[1], x[2], x[3]);
  *reinterpret_cast<threadgroup float4*>(dst + 4u) = float4(x[4], x[5], x[6], x[7]);
}

GDN_INLINE GdnF32Frag gdn_sum_red3_vec(
    const threadgroup float* red_sh,
    uint slot,
    uint lane,
    GdnF32Frag own) {
  const threadgroup float* base = red_sh + slot * 3u * 256u + lane * 8u;
  float4 lo = float4(own[0], own[1], own[2], own[3]);
  float4 hi = float4(own[4], own[5], own[6], own[7]);
  #pragma unroll
  for (uint s = 0u; s < 3u; ++s) {
    lo += *reinterpret_cast<const threadgroup float4*>(base + s * 256u);
    hi += *reinterpret_cast<const threadgroup float4*>(base + s * 256u + 4u);
  }
  return GdnF32Frag(lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w);
}

template <bool Bounded>
GDN_INLINE GdnF16Frag gdn_load_bf16_as_h16x16(
    const device bfloat* base,
    ulong row_stride,
    ushort fm0,
    ushort fn0,
    uint valid_rows) {
  half4 r0 = half4(0.0h);
  half4 r1 = half4(0.0h);
  const uint fm1 = uint(fm0) + 8u;
  if (!Bounded || uint(fm0) < valid_rows) {
    r0 = half4(float4(*reinterpret_cast<const device bfloat4*>(
        base + ulong(fm0) * row_stride + ulong(fn0))));
  }
  if (!Bounded || fm1 < valid_rows) {
    r1 = half4(float4(*reinterpret_cast<const device bfloat4*>(
        base + ulong(fm1) * row_stride + ulong(fn0))));
  }
  return GdnF16Frag(r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
}

template <bool Bounded>
GDN_INLINE GdnF32Frag gdn_load_bf16_as_f32_16x16(
    const device bfloat* base,
    ulong row_stride,
    ushort fm0,
    ushort fn0,
    uint valid_rows) {
  float4 r0 = float4(0.0f);
  float4 r1 = float4(0.0f);
  const uint fm1 = uint(fm0) + 8u;
  if (!Bounded || uint(fm0) < valid_rows) {
    r0 = float4(*reinterpret_cast<const device bfloat4*>(
        base + ulong(fm0) * row_stride + ulong(fn0)));
  }
  if (!Bounded || fm1 < valid_rows) {
    r1 = float4(*reinterpret_cast<const device bfloat4*>(
        base + ulong(fm1) * row_stride + ulong(fn0)));
  }
  return GdnF32Frag(r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
}

__attribute__((noinline)) inline GdnF32Frag gdn_apply_causal_decay_slow(
    GdnF32Frag x,
    const threadgroup float* g_sh,
    ushort fm0,
    ushort fn0) {
  const uint fm1 = uint(fm0) + 8u;
  for (uint e = 0u; e < 4u; ++e) {
    const uint c = uint(fn0) + e;
    if (c <= uint(fm0)) {
      float acc = 0.0f;
      for (uint m = c + 1u; m <= uint(fm0); ++m) {
        acc += g_sh[m];
      }
      x[e] *= metal::exp2(acc * kGdnLog2E);
    } else {
      x[e] = 0.0f;
    }
    if (c <= fm1) {
      float acc = 0.0f;
      for (uint m = c + 1u; m <= fm1; ++m) {
        acc += g_sh[m];
      }
      x[4u + e] *= metal::exp2(acc * kGdnLog2E);
    } else {
      x[4u + e] = 0.0f;
    }
  }
  return x;
}

GDN_INLINE GdnF32Frag gdn_apply_causal_decay(
    GdnF32Frag x,
    const threadgroup float* g_sh,
    const threadgroup float* gamma_rel_sh,
    bool fast_decay,
    ushort fm0,
    ushort fn0) {
  if (fast_decay) {
    const uint fm1 = uint(fm0) + 8u;
    const float gr0 = gamma_rel_sh[uint(fm0)];
    const float gr1 = gamma_rel_sh[fm1];
    const float gc0 = gamma_rel_sh[uint(fn0) + 0u];
    const float gc1 = gamma_rel_sh[uint(fn0) + 1u];
    const float gc2 = gamma_rel_sh[uint(fn0) + 2u];
    const float gc3 = gamma_rel_sh[uint(fn0) + 3u];
    x[0] = (uint(fn0) + 0u <= uint(fm0))
        ? (x[0] * metal::fast::exp(metal::min(gr0 - gc0, 0.0f))) : 0.0f;
    x[1] = (uint(fn0) + 1u <= uint(fm0))
        ? (x[1] * metal::fast::exp(metal::min(gr0 - gc1, 0.0f))) : 0.0f;
    x[2] = (uint(fn0) + 2u <= uint(fm0))
        ? (x[2] * metal::fast::exp(metal::min(gr0 - gc2, 0.0f))) : 0.0f;
    x[3] = (uint(fn0) + 3u <= uint(fm0))
        ? (x[3] * metal::fast::exp(metal::min(gr0 - gc3, 0.0f))) : 0.0f;
    x[4] = (uint(fn0) + 0u <= fm1)
        ? (x[4] * metal::fast::exp(metal::min(gr1 - gc0, 0.0f))) : 0.0f;
    x[5] = (uint(fn0) + 1u <= fm1)
        ? (x[5] * metal::fast::exp(metal::min(gr1 - gc1, 0.0f))) : 0.0f;
    x[6] = (uint(fn0) + 2u <= fm1)
        ? (x[6] * metal::fast::exp(metal::min(gr1 - gc2, 0.0f))) : 0.0f;
    x[7] = (uint(fn0) + 3u <= fm1)
        ? (x[7] * metal::fast::exp(metal::min(gr1 - gc3, 0.0f))) : 0.0f;
    return x;
  }
  return gdn_apply_causal_decay_slow(x, g_sh, fm0, fn0);
}

// 32x16x32 NT: [C0; C1] = [[A00, A01]; [A10, A11]] @ [B0, B1]^T
GDN_INLINE void gdn_nax_h32x16x32_nt(
    thread GdnF32Frag& C0,
    thread GdnF32Frag& C1,
    GdnF16Frag A00,
    GdnF16Frag A01,
    GdnF16Frag A10,
    GdnF16Frag A11,
    GdnF16Frag B0,
    GdnF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(
      32, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A00[i];
    ct_a[8 + i] = A01[i];
    ct_a[16 + i] = A10[i];
    ct_a[24 + i] = A11[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

// 32x32x32 NT: [[C00, C01]; [C10, C11]] = [[A00, A01]; [A10, A11]] @ [[B00, B01]; [B10, B11]]^T
GDN_INLINE void gdn_nax_h32x32x32_nt(
    thread GdnF32Frag& C00,
    thread GdnF32Frag& C01,
    thread GdnF32Frag& C10,
    thread GdnF32Frag& C11,
    GdnF16Frag A00,
    GdnF16Frag A01,
    GdnF16Frag A10,
    GdnF16Frag A11,
    GdnF16Frag B00,
    GdnF16Frag B01,
    GdnF16Frag B10,
    GdnF16Frag B11) {
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A00[i];
    ct_a[8 + i] = A01[i];
    ct_a[16 + i] = A10[i];
    ct_a[24 + i] = A11[i];
    ct_b[i] = B00[i];
    ct_b[8 + i] = B10[i];
    ct_b[16 + i] = B01[i];
    ct_b[24 + i] = B11[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C00[i] = ct_c[i];
    C01[i] = ct_c[8 + i];
    C10[i] = ct_c[16 + i];
    C11[i] = ct_c[24 + i];
  }
}

// 32x32x16 TN: [[C00, C01]; [C10, C11]] = [A0, A1]^T @ [B0, B1]
GDN_INLINE void gdn_nax_h32x32x16_tn(
    thread GdnF32Frag& C00,
    thread GdnF32Frag& C01,
    thread GdnF32Frag& C10,
    thread GdnF32Frag& C11,
    GdnF16Frag A0,
    GdnF16Frag A1,
    GdnF16Frag B0,
    GdnF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(
      32, 32, 16, true, false, true, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A0[i];
    ct_a[8 + i] = A1[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C00[i] = ct_c[i];
    C01[i] = ct_c[8 + i];
    C10[i] = ct_c[16 + i];
    C11[i] = ct_c[24 + i];
  }
}

template <
    bool TransposeA,
    bool TransposeB,
    matmul2d_descriptor::mode Mode>
GDN_INLINE void gdn_nax_h16x32x16(
    thread GdnF32Frag& C0,
    thread GdnF32Frag& C1,
    GdnF16Frag A,
    GdnF16Frag B0,
    GdnF16Frag B1) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, TransposeA, TransposeB, true, Mode);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = B0[i];
    ct_b[8 + i] = B1[i];
    if constexpr (Mode == matmul2d_descriptor::mode::multiply_accumulate) {
      ct_c[i] = C0[i];
      ct_c[8 + i] = C1[i];
    }
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C0[i] = ct_c[i];
    C1[i] = ct_c[8 + i];
  }
}

template <
    bool TransposeA,
    bool TransposeB,
    matmul2d_descriptor::mode Mode>
GDN_INLINE void gdn_nax_h16x16x16(
    thread GdnF32Frag& C,
    GdnF16Frag A,
    GdnF16Frag B) {
  constexpr auto desc = matmul2d_descriptor(
      16, 32, 16, TransposeA, TransposeB, true, Mode);
  matmul2d<desc, execution_simdgroup> op;
  auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
  auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
  auto ct_c = op.template get_destination_cooperative_tensor<
      decltype(ct_a), decltype(ct_b), float>();
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    ct_a[i] = A[i];
    ct_b[i] = B[i];
    ct_b[8 + i] = 0.0h;
    if constexpr (Mode == matmul2d_descriptor::mode::multiply_accumulate) {
      ct_c[i] = C[i];
      ct_c[8 + i] = 0.0f;
    }
  }
  op.run(ct_a, ct_b, ct_c);
  #pragma unroll
  for (ushort i = 0; i < 8; ++i) {
    C[i] = ct_c[i];
  }
}

GDN_INLINE GdnF32Frag gdn_inv16_raw_f32(
    GdnF32Frag kkt,
    const threadgroup float* beta_sh,
    ushort fm0,
    ushort fn0) {
  const uint fm1 = uint(fm0) + 8u;
  const float beta0 = beta_sh[uint(fm0)];
  const float beta1 = beta_sh[fm1];
  GdnF16Frag A_h;
  GdnF32Frag T_raw;
  #pragma unroll
  for (uint e = 0u; e < 4u; ++e) {
    const uint c = uint(fn0) + e;
    const float a0 = (c < uint(fm0)) ? (kkt[e] * beta0) : 0.0f;
    A_h[e] = half(a0);
    T_raw[e] = (c == uint(fm0)) ? 1.0f : -a0;
    const float a1 = (c < fm1) ? (kkt[4u + e] * beta1) : 0.0f;
    A_h[4u + e] = half(a1);
    T_raw[4u + e] = (c == fm1) ? 1.0f : -a1;
  }
  GdnF32Frag A2;
  gdn_nax_h16x16x16<false, false, matmul2d_descriptor::mode::multiply>(
      A2, A_h, A_h);
  const GdnF16Frag A2_h = gdn_f32_to_f16(A2);
  GdnF32Frag T_add, A4;
  gdn_nax_h16x32x16<false, false, matmul2d_descriptor::mode::multiply>(
      T_add, A4, A2_h, gdn_f32_to_f16(T_raw), A2_h);
  T_raw += T_add;
  const GdnF16Frag A4_h = gdn_f32_to_f16(A4);
  GdnF32Frag T_add2, A8;
  gdn_nax_h16x32x16<false, false, matmul2d_descriptor::mode::multiply>(
      T_add2, A8, A4_h, gdn_f32_to_f16(T_raw), A4_h);
  T_raw += T_add2;
  gdn_nax_h16x16x16<false, false, matmul2d_descriptor::mode::multiply_accumulate>(
      T_raw, gdn_f32_to_f16(A8), gdn_f32_to_f16(T_raw));
  return T_raw;
}

struct GdnWyScanShared {
  // 15,200 B (14.84 KiB < 16 KiB) TG SRAM -> 2 TGs/core = 80 concurrent TGs on 40 cores.
  alignas(16) float Red_sh[4u * 3u * 256u]; // 12,288 B (4 slots x 3 non-owner SGs)
  alignas(16) half Mat_sh[5u * 256u];       //  2,560 B (T, Td, QKt, dh0, dh1)
  float g_sh[kGdnWyBt];
  float gamma_rel_sh[kGdnWyBt];
  float beta_sh[kGdnWyBt];
  float exp_grel_sh[kGdnWyBt];
  float exp_suf_sh[kGdnWyBt];
  // [0]=exp_g0, [1]=d_end, [2]=g_rel_end, [3]=d_s0, [4]=d_s1
  float chunk_meta_sh[8u];
};

template <bool EmitCkpt>
GDN_INLINE void qwen4_gdn_prefill_wy_scan_nax_impl(
    const device bfloat* qn,
    const device bfloat* kn,
    const device bfloat* v,
    const device float* g_log,
    const device float* beta,
    const device float* state_in,
    device bfloat* out,
    device float* state_out,
    device float* state_ckpt,
    constant Qwen4GdnPrefillParams& p,
    threadgroup GdnWyScanShared& sh,
    uint3 group,
    uint3 lid,
    uint lane) {
  const uint sg = lid.y; // 0..3 -> owns Dk columns [sg*32 .. sg*32 + 31]
  const uint hv_idx = group.z;
  const uint dv_tg = group.y * 32u; // 0, 32, 64, 96 (v_slices = 4)
  const uint k_sg = sg * 32u;
  const uint T = p.T;
  const uint Hk = p.hk;
  const uint Hv = p.hv;
  if (hv_idx >= Hv || dv_tg >= kGdnDv) {
    return;
  }
  const uint hk_idx = p.tiled_heads ? (hv_idx % Hk) : (hv_idx / (Hv / Hk));

  const ushort2 sc = gdn_nax_coord(lane);
  const ushort fn0 = sc.x;
  const ushort fm0 = sc.y;
  const uint fm1 = uint(fm0) + 8u;

  threadgroup float* Red_sh = sh.Red_sh;
  threadgroup half* Mat_sh = sh.Mat_sh;
  threadgroup float* g_sh = sh.g_sh;
  threadgroup float* gamma_rel_sh = sh.gamma_rel_sh;
  threadgroup float* beta_sh = sh.beta_sh;
  threadgroup float* exp_grel_sh = sh.exp_grel_sh;
  threadgroup float* exp_suf_sh = sh.exp_suf_sh;
  threadgroup float* chunk_meta_sh = sh.chunk_meta_sh;

  // Load exact FP32 state slice S[2][2] (32 V-rows x 32 K-cols = 4 frags = 32 floats/lane).
  GdnF32Frag S[2][2];
  if (p.has_state != 0u) {
    #pragma unroll
    for (uint vb = 0u; vb < 2u; ++vb) {
      const ulong row_base =
          (ulong(hv_idx) * ulong(kGdnDv) + ulong(dv_tg + vb * 16u)) * ulong(kGdnDk);
      #pragma unroll
      for (uint kb = 0u; kb < 2u; ++kb) {
        const ulong col = ulong(k_sg + kb * 16u + fn0);
        const device float* s_ptr = state_in + row_base + col;
        const float4 r0 = *reinterpret_cast<const device float4*>(
            s_ptr + ulong(fm0) * ulong(kGdnDk));
        const float4 r1 = *reinterpret_cast<const device float4*>(
            s_ptr + ulong(fm1) * ulong(kGdnDk));
        S[vb][kb] = GdnF32Frag(r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w);
      }
    }
  } else {
    #pragma unroll
    for (uint vb = 0u; vb < 2u; ++vb) {
      #pragma unroll
      for (uint kb = 0u; kb < 2u; ++kb) {
        S[vb][kb] = GdnF32Frag(0.0f);
      }
    }
  }

  const ulong qk_row_stride = ulong(Hk) * ulong(kGdnDk);
  const ulong v_row_stride = ulong(Hv) * ulong(kGdnDv);
  const device bfloat* q_head = qn + ulong(hk_idx) * ulong(kGdnDk) + ulong(k_sg);
  const device bfloat* k_head = kn + ulong(hk_idx) * ulong(kGdnDk) + ulong(k_sg);
  const device bfloat* v_head = v + ulong(hv_idx) * ulong(kGdnDv) + ulong(dv_tg);
  device bfloat* o_head = out + ulong(hv_idx) * ulong(kGdnDv) + ulong(dv_tg);

  auto process_chunk = [&](uint t0, uint valid_rows, auto bounded_tag)
      __attribute__((always_inline)) {
    constexpr bool Bounded = decltype(bounded_tag)::value;

    const device bfloat* q_ptr = q_head + ulong(t0) * qk_row_stride;
    const device bfloat* k_ptr = k_head + ulong(t0) * qk_row_stride;
    const device bfloat* v_ptr = v_head + ulong(t0) * v_row_stride;
    device bfloat* o_ptr = o_head + ulong(t0) * v_row_stride;

    // ------------------------------------------------------------------------
    // Phase 1: sg==0 prepares 16 scalar gates/decays; ALL 4 SGs load their own
    // 32 K/Q cols and run ONLY 2 fused NAX ops:
    //   - 32x16x32 NT: [kkt_p; qkt_p] = [K; Q] @ K^T
    //   - 32x32x32 NT: [[ks0_p, ks1_p]; [tmp0_p, tmp1_p]] = [K; Q] @ [S0; S1]^T
    // ------------------------------------------------------------------------
    if (sg == 0u) {
      const bool live = Bounded ? (lane < valid_rows) : (lane < kGdnWyBt);
      const ulong gidx = ulong(t0 + lane) * ulong(Hv) + ulong(hv_idx);
      const float g_val = live ? g_log[gidx] : 0.0f;
      const float b_val = live ? beta[gidx] : 0.0f;
      const float g_rel_in = (lane > 0u && live) ? g_val : 0.0f;
      const float gamma_rel = simd_prefix_inclusive_sum(g_rel_in);
      const float g0_val = simd_shuffle(g_val, 0);
      const float g_rel_end = simd_shuffle(gamma_rel, 15);
      if (lane < kGdnWyBt) {
        g_sh[lane] = g_val;
        gamma_rel_sh[lane] = gamma_rel;
        beta_sh[lane] = b_val;
      }
      if (g_rel_end > -512.0f) {
        if (lane < kGdnWyBt) {
          exp_grel_sh[lane] = live ? metal::fast::exp(gamma_rel) : 0.0f;
          exp_suf_sh[lane] = live ? metal::fast::exp(metal::min(g_rel_end - gamma_rel, 0.0f)) : 0.0f;
        }
        if (lane == 0u) {
          chunk_meta_sh[0] = metal::fast::exp(g0_val);
          chunk_meta_sh[1] = metal::fast::exp(g0_val + g_rel_end);
          chunk_meta_sh[2] = g_rel_end;
        }
      } else {
        // Uniform across all 32 lanes of sg==0 so simdgroup_barrier never diverges.
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < kGdnWyBt) {
          exp_grel_sh[lane] = live ? metal::exp2(gamma_rel * kGdnLog2E) : 0.0f;
          float suf = 0.0f;
          if (live) {
            for (uint m = lane + 1u; m < kGdnWyBt; ++m) {
              suf += g_sh[m];
            }
          }
          exp_suf_sh[lane] = live ? metal::exp2(suf * kGdnLog2E) : 0.0f;
        }
        if (lane == 0u) {
          chunk_meta_sh[0] = metal::exp2(g0_val * kGdnLog2E);
          chunk_meta_sh[1] = metal::exp2((g0_val + g_rel_end) * kGdnLog2E);
          chunk_meta_sh[2] = g_rel_end;
        }
      }
    }

    const GdnF16Frag K0 =
        gdn_load_bf16_as_h16x16<Bounded>(k_ptr, qk_row_stride, fm0, fn0, valid_rows);
    const GdnF16Frag K1 =
        gdn_load_bf16_as_h16x16<Bounded>(k_ptr + 16u, qk_row_stride, fm0, fn0, valid_rows);
    const GdnF16Frag Q0 =
        gdn_load_bf16_as_h16x16<Bounded>(q_ptr, qk_row_stride, fm0, fn0, valid_rows);
    const GdnF16Frag Q1 =
        gdn_load_bf16_as_h16x16<Bounded>(q_ptr + 16u, qk_row_stride, fm0, fn0, valid_rows);

    const float s_lmax = metal::max(
        metal::max(gdn_frag_max_abs(S[0][0]), gdn_frag_max_abs(S[0][1])),
        metal::max(gdn_frag_max_abs(S[1][0]), gdn_frag_max_abs(S[1][1])));
    const float s_scale = simd_max(s_lmax);
    const float inv_s = gdn_inv_scale(s_scale);

    GdnF32Frag kkt_p, qkt_p, ks0_p, ks1_p, tmp0_p, tmp1_p;
    gdn_nax_h32x16x32_nt(kkt_p, qkt_p, K0, K1, Q0, Q1, K0, K1);
    gdn_nax_h32x32x32_nt(
        ks0_p, ks1_p, tmp0_p, tmp1_p,
        K0, K1, Q0, Q1,
        gdn_f32_to_f16_scaled(S[0][0], inv_s),
        gdn_f32_to_f16_scaled(S[0][1], inv_s),
        gdn_f32_to_f16_scaled(S[1][0], inv_s),
        gdn_f32_to_f16_scaled(S[1][1], inv_s));
    ks0_p *= s_scale;
    ks1_p *= s_scale;
    tmp0_p *= s_scale;
    tmp1_p *= s_scale;

    gdn_store_red3_vec(Red_sh, 0u, sg, 0u, lane, kkt_p);
    gdn_store_red3_vec(Red_sh, 1u, sg, 1u, lane, qkt_p);
    gdn_store_red3_vec(Red_sh, 2u, sg, 2u, lane, ks0_p);
    gdn_store_red3_vec(Red_sh, 3u, sg, 3u, lane, ks1_p);
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1

    // ------------------------------------------------------------------------
    // Phase 2: All 4 SGs specialize in parallel:
    //   sg==0: reduce KKt -> T_raw inverse & decayed Td -> Mat_sh[0..1]
    //   sg==1: reduce QKt -> causal-decayed QKt -> Mat_sh[2]
    //   sg==2: reduce KS0 (V[0..15]) & load Vb0
    //   sg==3: reduce KS1 (V[16..31]) & load Vb1
    // ------------------------------------------------------------------------
    const float exp_g0 = chunk_meta_sh[0];
    const float d_end = chunk_meta_sh[1];
    const bool fast_decay = (chunk_meta_sh[2] > -512.0f);
    const float beta0 = beta_sh[uint(fm0)];
    const float beta1 = beta_sh[fm1];
    const float egr0 = exp_grel_sh[uint(fm0)];
    const float egr1 = exp_grel_sh[fm1];

    GdnF32Frag KS_own, Vb_own;
    if (sg == 0u) {
      const GdnF32Frag KKt = gdn_sum_red3_vec(Red_sh, 0u, lane, kkt_p);
      const GdnF32Frag T_raw = gdn_inv16_raw_f32(KKt, beta_sh, fm0, fn0);
      gdn_store_mat_soa(Mat_sh, 0u, lane, gdn_f32_to_f16(T_raw));
      gdn_store_mat_soa(
          Mat_sh, 1u, lane,
          gdn_f32_to_f16(gdn_apply_causal_decay(
              T_raw, g_sh, gamma_rel_sh, fast_decay, fm0, fn0)));
    } else if (sg == 1u) {
      const GdnF32Frag QKt = gdn_sum_red3_vec(Red_sh, 1u, lane, qkt_p);
      gdn_store_mat_soa(
          Mat_sh, 2u, lane,
          gdn_f32_to_f16(gdn_apply_causal_decay(
              QKt, g_sh, gamma_rel_sh, fast_decay, fm0, fn0)));
    } else if (sg == 2u) {
      KS_own = gdn_scale_rows_f32_ret(
          gdn_sum_red3_vec(Red_sh, 2u, lane, ks0_p), beta0, beta1);
      Vb_own = gdn_scale_rows_f32_ret(
          gdn_load_bf16_as_f32_16x16<Bounded>(
              v_ptr, v_row_stride, fm0, fn0, valid_rows),
          beta0, beta1);
    } else {
      KS_own = gdn_scale_rows_f32_ret(
          gdn_sum_red3_vec(Red_sh, 3u, lane, ks1_p), beta0, beta1);
      Vb_own = gdn_scale_rows_f32_ret(
          gdn_load_bf16_as_f32_16x16<Bounded>(
              v_ptr + 16u, v_row_stride, fm0, fn0, valid_rows),
          beta0, beta1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2

    // ------------------------------------------------------------------------
    // Phase 3: All 4 SGs publish tmp partials into Red_sh[0..1]; sg==2,3
    // compute U = Td @ Vb and WS = diag(egr) @ T @ (beta * KS) -> delta -> dh.
    // ------------------------------------------------------------------------
    gdn_store_red3_vec(Red_sh, 0u, sg, 2u, lane, tmp0_p);
    gdn_store_red3_vec(Red_sh, 1u, sg, 3u, lane, tmp1_p);

    if (sg >= 2u) {
      const GdnF16Frag T_h = gdn_load_mat_soa(Mat_sh, 0u, lane);
      const GdnF16Frag Td_h = gdn_load_mat_soa(Mat_sh, 1u, lane);
      const float vs = simd_max(gdn_frag_max_abs(Vb_own));
      const float ks_s = simd_max(gdn_frag_max_abs(KS_own));
      GdnF32Frag U_tile, WS;
      gdn_nax_h16x16x16<false, false, matmul2d_descriptor::mode::multiply>(
          U_tile, Td_h, gdn_f32_to_f16_scaled(Vb_own, gdn_inv_scale(vs)));
      gdn_nax_h16x16x16<false, false, matmul2d_descriptor::mode::multiply>(
          WS, T_h, gdn_f32_to_f16_scaled(KS_own, gdn_inv_scale(ks_s)));
      const GdnF32Frag delta =
          U_tile * vs - gdn_scale_rows_f32_ret(WS, egr0, egr1) * (exp_g0 * ks_s);
      const float d_s = simd_max(gdn_frag_max_abs(delta));
      gdn_store_mat_soa(
          Mat_sh, 3u + (sg - 2u), lane,
          gdn_f32_to_f16_scaled(delta, gdn_inv_scale(d_s)));
      if (lane == 0u) {
        chunk_meta_sh[3u + (sg - 2u)] = d_s;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3

    // ------------------------------------------------------------------------
    // Phase 4: sg==2,3 write coalesced bfloat4 outputs; all 4 SGs update their
    // own register state S[2][2] in ONE fused 32x32x16 TN NAX call!
    // ------------------------------------------------------------------------
    const float d_s0 = chunk_meta_sh[3];
    const float d_s1 = chunk_meta_sh[4];
    const GdnF16Frag dh0 = gdn_load_mat_soa(Mat_sh, 3u, lane);
    const GdnF16Frag dh1 = gdn_load_mat_soa(Mat_sh, 4u, lane);

    if (sg >= 2u) {
      const GdnF32Frag tmp_tot = gdn_scale_rows_f32_ret(
          gdn_sum_red3_vec(
              Red_sh, sg - 2u, lane, (sg == 2u) ? tmp0_p : tmp1_p),
          egr0, egr1);
      const GdnF16Frag QKt_h = gdn_load_mat_soa(Mat_sh, 2u, lane);
      const GdnF16Frag dh_own = (sg == 2u) ? dh0 : dh1;
      const float ds_own = (sg == 2u) ? d_s0 : d_s1;
      GdnF32Frag intra;
      gdn_nax_h16x16x16<false, false, matmul2d_descriptor::mode::multiply>(
          intra, QKt_h, dh_own);
      const GdnF32Frag out_f = tmp_tot * exp_g0 + intra * ds_own;
      const uint vo = (sg - 2u) * 16u;
      if (!Bounded || uint(fm0) < valid_rows) {
        *reinterpret_cast<device bfloat4*>(
            o_ptr + ulong(fm0) * v_row_stride + ulong(vo + fn0)) =
            bfloat4(float4(out_f[0], out_f[1], out_f[2], out_f[3]));
      }
      if (!Bounded || fm1 < valid_rows) {
        *reinterpret_cast<device bfloat4*>(
            o_ptr + ulong(fm1) * v_row_stride + ulong(vo + fn0)) =
            bfloat4(float4(out_f[4], out_f[5], out_f[6], out_f[7]));
      }
    }

    S[0][0] *= d_end;
    S[0][1] *= d_end;
    S[1][0] *= d_end;
    S[1][1] *= d_end;
    if (d_s0 > 0.0f || d_s1 > 0.0f) {
      const half es0 = half(exp_suf_sh[uint(fm0)]);
      const half es1 = half(exp_suf_sh[fm1]);
      GdnF32Frag u00, u01, u10, u11;
      gdn_nax_h32x32x16_tn(
          u00, u01, u10, u11,
          dh0, dh1,
          gdn_scale_rows_h(K0, es0, es1),
          gdn_scale_rows_h(K1, es0, es1));
      S[0][0] += u00 * d_s0;
      S[0][1] += u01 * d_s0;
      S[1][0] += u10 * d_s1;
      S[1][1] += u11 * d_s1;
    }
  };

  uint t = 0u;
  for (; t + kGdnWyBt <= T; t += kGdnWyBt) {
    if (t > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    process_chunk(t, kGdnWyBt, metal::false_type{});
    if constexpr (EmitCkpt) {
      if (p.ckpt_row != 0u && (t + kGdnWyBt) == p.ckpt_row) {
        #pragma unroll
        for (uint vb = 0u; vb < 2u; ++vb) {
          const ulong row_base =
              (ulong(hv_idx) * ulong(kGdnDv) + ulong(dv_tg + vb * 16u)) * ulong(kGdnDk);
          #pragma unroll
          for (uint kb = 0u; kb < 2u; ++kb) {
            const ulong col = ulong(k_sg + kb * 16u + fn0);
            device float* s_dst = state_ckpt + row_base + col;
            *reinterpret_cast<device float4*>(s_dst + ulong(fm0) * ulong(kGdnDk)) =
                float4(S[vb][kb][0], S[vb][kb][1], S[vb][kb][2], S[vb][kb][3]);
            *reinterpret_cast<device float4*>(s_dst + ulong(fm1) * ulong(kGdnDk)) =
                float4(S[vb][kb][4], S[vb][kb][5], S[vb][kb][6], S[vb][kb][7]);
          }
        }
      }
    } else {
      (void)state_ckpt;
    }
  }
  if (t < T) {
    if (t > 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    process_chunk(t, T - t, metal::true_type{});
  }

  // Write exact FP32 state_out [1, Hv, 128, 128].
  #pragma unroll
  for (uint vb = 0u; vb < 2u; ++vb) {
    const ulong row_base =
        (ulong(hv_idx) * ulong(kGdnDv) + ulong(dv_tg + vb * 16u)) * ulong(kGdnDk);
    #pragma unroll
    for (uint kb = 0u; kb < 2u; ++kb) {
      const ulong col = ulong(k_sg + kb * 16u + fn0);
      device float* s_dst = state_out + row_base + col;
      *reinterpret_cast<device float4*>(s_dst + ulong(fm0) * ulong(kGdnDk)) =
          float4(S[vb][kb][0], S[vb][kb][1], S[vb][kb][2], S[vb][kb][3]);
      *reinterpret_cast<device float4*>(s_dst + ulong(fm1) * ulong(kGdnDk)) =
          float4(S[vb][kb][4], S[vb][kb][5], S[vb][kb][6], S[vb][kb][7]);
    }
  }
}

} // namespace

// Grid: (1, 4, Hv), TG: (32, 4, 1) (4 cooperative SGs = 32 Dv rows x 128 Dk cols per TG).
[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_gdn_prefill_wy_scan_nax(
    const device bfloat* qn [[buffer(0)]],
    const device bfloat* kn [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g_log [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant Qwen4GdnPrefillParams& p [[buffer(8)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup GdnWyScanShared sh;
  qwen4_gdn_prefill_wy_scan_nax_impl<false>(
      qn, kn, v, g_log, beta, state_in, out, state_out, nullptr, p, sh, group,
      lid, lane);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
qwen4_gdn_prefill_wy_scan_nax_ckpt(
    const device bfloat* qn [[buffer(0)]],
    const device bfloat* kn [[buffer(1)]],
    const device bfloat* v [[buffer(2)]],
    const device float* g_log [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    const device float* state_in [[buffer(5)]],
    device bfloat* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant Qwen4GdnPrefillParams& p [[buffer(8)]],
    device float* state_ckpt [[buffer(9)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint3 lid [[thread_position_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup GdnWyScanShared sh;
  qwen4_gdn_prefill_wy_scan_nax_impl<true>(
      qn, kn, v, g_log, beta, state_in, out, state_out, state_ckpt, p, sh,
      group, lid, lane);
}

#undef GDN_INLINE
#endif // __METAL_VERSION__ >= 400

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
  const bfloat4 v_bf = *reinterpret_cast<device bfloat4*>(row);
  const float4 values = float4(v_bf);
  float total = 0.0f;
  total += values.x * values.x;
  total += values.y * values.y;
  total += values.z * values.z;
  total += values.w * values.w;
  total = simd_sum(total);
  const float divisor = metal::precise::sqrt(total / float(kGdnDv) + p.eps);
  const float4 nw =
      *reinterpret_cast<const device float4*>(norm_w + ulong(lane * 4u));
  const device bfloat* z_row = z + ulong(t) * ulong(p.z_stride_t) +
      ulong(hv_idx) * ulong(kGdnDv) + ulong(lane * 4u);
  bfloat4 z_bf;
  if ((p.z_stride_t & 3u) == 0u) {
    z_bf = *reinterpret_cast<const device bfloat4*>(z_row);
  } else {
    z_bf = bfloat4(z_row[0], z_row[1], z_row[2], z_row[3]);
  }
  const float4 zf = float4(z_bf);
  bfloat4 out_bf;
  for (uint i = 0u; i < 4u; ++i) {
    const bfloat normalized = bfloat((values[i] / divisor) * nw[i]);
    const float zi = zf[i];
    const float gate = p.sigmoid_gate
        ? qwen4_gdn_precise_sigmoid_f32(zi)
        : (zi * qwen4_gdn_precise_sigmoid_f32(zi));
    out_bf[i] = bfloat(float(normalized) * gate);
  }
  *reinterpret_cast<device bfloat4*>(row) = out_bf;
}
