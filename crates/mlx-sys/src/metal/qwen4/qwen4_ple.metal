// AOT Fused PLE Gate + Dilated Causal Conv + Residual kernels for
// Qwen3.8-Flash-Next (`qwen4_exp`).
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
//
// Preserves exact `decoder/ple.rs:394-441` math contract:
//   - Per-stream RMSNorm on `key` and `x` (`weight + weight_offset`, BF16 boundary)
//   - Scaled dot product / sqrt(H), exact `sign(0) == 0` signed sqrt with 1e-6 floor
//   - Precise sigmoid gate * `value` -> `gated_out` BF16
//   - Per-stream RMSNorm of `gated_out` via `g[s]^2 * sum(v^2)` trick -> `conv_in_out` BF16
//   - 4-tap dilated causal conv (k=4, d=3, keep=9) with `#pragma clang fp contract(off)`
//     and `reassociate(off)`, exact BF16 SiLU, `+ gated` (+ optional `+ x` residual),
//     plus direct `history_out [9, W]` write handling `T < 9` cleanly.

#include "qwen4_ple_abi.h"
#include <metal_simdgroup>
#include <metal_stdlib>

using namespace metal;

// Shared ABI for single-dispatch Tree PLE kernel (identical layout verified
// via static_assert in mlx_qwen4_prefill_ops.cpp).
struct Qwen4PleTreeParams {
  uint32_t rows;             // T (1..=65535; verify tree typically 1..=16)
  uint32_t hidden_size;      // H (e.g. 2560, <= 4096)
  uint32_t hc_count;         // 4 (1..=4)
  uint32_t kernel_size;      // K (e.g. 4, 1..=8)
  uint32_t dilation;         // D (e.g. 3, 1..=8; keep = (K - 1) * D)
  uint32_t has_history;      // 0 (implicit zeros) or 1
  uint32_t fuse_residual;    // 0 or 1 (+ x[t, c])
  uint32_t emit_conv_in;     // 0 or 1 (write conv_in_out[t, c] for commit tape)
  float eps;                 // rms_norm_eps (1e-6)
  float weight_offset;       // 0.0f for GGUF, 1.0f for HF centered norm
  uint32_t key_row_stride;   // elements between consecutive rows of `key` (0 -> hc_count * hidden_size)
  uint32_t value_row_stride; // elements between consecutive rows of `value` (0 -> hidden_size)
  uint32_t x_row_stride;     // elements between consecutive rows of `x` (0 -> hc_count * hidden_size)
  uint32_t pad[3];
};
static_assert(sizeof(Qwen4PleTreeParams) == 64, "Qwen4PleTreeParams ABI");

namespace {

constant constexpr uint kPleMaxStreams = 4u;
constant constexpr uint kPleMaxKernel = 8u;
constant constexpr uint kPleGateThreads = 256u;
constant constexpr uint kPleGateSimdgroups = kPleGateThreads / 32u;
constant constexpr float kPleScoreFloor = 1e-6f;

// Matches MLX `bf16_math.h` + `precise_sigmoid.metal.inc` for T = bfloat.
inline bfloat qwen4_ple_precise_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(metal::abs(float(x)));
  const bfloat ex = bfloat(metal::precise::exp(float(ax)));
  const bfloat y = bfloat(1) / (bfloat(1) + ex);
  return (x < bfloat(0)) ? y : (bfloat(1) - y);
}

// Matches `precise_sigmoid.metal.inc` for T = float.
inline float qwen4_ple_precise_sigmoid_f32(float x) {
  const float y = 1.0f / (1.0f + metal::precise::exp(metal::abs(x)));
  return (x < 0.0f) ? y : (1.0f - y);
}

inline float qwen4_ple_tg_sum(
    float val,
    threadgroup float* sg_buf,
    uint lane,
    uint sg) {
  float s = simd_sum(val);
  if (lane == 0u) {
    sg_buf[sg] = s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  if (sg == 0u) {
    const float v = (lane < kPleGateSimdgroups) ? sg_buf[lane] : 0.0f;
    total = simd_sum(v);
    if (lane == 0u) {
      sg_buf[0] = total;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float result = sg_buf[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return result;
}

// Compute `(gate, inv_conv)` for a single `(row, stream)` using the exact same
// per-stream RMSNorm + signed-sqrt sigmoid + `g^2 * sum(v^2)` math as
// `qwen4_ple_gate_bf16`.
inline void qwen4_ple_row_stream_stats(
    uint row,
    uint s,
    const device bfloat* x,
    const device bfloat* key,
    const device bfloat* value,
    const device float* norm_key_w,
    const device float* norm_query_w,
    uint H,
    uint x_stride,
    uint key_stride,
    uint value_stride,
    float eps,
    float off,
    threadgroup float* sg_buf,
    uint tid,
    uint lane,
    uint sg,
    thread float& out_gate,
    thread float& out_inv_conv) {
  const float inv_H = 1.0f / float(H);
  const float inv_sqrt_H = metal::precise::rsqrt(float(H));
  const device bfloat* x_row = x + ulong(row) * ulong(x_stride);
  const device bfloat* k_row = key + ulong(row) * ulong(key_stride);
  const device bfloat* v_row = value + ulong(row) * ulong(value_stride);
  const uint s_off = s * H;

  float k_sq = 0.0f;
  float q_sq = 0.0f;
  float val_sq = 0.0f;
  for (uint d = tid; d < H; d += kPleGateThreads) {
    const float vv = float(v_row[d]);
    const uint c = s_off + d;
    const float kv = float(k_row[c]);
    const float qv = float(x_row[c]);
    val_sq += vv * vv;
    k_sq += kv * kv;
    q_sq += qv * qv;
  }

  val_sq = qwen4_ple_tg_sum(val_sq, sg_buf, lane, sg);
  const float ks = qwen4_ple_tg_sum(k_sq, sg_buf, lane, sg);
  const float qs = qwen4_ple_tg_sum(q_sq, sg_buf, lane, sg);
  const float inv_k = metal::precise::rsqrt(ks * inv_H + eps);
  const float inv_q = metal::precise::rsqrt(qs * inv_H + eps);

  float dot = 0.0f;
  for (uint d = tid; d < H; d += kPleGateThreads) {
    const uint c = s_off + d;
    const float nk =
        float(bfloat(float(k_row[c]) * inv_k * (norm_key_w[c] + off)));
    const float nq =
        float(bfloat(float(x_row[c]) * inv_q * (norm_query_w[c] + off)));
    dot += nk * nq;
  }

  const float total_dot = qwen4_ple_tg_sum(dot, sg_buf, lane, sg);
  const float score = total_dot * inv_sqrt_H;
  const float signed_sqrt = (score == 0.0f)
      ? 0.0f
      : ((score < 0.0f)
             ? -metal::precise::sqrt(metal::max(-score, kPleScoreFloor))
             : metal::precise::sqrt(metal::max(score, kPleScoreFloor)));
  const float gs = qwen4_ple_precise_sigmoid_f32(signed_sqrt);
  out_gate = gs;
  out_inv_conv = metal::precise::rsqrt((gs * gs * val_sq) * inv_H + eps);
}

template <bool EmitCkpt>
__attribute__((always_inline)) inline void qwen4_ple_conv_residual_bf16_impl(
    const device bfloat* conv_in,
    const device bfloat* history_in,
    const device float* conv_w,
    const device bfloat* gated,
    const device bfloat* x,
    device bfloat* out,
    device bfloat* history_out,
    device bfloat* history_ckpt,
    constant Qwen4PleConvParams& p,
    uint2 tg_pos,
    uint tid,
    uint2 tg_size) {
  const uint c = tg_pos.x * tg_size.x + tid;
  const uint t = tg_pos.y;
  if (c >= p.width || t >= p.rows) {
    return;
  }

  const uint W = p.width;
  const uint K = p.kernel_size;
  const uint D = p.dilation;
  const uint keep = (K - 1u) * D;

  float acc = 0.0f;
  {
    #pragma clang fp contract(off)
    #pragma clang fp reassociate(off)
    for (uint j = 0u; j < K; ++j) {
      const uint src_row = t + j * D;
      const bfloat tap_val = (src_row < keep)
          ? (p.has_history
                 ? history_in[ulong(src_row) * ulong(W) + ulong(c)]
                 : bfloat(0.0f))
          : conv_in[ulong(src_row - keep) * ulong(W) + ulong(c)];
      const float product =
          float(tap_val) * conv_w[ulong(c) * ulong(K) + ulong(j)];
      acc = product + acc;
    }
  }

  const bfloat raw = bfloat(acc);
  const bfloat act = raw * qwen4_ple_precise_sigmoid_bf16(raw);
  const ulong idx = ulong(t) * ulong(W) + ulong(c);
  const bfloat ple = act + gated[idx];
  out[idx] = p.fuse_residual ? (x[idx] + ple) : ple;

  // Directly write `history_out [keep, W]` from `t == 0`, handling `T < keep`
  // (mixing old `history_in` tail with `conv_in`) and `T >= keep` uniformly.
  if (t == 0u) {
    for (uint r = 0u; r < keep; ++r) {
      const uint src = p.rows + r;
      const bfloat hval = (src < keep)
          ? (p.has_history
                 ? history_in[ulong(src) * ulong(W) + ulong(c)]
                 : bfloat(0.0f))
          : conv_in[ulong(src - keep) * ulong(W) + ulong(c)];
      history_out[ulong(r) * ulong(W) + ulong(c)] = hval;
    }
    if constexpr (EmitCkpt) {
      if (p.ckpt_row != 0u) {
        for (uint r = 0u; r < keep; ++r) {
          const uint src = p.ckpt_row + r;
          const bfloat hval = (src < keep)
              ? (p.has_history
                     ? history_in[ulong(src) * ulong(W) + ulong(c)]
                     : bfloat(0.0f))
              : conv_in[ulong(src - keep) * ulong(W) + ulong(c)];
          history_ckpt[ulong(r) * ulong(W) + ulong(c)] = hval;
        }
      }
    } else {
      (void)history_ckpt;
    }
  }
}

} // namespace

// Grid: (T, 1, 1), TG: (256, 1, 1) (8 simdgroups).
[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_ple_gate_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* key [[buffer(1)]],
    const device bfloat* value [[buffer(2)]],
    const device float* norm_key_w [[buffer(3)]],
    const device float* norm_query_w [[buffer(4)]],
    const device float* norm_conv_w [[buffer(5)]],
    device bfloat* gated_out [[buffer(6)]],
    device bfloat* conv_in_out [[buffer(7)]],
    constant Qwen4PleGateParams& p [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  if (row >= p.rows) {
    return;
  }
  const uint H = p.hidden_size;
  const uint hc = min(p.hc_count, kPleMaxStreams);
  const uint W = hc * H;
  const float inv_H = 1.0f / float(H);
  const float off = p.weight_offset;

  const device bfloat* x_row = x + ulong(row) * ulong(W);
  const device bfloat* k_row = key + ulong(row) * ulong(W);
  const device bfloat* v_row = value + ulong(row) * ulong(H);
  device bfloat* g_row = gated_out + ulong(row) * ulong(W);
  device bfloat* ci_row = conv_in_out + ulong(row) * ulong(W);

  threadgroup float sg_buf[kPleGateSimdgroups];

  // Pass 1: per-stream RMSNorm denominators for key and x, plus sum(value^2) once.
  float k_sq[kPleMaxStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float q_sq[kPleMaxStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  float val_sq = 0.0f;

  for (uint d = tid; d < H; d += kPleGateThreads) {
    const float vv = float(v_row[d]);
    val_sq += vv * vv;
    for (uint s = 0u; s < hc; ++s) {
      const uint c = s * H + d;
      const float kv = float(k_row[c]);
      const float qv = float(x_row[c]);
      k_sq[s] += kv * kv;
      q_sq[s] += qv * qv;
    }
  }

  val_sq = qwen4_ple_tg_sum(val_sq, sg_buf, lane, sg);
  float inv_k[kPleMaxStreams];
  float inv_q[kPleMaxStreams];
  for (uint s = 0u; s < hc; ++s) {
    const float ks = qwen4_ple_tg_sum(k_sq[s], sg_buf, lane, sg);
    const float qs = qwen4_ple_tg_sum(q_sq[s], sg_buf, lane, sg);
    inv_k[s] = metal::precise::rsqrt(ks * inv_H + p.eps);
    inv_q[s] = metal::precise::rsqrt(qs * inv_H + p.eps);
  }

  // Pass 2: dot product of normalized key and normalized query (BF16 boundary).
  float dots[kPleMaxStreams] = {0.0f, 0.0f, 0.0f, 0.0f};
  for (uint d = tid; d < H; d += kPleGateThreads) {
    for (uint s = 0u; s < hc; ++s) {
      const uint c = s * H + d;
      const float nk =
          float(bfloat(float(k_row[c]) * inv_k[s] * (norm_key_w[c] + off)));
      const float nq =
          float(bfloat(float(x_row[c]) * inv_q[s] * (norm_query_w[c] + off)));
      dots[s] += nk * nq;
    }
  }

  const float inv_sqrt_H = metal::precise::rsqrt(float(H));
  float gate[kPleMaxStreams];
  float inv_conv[kPleMaxStreams];
  for (uint s = 0u; s < hc; ++s) {
    const float total_dot = qwen4_ple_tg_sum(dots[s], sg_buf, lane, sg);
    const float score = total_dot * inv_sqrt_H;
    // Exact `ple.rs:416-418` zero-sign invariant: sign(0) == 0.
    const float signed_sqrt = (score == 0.0f)
        ? 0.0f
        : ((score < 0.0f)
               ? -metal::precise::sqrt(metal::max(-score, kPleScoreFloor))
               : metal::precise::sqrt(metal::max(score, kPleScoreFloor)));
    const float gs = qwen4_ple_precise_sigmoid_f32(signed_sqrt);
    gate[s] = gs;
    // Norm-conv scaling trick: avoids re-reading `gated_out` from DRAM.
    inv_conv[s] = metal::precise::rsqrt((gs * gs * val_sq) * inv_H + p.eps);
  }

  // Pass 3: write BF16 `gated_out` and normalized `conv_in_out`.
  for (uint d = tid; d < H; d += kPleGateThreads) {
    const float vv = float(v_row[d]);
    for (uint s = 0u; s < hc; ++s) {
      const uint c = s * H + d;
      const bfloat gv = bfloat(gate[s] * vv);
      g_row[c] = gv;
      ci_row[c] = bfloat((float(gv) * inv_conv[s]) * (norm_conv_w[c] + off));
    }
  }
}

// Grid: (ceil(width / 256), T, 1), TG: (256, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_ple_conv_residual_bf16(
    const device bfloat* conv_in [[buffer(0)]],
    const device bfloat* history_in [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device bfloat* gated [[buffer(3)]],
    const device bfloat* x [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device bfloat* history_out [[buffer(6)]],
    constant Qwen4PleConvParams& p [[buffer(7)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  qwen4_ple_conv_residual_bf16_impl<false>(
      conv_in, history_in, conv_w, gated, x, out, history_out, nullptr, p,
      tg_pos, tid, tg_size);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_ple_conv_residual_ckpt_bf16(
    const device bfloat* conv_in [[buffer(0)]],
    const device bfloat* history_in [[buffer(1)]],
    const device float* conv_w [[buffer(2)]],
    const device bfloat* gated [[buffer(3)]],
    const device bfloat* x [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    device bfloat* history_out [[buffer(6)]],
    constant Qwen4PleConvParams& p [[buffer(7)]],
    device bfloat* history_ckpt [[buffer(8)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]]) {
  qwen4_ple_conv_residual_bf16_impl<true>(
      conv_in, history_in, conv_w, gated, x, out, history_out, history_ckpt, p,
      tg_pos, tid, tg_size);
}

// Single-dispatch Fused Tree PLE Gate + Dilated Depthwise Conv1d + SiLU + Residual.
// Grid: (hc_count, rows, 1), TG: (256, 1, 1) (8 simdgroups).
// Walks `parent_idx[row]` back `(K - 1) * D` steps in strides of `D` (pulling
// in-tree ancestors on the fly via `(gate, inv_conv)` and pre-tree `history_in`
// once past root `-1`), producing exact `out [..., W]` and optional
// `conv_in_out [rows, W]` (for `PleVerifyTape` / `commit_tree_metal`) in ONE
// dispatch with zero temporary allocations.
[[kernel, max_total_threads_per_threadgroup(256)]] void
qwen4_ple_gate_conv_tree_strided_bf16(
    const device bfloat* x [[buffer(0)]],
    const device bfloat* key [[buffer(1)]],
    const device bfloat* value [[buffer(2)]],
    const device float* norm_key_w [[buffer(3)]],
    const device float* norm_query_w [[buffer(4)]],
    const device float* norm_conv_w [[buffer(5)]],
    const device float* conv_w [[buffer(6)]],
    const device bfloat* history_in [[buffer(7)]],
    const device int* parent_idx [[buffer(8)]],
    device bfloat* out [[buffer(9)]],
    device bfloat* conv_in_out [[buffer(10)]],
    constant Qwen4PleTreeParams& p [[buffer(11)]],
    uint2 tg_pos [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  const uint s = tg_pos.x;
  const uint row = tg_pos.y;
  const uint hc = min(p.hc_count, kPleMaxStreams);
  const uint K = min(p.kernel_size, kPleMaxKernel);
  if (s >= hc || row >= p.rows || K == 0u) {
    return;
  }

  const uint H = p.hidden_size;
  const uint W = hc * H;
  const uint x_stride = (p.x_row_stride != 0u) ? p.x_row_stride : W;
  const uint key_stride = (p.key_row_stride != 0u) ? p.key_row_stride : W;
  const uint value_stride = (p.value_row_stride != 0u) ? p.value_row_stride : H;
  const uint D = p.dilation;
  const int keep = int((K - 1u) * D);
  const float off = p.weight_offset;

  // Resolve all `K` dilated ancestor taps uniformly across the threadgroup.
  int taps[kPleMaxKernel];
  int cur = int(row);
  for (int j = int(K) - 1; j >= 0; --j) {
    taps[j] = cur;
    if (j > 0) {
      for (uint step = 0u; step < D; ++step) {
        if (cur >= 0 && cur < int(p.rows)) {
          cur = parent_idx[cur];
        } else {
          cur = cur - 1;
        }
      }
    }
  }

  threadgroup float sg_buf[kPleGateSimdgroups];

  float tap_gate[kPleMaxKernel];
  float tap_inv_conv[kPleMaxKernel];
  qwen4_ple_row_stream_stats(
      row, s, x, key, value, norm_key_w, norm_query_w, H, x_stride, key_stride,
      value_stride, p.eps, off, sg_buf, tid, lane, sg, tap_gate[K - 1u],
      tap_inv_conv[K - 1u]);

  for (uint j = 0u; j + 1u < K; ++j) {
    const int tr = taps[j];
    if (tr >= 0 && tr < int(p.rows)) {
      bool reused = false;
      if (tr == int(row)) {
        tap_gate[j] = tap_gate[K - 1u];
        tap_inv_conv[j] = tap_inv_conv[K - 1u];
        reused = true;
      } else {
        for (uint m = 0u; m < j; ++m) {
          if (taps[m] == tr) {
            tap_gate[j] = tap_gate[m];
            tap_inv_conv[j] = tap_inv_conv[m];
            reused = true;
            break;
          }
        }
      }
      if (!reused) {
        qwen4_ple_row_stream_stats(
            uint(tr), s, x, key, value, norm_key_w, norm_query_w, H, x_stride,
            key_stride, value_stride, p.eps, off, sg_buf, tid, lane, sg,
            tap_gate[j], tap_inv_conv[j]);
      }
    } else {
      tap_gate[j] = 0.0f;
      tap_inv_conv[j] = 0.0f;
    }
  }

  const uint s_off = s * H;
  const float g_cur = tap_gate[K - 1u];
  const float ic_cur = tap_inv_conv[K - 1u];

  for (uint d = tid; d < H; d += kPleGateThreads) {
    const uint c = s_off + d;
    const float ncw = norm_conv_w[c] + off;
    const float v_cur = float(value[ulong(row) * ulong(value_stride) + ulong(d)]);
    const bfloat gv_cur = bfloat(g_cur * v_cur);
    const bfloat ci_cur = bfloat((float(gv_cur) * ic_cur) * ncw);
    const ulong idx = ulong(row) * ulong(W) + ulong(c);
    if (p.emit_conv_in != 0u) {
      conv_in_out[idx] = ci_cur;
    }

    float acc = 0.0f;
    {
      #pragma clang fp contract(off)
      #pragma clang fp reassociate(off)
      for (uint j = 0u; j < K; ++j) {
        bfloat tap_val;
        const int tr = taps[j];
        if (j + 1u == K) {
          tap_val = ci_cur;
        } else if (tr >= 0 && tr < int(p.rows)) {
          const float v_anc =
              float(value[ulong(tr) * ulong(value_stride) + ulong(d)]);
          const bfloat gv_anc = bfloat(tap_gate[j] * v_anc);
          tap_val = bfloat((float(gv_anc) * tap_inv_conv[j]) * ncw);
        } else {
          const int hidx = tr + keep;
          tap_val = (p.has_history != 0u && hidx >= 0 && hidx < keep)
              ? history_in[ulong(hidx) * ulong(W) + ulong(c)]
              : bfloat(0.0f);
        }
        const float product =
            float(tap_val) * conv_w[ulong(c) * ulong(K) + ulong(j)];
        acc = product + acc;
      }
    }

    const bfloat raw = bfloat(acc);
    const bfloat act = raw * qwen4_ple_precise_sigmoid_bf16(raw);
    const bfloat ple = act + gv_cur;
    const ulong x_idx = ulong(row) * ulong(x_stride) + ulong(c);
    out[idx] = (p.fuse_residual != 0u) ? (x[x_idx] + ple) : ple;
  }
}
