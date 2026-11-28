// AOT Grouped MoE Metal kernels for Qwen3.8-Flash-Next (E <= 512, top_k <= 16).
// Unified routed (Q4_K / Q5_K gate/up + Affine Q5_1 / Q8_0 down) + shared (Affine Q8_0).
// 100% GPU-resident grouping + indirect dispatch + NAX / direct-gather COL execution.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "qwen4_moe_abi.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Common Quantization Decode & Activation Helpers
// ============================================================================

inline void q4_load_bf16_32(
    device const bfloat* src,
    thread float4 (&x0)[4],
    thread float4 (&x1)[4]) {
  const device uint4* p = reinterpret_cast<device const uint4*>(src);
  const uint4 a = p[0];
  const uint4 b = p[1];
  const uint4 c = p[2];
  const uint4 d = p[3];
  x0[0] = float4(as_type<bfloat4>(a.xy));
  x0[1] = float4(as_type<bfloat4>(a.zw));
  x0[2] = float4(as_type<bfloat4>(b.xy));
  x0[3] = float4(as_type<bfloat4>(b.zw));
  x1[0] = float4(as_type<bfloat4>(c.xy));
  x1[1] = float4(as_type<bfloat4>(c.zw));
  x1[2] = float4(as_type<bfloat4>(d.xy));
  x1[3] = float4(as_type<bfloat4>(d.zw));
}

inline float q4_sum_bf16_32(const thread float4 (&x0)[4], const thread float4 (&x1)[4]) {
  const float4 s0 = (x0[0] + x0[1]) + (x0[2] + x0[3]);
  const float4 s1 = (x1[0] + x1[1]) + (x1[2] + x1[3]);
  const float4 s = s0 + s1;
  return (s.x + s.y) + (s.z + s.w);
}

inline void q4_decode_q4_32_regs(uint4 packed, thread uchar4 (&cw)[8]) {
  const uint w0 = packed.x;
  const uint w1 = packed.y;
  const uint w2 = packed.z;
  const uint w3 = packed.w;
  cw[0] = uchar4(w0 & 15u, (w0 >> 4u) & 15u, (w0 >> 8u) & 15u, (w0 >> 12u) & 15u);
  cw[1] = uchar4((w0 >> 16u) & 15u, (w0 >> 20u) & 15u, (w0 >> 24u) & 15u, w0 >> 28u);
  cw[2] = uchar4(w1 & 15u, (w1 >> 4u) & 15u, (w1 >> 8u) & 15u, (w1 >> 12u) & 15u);
  cw[3] = uchar4((w1 >> 16u) & 15u, (w1 >> 20u) & 15u, (w1 >> 24u) & 15u, w1 >> 28u);
  cw[4] = uchar4(w2 & 15u, (w2 >> 4u) & 15u, (w2 >> 8u) & 15u, (w2 >> 12u) & 15u);
  cw[5] = uchar4((w2 >> 16u) & 15u, (w2 >> 20u) & 15u, (w2 >> 24u) & 15u, w2 >> 28u);
  cw[6] = uchar4(w3 & 15u, (w3 >> 4u) & 15u, (w3 >> 8u) & 15u, (w3 >> 12u) & 15u);
  cw[7] = uchar4((w3 >> 16u) & 15u, (w3 >> 20u) & 15u, (w3 >> 24u) & 15u, w3 >> 28u);
}

inline uchar4 q4_unpack_q5_4(uint bits20) {
  return uchar4(
      uchar(bits20 & 31u),
      uchar((bits20 >> 5u) & 31u),
      uchar((bits20 >> 10u) & 31u),
      uchar((bits20 >> 15u) & 31u));
}

inline void q4_decode_q5_32_regs(const device uint* w_ptr, thread uchar4 (&cw)[8]) {
  const uint w0 = w_ptr[0];
  const uint w1 = w_ptr[1];
  const uint w2 = w_ptr[2];
  const uint w3 = w_ptr[3];
  const uint w4 = w_ptr[4];
  cw[0] = q4_unpack_q5_4(w0);
  cw[1] = q4_unpack_q5_4((w0 >> 20u) | (w1 << 12u));
  cw[2] = q4_unpack_q5_4(w1 >> 8u);
  cw[3] = q4_unpack_q5_4((w1 >> 28u) | (w2 << 4u));
  cw[4] = q4_unpack_q5_4((w2 >> 16u) | (w3 << 16u));
  cw[5] = q4_unpack_q5_4(w3 >> 4u);
  cw[6] = q4_unpack_q5_4((w3 >> 24u) | (w4 << 8u));
  cw[7] = q4_unpack_q5_4(w4 >> 12u);
}

inline float q4_dot_u8_32_regs(
    const thread uchar4 (&cw)[8],
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(cw[0]), x0[0]);
  acc += dot(float4(cw[1]), x0[1]);
  acc += dot(float4(cw[2]), x0[2]);
  acc += dot(float4(cw[3]), x0[3]);
  acc += dot(float4(cw[4]), x1[0]);
  acc += dot(float4(cw[5]), x1[1]);
  acc += dot(float4(cw[6]), x1[2]);
  acc += dot(float4(cw[7]), x1[3]);
  return acc;
}

inline float q4_dot_q8_32_u4(
    uint4 p0,
    uint4 p1,
    const thread float4 (&x0)[4],
    const thread float4 (&x1)[4]) {
  float acc = dot(float4(as_type<uchar4>(p0.x)), x0[0]);
  acc += dot(float4(as_type<uchar4>(p0.y)), x0[1]);
  acc += dot(float4(as_type<uchar4>(p0.z)), x0[2]);
  acc += dot(float4(as_type<uchar4>(p0.w)), x0[3]);
  acc += dot(float4(as_type<uchar4>(p1.x)), x1[0]);
  acc += dot(float4(as_type<uchar4>(p1.y)), x1[1]);
  acc += dot(float4(as_type<uchar4>(p1.z)), x1[2]);
  acc += dot(float4(as_type<uchar4>(p1.w)), x1[3]);
  return acc;
}

// Raw integer staging into `half` (0-ULP exact for all u4/u5/u8 codes 0..255).
inline void q4_stage_q4_32_raw_half(uint4 packed, threadgroup half* dst) {
  uchar4 cw[8];
  q4_decode_q4_32_regs(packed, cw);
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = half4(cw[j]);
  }
}

inline void q4_stage_q5_32_raw_half(const device uint* w_ptr, threadgroup half* dst) {
  uchar4 cw[8];
  q4_decode_q5_32_regs(w_ptr, cw);
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
#pragma unroll
  for (uint j = 0u; j < 8u; ++j) {
    dst4[j] = half4(cw[j]);
  }
}

inline void q4_stage_q8_32_raw_half(uint4 w0, uint4 w1, threadgroup half* dst) {
  threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(dst);
  dst4[0] = half4(as_type<uchar4>(w0.x));
  dst4[1] = half4(as_type<uchar4>(w0.y));
  dst4[2] = half4(as_type<uchar4>(w0.z));
  dst4[3] = half4(as_type<uchar4>(w0.w));
  dst4[4] = half4(as_type<uchar4>(w1.x));
  dst4[5] = half4(as_type<uchar4>(w1.y));
  dst4[6] = half4(as_type<uchar4>(w1.z));
  dst4[7] = half4(as_type<uchar4>(w1.w));
}

// Compute the 8 row sums of an [8, 32] bfloat slice using 32 lanes (4 lanes/row).
inline void q4_compute_tile_xsum8(
    device const bfloat* x_tile,
    uint K,
    uint step,
    uint lane,
    threadgroup float* dst_xs) {
  const uint r = lane >> 2u;
  const uint c = (lane & 3u) * 8u;
  const uint4 a = *reinterpret_cast<device const uint4*>(
      x_tile + ulong(r) * K + step * 32u + c);
  const float4 s4 = float4(as_type<bfloat4>(a.xy)) + float4(as_type<bfloat4>(a.zw));
  float s = (s4.x + s4.y) + (s4.z + s4.w);
  s += simd_shuffle_xor(s, 1u);
  s += simd_shuffle_xor(s, 2u);
  if ((lane & 3u) == 0u) {
    dst_xs[r] = s;
  }
}

template <int KLanes>
inline float q4_reduce_k_lanes(float v) {
  if constexpr (KLanes >= 32) v += simd_shuffle_down(v, 16);
  if constexpr (KLanes >= 16) v += simd_shuffle_down(v, 8);
  if constexpr (KLanes >= 8)  v += simd_shuffle_down(v, 4);
  if constexpr (KLanes >= 4)  v += simd_shuffle_down(v, 2);
  if constexpr (KLanes >= 2)  v += simd_shuffle_down(v, 1);
  return v;
}

// Exact routed SwiGLU matching `shared_expert_decode.metal.inc`:
// `precise_sigmoid(T(g)) * T(g) * T(u)`.
inline bfloat q4_routed_swiglu(float g_f32, float u_f32) {
  const bfloat gate = bfloat(g_f32);
  const bfloat up = bfloat(u_f32);
  const bfloat abs_g = bfloat(metal::fabs(float(gate)));
  const bfloat exp_g = bfloat(metal::precise::exp(float(abs_g)));
  const bfloat y = bfloat(1.0f / float(bfloat(1.0f + float(exp_g))));
  const bfloat sig = (gate < bfloat(0.0f)) ? y : bfloat(1.0f - float(y));
  const bfloat silu = bfloat(float(sig) * float(gate));
  return bfloat(float(silu) * float(up));
}

// Exact shared SwiGLU matching `shared_expert_decode.metal.inc`:
// `sigmoid_table[as_type<ushort>(T(g))] * T(g) * T(u)`.
inline bfloat q4_shared_swiglu(float g_f32, float u_f32, device const bfloat* sigmoid_table) {
  const bfloat gate = bfloat(g_f32);
  const bfloat up = bfloat(u_f32);
  const bfloat sig = sigmoid_table[as_type<ushort>(gate)];
  const bfloat silu = bfloat(sig * gate);
  return bfloat(silu * up);
}

// ============================================================================
// Stage 1: GPU Grouping (1 TG x 512 threads, E <= 512)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_moe_group(
    device const uint* selected [[buffer(0)]],
    device Q4MoeTile* tiles [[buffer(1)]],
    device Q4MoeTileCount* tile_count [[buffer(2)]],
    device uint* routes [[buffer(3)]],
    device uint* inverse [[buffer(4)]],
    device uint* tile_lists [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup atomic_uint counts[512];
  threadgroup uint totals_t[16];
  threadgroup uint totals_s[16];
  threadgroup uint16_t tg_sel[512];
  threadgroup atomic_uint col_cnt;
  threadgroup atomic_uint nax_cnt;
  threadgroup uint routed_tiles_tg;

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
  if (tid == 0u) {
    atomic_store_explicit(&col_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&nax_cnt, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_routes = p.rows * p.top_k;
  const bool use_tg_sel = total_routes <= 512u;
  for (uint r = tid; r < total_routes; r += 512u) {
    const uint e = selected[r];
    if (use_tg_sel) {
      tg_sel[r] = uint16_t(e < p.experts ? e : 0xFFFFu);
    }
    if (e < p.experts) {
      atomic_fetch_add_explicit(counts + e, 1u, memory_order_relaxed);
    } else {
      inverse[r] = ~0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint count = tid < p.experts
      ? atomic_load_explicit(counts + tid, memory_order_relaxed)
      : 0u;
  const uint nt = (count + p.tile_rows - 1u) / p.tile_rows;

  // 16-SG exclusive prefix sums for tile offsets (`nt`) and packed slot offsets (`count`).
  uint tile_start = simd_prefix_exclusive_sum(nt);
  uint slot_start = simd_prefix_exclusive_sum(count);
  if (lane == 31u) {
    totals_t[sg] = tile_start + nt;
    totals_s[sg] = slot_start + count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    tile_start += totals_t[i];
    slot_start += totals_s[i];
  }
  if (tid == 511u) {
    routed_tiles_tg = tile_start + nt;
  }

  const uint col_hidden_base = p.max_nax_tiles * p.tile_rows;
  for (uint t = 0u; t < nt; ++t) {
    const uint tile_idx = tile_start + t;
    const uint live = min(p.tile_rows, count - t * p.tile_rows);
    const uint sbase = slot_start + t * p.tile_rows;
    if (live <= p.col_cutoff) {
      const uint pos = atomic_fetch_add_explicit(&col_cnt, 1u, memory_order_relaxed);
      tile_lists[pos] = tile_idx;
      tiles[tile_idx] = {tid, live, sbase, col_hidden_base + sbase};
    } else {
      const uint pos = atomic_fetch_add_explicit(&nax_cnt, 1u, memory_order_relaxed);
      tile_lists[p.max_tiles + pos] = tile_idx;
      tiles[tile_idx] = {tid, live, sbase, pos * p.tile_rows};
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Deterministic in-order route scatter per expert (zero atomics).
  if (tid < p.experts && count > 0u) {
    uint slot = 0u;
    if (use_tg_sel) {
      for (uint r = 0u; r < total_routes; ++r) {
        if (uint(tg_sel[r]) == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    } else {
      for (uint r = 0u; r < total_routes; ++r) {
        if (selected[r] == tid) {
          const uint pos = slot_start + slot;
          routes[pos] = r / p.top_k;
          inverse[r] = pos;
          ++slot;
        }
      }
    }
  }

  // Unified shared expert tiles (expert == E, ALWAYS routed to nax_list).
  const uint routed_tiles = routed_tiles_tg;
  const uint shared_tiles = (p.rows + p.tile_rows - 1u) / p.tile_rows;
  for (uint t = tid; t < shared_tiles; t += 512u) {
    const uint tile_idx = routed_tiles + t;
    const uint live = min(p.tile_rows, p.rows - t * p.tile_rows);
    const uint sbase = total_routes + t * p.tile_rows;
    const uint pos = atomic_fetch_add_explicit(&nax_cnt, 1u, memory_order_relaxed);
    tile_lists[p.max_tiles + pos] = tile_idx;
    tiles[tile_idx] = {p.experts, live, sbase, pos * p.tile_rows};
  }
  for (uint r = tid; r < p.rows; r += 512u) {
    routes[total_routes + r] = r;
    inverse[total_routes + r] = total_routes + r;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    const uint c_tiles = atomic_load_explicit(&col_cnt, memory_order_relaxed);
    const uint n_tiles = atomic_load_explicit(&nax_cnt, memory_order_relaxed);

    tile_count->total_tiles = live_tiles;
    tile_count->col_tiles = c_tiles;
    tile_count->nax_tiles = n_tiles;

    tile_count->gather_grid[0] = n_tiles;
    tile_count->gather_grid[1] = (p.hidden + 255u) / 256u;
    tile_count->gather_grid[2] = 1u;

    tile_count->col_gu_grid[0] = c_tiles > 0u ? ((p.intermediate + 7u) / 8u) : 0u;
    tile_count->col_gu_grid[1] = c_tiles;
    tile_count->col_gu_grid[2] = 1u;

    tile_count->nax_gu_grid[0] = n_tiles > 0u ? ((p.intermediate + 31u) / 32u) : 0u;
    tile_count->nax_gu_grid[1] = n_tiles;
    tile_count->nax_gu_grid[2] = 1u;

    tile_count->col_dn_grid[0] = c_tiles > 0u ? ((p.hidden + 15u) / 16u) : 0u;
    tile_count->col_dn_grid[1] = c_tiles;
    tile_count->col_dn_grid[2] = 1u;

    tile_count->nax_dn_grid[0] = n_tiles > 0u ? ((p.hidden + 63u) / 64u) : 0u;
    tile_count->nax_dn_grid[1] = n_tiles;
    tile_count->nax_dn_grid[2] = 1u;
  }
}

// ============================================================================
// Stage 2: Indirect Gather (nax_tiles ONLY, zero-padded to 8 rows)
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_gather(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const Q4MoeTileCount* count [[buffer(4)]],
    device bfloat* gathered [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  if (group.x >= count->nax_tiles) return;
  const uint col = group.y * 256u + (tid & 31u) * 8u;
  if (col >= p.hidden) return;

  const uint tile_idx = tile_lists[p.max_tiles + group.x];
  const Q4MoeTile t = tiles[tile_idx];
  const uint row_i = tid >> 5u; // 0..7
  uint4 val = uint4(0u);
  if (row_i < t.rows) {
    const uint tok = routes[t.slot_base + row_i];
    val = *reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden + col);
  }
  *reinterpret_cast<device uint4*>(
      gathered + ulong(t.aux_base + row_i) * p.hidden + col) = val;
}

// ============================================================================
// Stage 3A: Direct-Gather COL Gate/Up + SwiGLU (routed tiles, live_rows 1..2)
// ============================================================================

template <int GateBits>
inline void qwen4_moe_col_gu_run(
    device const bfloat* x,
    device const uint* routes,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->col_tiles) return;
  constexpr uint kLanes = 8u;
  const uint k_lane = lane & 7u;
  const uint r_id = lane >> 3u; // 0..3
  const uint col = group.x * 8u + sg * 4u + r_id;
  if (col >= p.intermediate) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;

  const ulong row_idx = ulong(t.expert) * I + col;
  const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
  const device uint* gw_row = rg_w + row_idx * row_w_words;
  const device uchar2* gs_row =
      reinterpret_cast<device const uchar2*>(rg_s) + row_idx * ulong(n_groups);
  const device half2* gb_row =
      reinterpret_cast<device const half2*>(rg_b) + row_idx * ulong(n_super);

  const device uint* uw_row = ru_w + row_idx * row_w_words;
  const device uchar2* us_row =
      reinterpret_cast<device const uchar2*>(ru_s) + row_idx * ulong(n_groups);
  const device half2* ub_row =
      reinterpret_cast<device const half2*>(ru_b) + row_idx * ulong(n_super);

  const uint rx0 = routes[t.slot_base];
  const device bfloat* xp0 = x + ulong(rx0) * K;
  const uint rx1 = (n_rows > 1u) ? routes[t.slot_base + 1u] : rx0;
  const device bfloat* xp1 = x + ulong(rx1) * K;

  float ag0 = 0.0f, au0 = 0.0f;
  float ag1 = 0.0f, au1 = 0.0f;
  for (uint sb = 0u; sb < n_super; ++sb) {
    const uint g = (sb << 3u) + k_lane;
    const half2 gdm = gb_row[sb];
    const half2 udm = ub_row[sb];
    const uchar2 gsm = gs_row[g];
    const uchar2 usm = us_row[g];
    const float gs = float(gdm.x) * float(gsm.x);
    const float gb = -(float(gdm.y) * float(gsm.y));
    const float us = float(udm.x) * float(usm.x);
    const float ub = -(float(udm.y) * float(usm.y));

    uchar4 gw[8], uw[8];
    if constexpr (GateBits == 4) {
      const uint4 gp = *reinterpret_cast<device const uint4*>(gw_row + ulong(g) * 4ul);
      const uint4 up = *reinterpret_cast<device const uint4*>(uw_row + ulong(g) * 4ul);
      q4_decode_q4_32_regs(gp, gw);
      q4_decode_q4_32_regs(up, uw);
    } else {
      q4_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
      q4_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
    }

    const uint k0 = g << 5u;
    float4 x0[4], x1[4];
    q4_load_bf16_32(xp0 + k0, x0, x1);
    const float xsum0 = q4_sum_bf16_32(x0, x1);
    ag0 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum0);
    au0 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum0);

    if (n_rows > 1u) {
      q4_load_bf16_32(xp1 + k0, x0, x1);
      const float xsum1 = q4_sum_bf16_32(x0, x1);
      ag1 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum1);
      au1 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum1);
    }
  }

  ag0 = q4_reduce_k_lanes<kLanes>(ag0);
  au0 = q4_reduce_k_lanes<kLanes>(au0);
  if (k_lane == 0u) {
    hidden[ulong(t.aux_base) * I + col] = q4_routed_swiglu(ag0, au0);
  }
  if (n_rows > 1u) {
    ag1 = q4_reduce_k_lanes<kLanes>(ag1);
    au1 = q4_reduce_k_lanes<kLanes>(au1);
    if (k_lane == 0u) {
      hidden[ulong(t.aux_base + 1u) * I + col] = q4_routed_swiglu(ag1, au1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_gu_q4k(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_run<4>(
      x, routes, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_gu_q5k(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_run<5>(
      x, routes, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, group, lane, sg);
}

// ============================================================================
// Stage 3B: 2-SG NAX Gate/Up + SwiGLU (routed live >= 3 AND unified shared Q8_0)
// ============================================================================

template <int GateBits>
inline void qwen4_moe_nax_gu_run(
    device bfloat* gathered,
    device const bfloat* sigmoid_table,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const uint* rg_w,
    device const uchar* rg_s,
    device const half* rg_b,
    device const uint* ru_w,
    device const uchar* ru_s,
    device const half* ru_b,
    device const Q4MoeTileCount* count,
    device bfloat* hidden,
    constant Q4MoeParams& p,
    device const uint* sg_w,
    device const half* sg_s,
    device const half* sg_b,
    device const uint* su_w,
    device const half* su_s,
    device const half* su_b,
    threadgroup half* stage,
    threadgroup float* sg_sc,
    threadgroup float* sg_bi,
    threadgroup float* sg_xs,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->nax_tiles) return;
  const uint tile_idx = tile_lists[p.max_tiles + group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const bool is_shared = (t.expert == p.experts);
  const bool is_up = (sg == 1u);
  device bfloat* x_tile = gathered + ulong(t.aux_base) * K;
  threadgroup half* my_stage = stage + sg * 2048u;
  threadgroup float* my_sc_base = sg_sc + sg * 64u;
  threadgroup float* my_bi_base = sg_bi + sg * 64u;
  threadgroup float* my_xs_base = sg_xs + sg * 16u;

  constexpr auto desc = matmul2d_descriptor(
      8, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), 8}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + 1024u, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, 8>(0, 0);
  auto b0 = bt0.template slice<32, 32>(0, 0);
  auto b1 = bt1.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  if (is_shared) {
    const uint row_idx = origin + lane;
    const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
        (is_up ? su_w : sg_w) + ulong(row_idx) * ulong(K >> 2u));
    const device half* s_row = (is_up ? su_s : sg_s) + ulong(row_idx) * ulong(n_steps);
    const device half* b_row = (is_up ? su_b : sg_b) + ulong(row_idx) * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      q4_stage_q8_32_raw_half(
          w_u4[step * 2u], w_u4[step * 2u + 1u],
          my_stage + buf * 1024u + lane * 32u);
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  } else {
    const ulong row_idx = ulong(t.expert) * I + origin + lane;
    const uint n_super = K >> 8u;
    const device uint* w_row =
        (is_up ? ru_w : rg_w) + row_idx * (ulong(n_steps) * ulong(GateBits));
    const device uchar2* s_row =
        reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
        row_idx * ulong(n_steps);
    const device half2* b_row =
        reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b) +
        row_idx * ulong(n_super);

    half2 cur_dm = b_row[0];
    for (uint step = 0u; step < n_steps; ++step) {
      if ((step & 7u) == 0u && step > 0u) {
        cur_dm = b_row[step >> 3u];
      }
      const uchar2 sm = s_row[step];
      const uint buf = step & 1u;
      threadgroup half* dst = my_stage + buf * 1024u + lane * 32u;
      if constexpr (GateBits == 4) {
        const uint4 packed = *reinterpret_cast<device const uint4*>(w_row + ulong(step) * 4ul);
        q4_stage_q4_32_raw_half(packed, dst);
      } else {
        q4_stage_q5_32_raw_half(w_row + ulong(step) * 5ul, dst);
      }
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(cur_dm.x) * float(sm.x);
      bi_ptr[lane] = -(float(cur_dm.y) * float(sm.y));
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* gate_f32 = reinterpret_cast<threadgroup float*>(stage);
  if (!is_up) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        gate_f32[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (is_up) {
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint c = uint(idx[0]);
        const ulong dst_idx = ulong(t.aux_base + r) * I + origin + c;
        if (r < t.rows) {
          const float gv = gate_f32[r * 32u + c];
          const float uv = float(acc[i]);
          hidden[dst_idx] = is_shared
              ? q4_shared_swiglu(gv, uv, sigmoid_table)
              : q4_routed_swiglu(gv, uv);
        } else {
          hidden[dst_idx] = bfloat(0.0f);
        }
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_gu_q4k(
    device bfloat* gathered [[buffer(0)]],
    device const bfloat* sigmoid_table [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    device const uint* sg_w [[buffer(13)]],
    device const half* sg_s [[buffer(14)]],
    device const half* sg_b [[buffer(15)]],
    device const uint* su_w [[buffer(16)]],
    device const half* su_s [[buffer(17)]],
    device const half* su_b [[buffer(18)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_gu_run<4>(
      gathered, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_gu_q5k(
    device bfloat* gathered [[buffer(0)]],
    device const bfloat* sigmoid_table [[buffer(1)]],
    device const Q4MoeTile* tiles [[buffer(2)]],
    device const uint* tile_lists [[buffer(3)]],
    device const uint* rg_w [[buffer(4)]],
    device const uchar* rg_s [[buffer(5)]],
    device const half* rg_b [[buffer(6)]],
    device const uint* ru_w [[buffer(7)]],
    device const uchar* ru_s [[buffer(8)]],
    device const half* ru_b [[buffer(9)]],
    device const Q4MoeTileCount* count [[buffer(10)]],
    device bfloat* hidden [[buffer(11)]],
    constant Q4MoeParams& p [[buffer(12)]],
    device const uint* sg_w [[buffer(13)]],
    device const half* sg_s [[buffer(14)]],
    device const half* sg_b [[buffer(15)]],
    device const uint* su_w [[buffer(16)]],
    device const half* su_s [[buffer(17)]],
    device const half* su_b [[buffer(18)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_gu_run<5>(
      gathered, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b, ru_w, ru_s, ru_b,
      count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

// ============================================================================
// Stage 4A: COL Down (routed tiles, live_rows 1..2, Affine Q5_1 or Q8_0)
// ============================================================================

template <int DownBits>
inline void qwen4_moe_col_dn_run(
    device const bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->col_tiles) return;
  constexpr uint kLanes = 4u;
  const uint k_lane = lane & 3u;
  const uint r_id = lane >> 2u; // 0..7
  const uint col = group.x * 16u + sg * 8u + r_id;
  if (col >= p.hidden) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const uint K = p.intermediate;
  const uint D = p.hidden;
  const uint n_groups = K >> 5u;

  const ulong row_idx = ulong(t.expert) * D + col;
  const device uint* w_row = rd_w + row_idx * (ulong(n_groups) * ulong(DownBits));
  const device half* s_row = rd_s + row_idx * ulong(n_groups);
  const device half* b_row = rd_b + row_idx * ulong(n_groups);

  const device bfloat* x0_row = hidden + ulong(t.aux_base) * K;
  const device bfloat* x1_row = hidden + ulong(t.aux_base + 1u) * K;

  float a0 = 0.0f;
  float a1 = 0.0f;
  for (uint g = k_lane; g < n_groups; g += kLanes) {
    const float sc = float(s_row[g]);
    const float bi = float(b_row[g]);
    const uint k0 = g << 5u;
    if constexpr (DownBits == 5) {
      uchar4 cw[8];
      q4_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
      float4 x0[4], x1[4];
      q4_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        q4_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    } else {
      const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
      const uint4 p0 = w_u4[g * 2u];
      const uint4 p1 = w_u4[g * 2u + 1u];
      float4 x0[4], x1[4];
      q4_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        q4_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    }
  }

  a0 = q4_reduce_k_lanes<kLanes>(a0);
  if (k_lane == 0u) {
    projected[ulong(t.slot_base) * D + col] = bfloat(a0);
  }
  if (n_rows > 1u) {
    a1 = q4_reduce_k_lanes<kLanes>(a1);
    if (k_lane == 0u) {
      projected[ulong(t.slot_base + 1u) * D + col] = bfloat(a1);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_dn_a5(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_col_dn_a8(
    device const bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_dn_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p, group, lane, sg);
}

// ============================================================================
// Stage 4B: 2-SG NAX Down (BN=64, routed Affine Q5_1/Q8_0 AND shared Q8_0)
// ============================================================================

template <int DownBits>
inline void qwen4_moe_nax_dn_run(
    device bfloat* hidden,
    device const Q4MoeTile* tiles,
    device const uint* tile_lists,
    device const Q4MoeTileCount* count,
    device const uint* rd_w,
    device const half* rd_s,
    device const half* rd_b,
    device bfloat* projected,
    constant Q4MoeParams& p,
    device const uint* sd_w,
    device const half* sd_s,
    device const half* sd_b,
    threadgroup half* stage,
    threadgroup float* sg_sc,
    threadgroup float* sg_bi,
    threadgroup float* sg_xs,
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->nax_tiles) return;
  const uint D = p.hidden;
  const uint K = p.intermediate;
  const uint origin = group.x * 64u + sg * 32u;
  if (origin >= D) return;

  const uint tile_idx = tile_lists[p.max_tiles + group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const bool is_shared = (t.expert == p.experts);

  device bfloat* x_tile = hidden + ulong(t.aux_base) * K;
  threadgroup half* my_stage = stage + sg * 2048u;
  threadgroup float* my_sc_base = sg_sc + sg * 64u;
  threadgroup float* my_bi_base = sg_bi + sg * 64u;
  threadgroup float* my_xs_base = sg_xs + sg * 16u;

  constexpr auto desc = matmul2d_descriptor(
      8, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<device bfloat, dextents<int, 2>, tensor_inline> at(
      x_tile, dextents<int, 2>{int(K), 8}, array<int, 2>{1, int(K)});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt0(
      my_stage, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt1(
      my_stage + 1024u, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, 8>(0, 0);
  auto b0 = bt0.template slice<32, 32>(0, 0);
  auto b1 = bt1.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  if (is_shared) {
    const uint row_idx = origin + lane;
    const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
        sd_w + ulong(row_idx) * ulong(K >> 2u));
    const device half* s_row = sd_s + ulong(row_idx) * ulong(n_steps);
    const device half* b_row = sd_b + ulong(row_idx) * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      q4_stage_q8_32_raw_half(
          w_u4[step * 2u], w_u4[step * 2u + 1u],
          my_stage + buf * 1024u + lane * 32u);
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  } else {
    const ulong row_idx = ulong(t.expert) * D + origin + lane;
    const device uint* w_row = rd_w + row_idx * (ulong(n_steps) * ulong(DownBits));
    const device half* s_row = rd_s + row_idx * ulong(n_steps);
    const device half* b_row = rd_b + row_idx * ulong(n_steps);
    for (uint step = 0u; step < n_steps; ++step) {
      const uint buf = step & 1u;
      threadgroup half* dst = my_stage + buf * 1024u + lane * 32u;
      if constexpr (DownBits == 5) {
        q4_stage_q5_32_raw_half(w_row + ulong(step) * 5ul, dst);
      } else {
        const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
        q4_stage_q8_32_raw_half(w_u4[step * 2u], w_u4[step * 2u + 1u], dst);
      }
      threadgroup float* sc_ptr = my_sc_base + buf * 32u;
      threadgroup float* bi_ptr = my_bi_base + buf * 32u;
      threadgroup float* xs_ptr = my_xs_base + buf * 8u;
      sc_ptr[lane] = float(s_row[step]);
      bi_ptr[lane] = float(b_row[step]);
      q4_compute_tile_xsum8(x_tile, K, step, lane, xs_ptr);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      auto av = at.template slice<32, 8>(int(step * 32u), 0);
      if (buf) {
        op.run(av, b1, tmp);
      } else {
        op.run(av, b0, tmp);
      }
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              sc_ptr[uint(idx[0])],
              xs_ptr[uint(idx[1])] * bi_ptr[uint(idx[0])]);
        }
      }
    }
  }

#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (!acc.is_valid_element(i)) continue;
    const auto idx = acc.get_multidimensional_index(i);
    const uint r = uint(idx[1]);
    const uint c = uint(idx[0]);
    if (r < t.rows) {
      projected[ulong(t.slot_base + r) * D + origin + c] = bfloat(float(acc[i]));
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_dn_a5(
    device bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_dn_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void qwen4_moe_nax_dn_a8(
    device bfloat* hidden [[buffer(0)]],
    device const Q4MoeTile* tiles [[buffer(1)]],
    device const uint* tile_lists [[buffer(2)]],
    device const Q4MoeTileCount* count [[buffer(3)]],
    device const uint* rd_w [[buffer(4)]],
    device const half* rd_s [[buffer(5)]],
    device const half* rd_b [[buffer(6)]],
    device bfloat* projected [[buffer(7)]],
    constant Q4MoeParams& p [[buffer(8)]],
    device const uint* sd_w [[buffer(9)]],
    device const half* sd_s [[buffer(10)]],
    device const half* sd_b [[buffer(11)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup half stage[4096]; // 8 KB
  threadgroup float sg_sc[2 * 2 * 32];
  threadgroup float sg_bi[2 * 2 * 32];
  threadgroup float sg_xs[2 * 2 * 8];
  qwen4_moe_nax_dn_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, stage, sg_sc, sg_bi, sg_xs, group, lane, sg);
}

// ============================================================================
// Stage 5: Atomic-Free Exact 8-Lane Fold + Shared Gate Sigmoid Combine
// ============================================================================

template <typename P>
inline void qwen4_moe_combine_run(
    device const bfloat* projected,
    device const uint* inverse,
    device const P* scores,
    device const bfloat* shared_gate,
    device const bfloat* sigmoid_table,
    device bfloat* out,
    constant Q4MoeParams& p,
    uint2 group,
    uint tid) {
  const uint row = group.x;
  const uint col = group.y * 256u + tid;
  if (row >= p.rows || col >= p.hidden) return;

  const uint base = row * p.top_k;
  P totals[8];
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    totals[i] = P(0.0f);
  }
  for (uint slot = 0u; slot < p.top_k; ++slot) {
    const uint pos = inverse[base + slot];
    const bfloat val = (pos != ~0u)
        ? projected[ulong(pos) * p.hidden + col]
        : bfloat(0.0f);
    volatile float prod = float(P(val)) * float(scores[base + slot]);
    totals[slot & 7u] = P(P(prod) + totals[slot & 7u]);
  }
  P total = totals[0];
#pragma unroll
  for (uint i = 1u; i < 8u; ++i) {
    total = P(totals[i] + total);
  }
  const uint shared_pos = inverse[p.rows * p.top_k + row];
  const bfloat shared_val = projected[ulong(shared_pos) * p.hidden + col];
  const bfloat sg_val = sigmoid_table[as_type<ushort>(shared_gate[row])];
  const bfloat shared_term = bfloat(sg_val * shared_val);
  out[ulong(row) * p.hidden + col] = bfloat(bfloat(total) + shared_term);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_combine_bf16(
    device const bfloat* projected [[buffer(0)]],
    device const uint* inverse [[buffer(1)]],
    device const bfloat* scores [[buffer(2)]],
    device const bfloat* shared_gate [[buffer(3)]],
    device const bfloat* sigmoid_table [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  qwen4_moe_combine_run<bfloat>(
      projected, inverse, scores, shared_gate, sigmoid_table, out, p, group, tid);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen4_moe_combine_f32(
    device const bfloat* projected [[buffer(0)]],
    device const uint* inverse [[buffer(1)]],
    device const float* scores [[buffer(2)]],
    device const bfloat* shared_gate [[buffer(3)]],
    device const bfloat* sigmoid_table [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    constant Q4MoeParams& p [[buffer(6)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
  qwen4_moe_combine_run<float>(
      projected, inverse, scores, shared_gate, sigmoid_table, out, p, group, tid);
}
