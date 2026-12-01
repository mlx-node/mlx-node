// AOT Grouped MoE Metal kernels for Qwen3.8-Flash-Next (E <= 512, top_k <= 16).
// Unified routed (Q4_K / Q5_K gate/up + Affine Q5_1 / Q8_0 down) + shared (Affine Q8_0).
// 100% GPU-resident grouping + indirect dispatch + NAX / direct-gather COL execution.
// Compiled into `paged_attn.metallib` with `-fno-fast-math` (0 JIT).
#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
#include "qwen4_moe_abi.h"
#include "../common/moe_common.h"

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// Common Quantization Decode & Activation Helpers
// ============================================================================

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
  moe_decode_q5_32_regs(w_ptr, cw);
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

// Exact routed SwiGLU matching `precise_sigmoid.metal.inc` + `quantized_expert_decode.metal.inc`:
// `T silu = T(precise_sigmoid(gate) * gate); T(silu * up)`.
inline bfloat q4_precise_sigmoid(bfloat x) {
  const bfloat ex = bfloat(metal::precise::exp(metal::fabs(float(x))));
  const auto y = 1 / (1 + ex);
  return (x < 0) ? y : 1 - y;
}

inline bfloat q4_routed_swiglu(float g_f32, float u_f32) {
  const bfloat gate = bfloat(g_f32);
  const bfloat up = bfloat(u_f32);
  const bfloat silu = bfloat(q4_precise_sigmoid(gate) * gate);
  return bfloat(silu * up);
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
      moe_decode_q5_32_regs(gw_row + ulong(g) * 5ul, gw);
      moe_decode_q5_32_regs(uw_row + ulong(g) * 5ul, uw);
    }

    const uint k0 = g << 5u;
    float4 x0[4], x1[4];
    moe_load_bf16_32(xp0 + k0, x0, x1);
    const float xsum0 = q4_sum_bf16_32(x0, x1);
    ag0 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum0);
    au0 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum0);

    if (n_rows > 1u) {
      moe_load_bf16_32(xp1 + k0, x0, x1);
      const float xsum1 = q4_sum_bf16_32(x0, x1);
      ag1 += fma(gs, q4_dot_u8_32_regs(gw, x0, x1), gb * xsum1);
      au1 += fma(us, q4_dot_u8_32_regs(uw, x0, x1), ub * xsum1);
    }
  }

  ag0 = moe_reduce_k_lanes<kLanes>(ag0);
  au0 = moe_reduce_k_lanes<kLanes>(au0);
  if (k_lane == 0u) {
    hidden[ulong(t.aux_base) * I + col] = q4_routed_swiglu(ag0, au0);
  }
  if (n_rows > 1u) {
    ag1 = moe_reduce_k_lanes<kLanes>(ag1);
    au1 = moe_reduce_k_lanes<kLanes>(au1);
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
      moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
      float4 x0[4], x1[4];
      moe_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        moe_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    } else {
      const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
      const uint4 p0 = w_u4[g * 2u];
      const uint4 p1 = w_u4[g * 2u + 1u];
      float4 x0[4], x1[4];
      moe_load_bf16_32(x0_row + k0, x0, x1);
      a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      if (n_rows > 1u) {
        moe_load_bf16_32(x1_row + k0, x0, x1);
        a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
      }
    }
  }

  a0 = moe_reduce_k_lanes<kLanes>(a0);
  if (k_lane == 0u) {
    projected[ulong(t.slot_base) * D + col] = bfloat(a0);
  }
  if (n_rows > 1u) {
    a1 = moe_reduce_k_lanes<kLanes>(a1);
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

// ============================================================================
// Unified M = 1..=32 Planner (Optional LPT Sort, tile_rows in {8, 16})
// ============================================================================

[[kernel, max_total_threads_per_threadgroup(512)]] void qwen4_moe_plan_m16(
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
  threadgroup uint totals_h[16];
  threadgroup uint totals_l[16];
  threadgroup uint16_t tg_sel[512];
  threadgroup uint tile_meta[2];

  atomic_store_explicit(counts + tid, 0u, memory_order_relaxed);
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
  const uint my_light =
      (nt > 0u && (count - (nt - 1u) * p.tile_rows) <= 3u) ? 1u : 0u;
  const uint my_heavy = nt - my_light;

  uint tile_start = simd_prefix_exclusive_sum(nt);
  uint slot_start = simd_prefix_exclusive_sum(count);
  uint heavy_start = simd_prefix_exclusive_sum(my_heavy);
  uint light_start = simd_prefix_exclusive_sum(my_light);
  if (lane == 31u) {
    totals_t[sg] = tile_start + nt;
    totals_s[sg] = slot_start + count;
    totals_h[sg] = heavy_start + my_heavy;
    totals_l[sg] = light_start + my_light;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = 0u; i < sg; ++i) {
    tile_start += totals_t[i];
    slot_start += totals_s[i];
    heavy_start += totals_h[i];
    light_start += totals_l[i];
  }
  if (tid == 511u) {
    tile_meta[0] = tile_start + nt;
    tile_meta[1] = heavy_start + my_heavy;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint routed_tiles = tile_meta[0];
  const uint routed_heavy = tile_meta[1];
  const uint shared_tiles = p.shared_active != 0u
      ? ((p.rows + p.tile_rows - 1u) / p.tile_rows)
      : 0u;
  const uint shared_light =
      (shared_tiles > 0u && (p.rows - (shared_tiles - 1u) * p.tile_rows) <= 3u)
          ? 1u
          : 0u;
  const uint shared_heavy = shared_tiles - shared_light;
  const bool lpt = (p.flags & 1u) != 0u;

  for (uint t = 0u; t < nt; ++t) {
    const uint tile_idx = tile_start + t;
    const uint live = min(p.tile_rows, count - t * p.tile_rows);
    const uint sbase = slot_start + t * p.tile_rows;
    tiles[tile_idx] = {tid, live, sbase, sbase};
    if (lpt) {
      if (live >= 4u) {
        tile_lists[shared_heavy + heavy_start + t] = tile_idx;
      } else {
        tile_lists[shared_heavy + routed_heavy + shared_light + light_start] = tile_idx;
      }
    } else {
      tile_lists[tile_idx] = tile_idx;
    }
  }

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

  for (uint t = tid; t < shared_tiles; t += 512u) {
    const uint tile_idx = routed_tiles + t;
    const uint live = min(p.tile_rows, p.rows - t * p.tile_rows);
    const uint sbase = total_routes + t * p.tile_rows;
    tiles[tile_idx] = {p.experts, live, sbase, sbase};
    if (lpt) {
      if (live >= 4u) {
        tile_lists[t] = tile_idx;
      } else {
        tile_lists[shared_heavy + routed_heavy] = tile_idx;
      }
    } else {
      tile_lists[tile_idx] = tile_idx;
    }
  }
  for (uint r = tid; r < p.rows; r += 512u) {
    routes[total_routes + r] = r;
    inverse[total_routes + r] = total_routes + r;
  }

  if (tid == 0u) {
    const uint live_tiles = routed_tiles + shared_tiles;
    tile_count->total_tiles = live_tiles;
    tile_count->col_tiles = live_tiles;
    tile_count->nax_tiles = live_tiles;

    tile_count->gather_grid[0] = 0u;
    tile_count->gather_grid[1] = 0u;
    tile_count->gather_grid[2] = 0u;

    tile_count->col_gu_grid[0] = live_tiles > 0u ? ((p.intermediate + 15u) / 16u) : 0u;
    tile_count->col_gu_grid[1] = live_tiles;
    tile_count->col_gu_grid[2] = 1u;

    tile_count->nax_gu_grid[0] = live_tiles > 0u ? ((p.intermediate + 31u) / 32u) : 0u;
    tile_count->nax_gu_grid[1] = live_tiles;
    tile_count->nax_gu_grid[2] = 1u;

    tile_count->col_dn_grid[0] = live_tiles > 0u ? ((p.hidden + 31u) / 32u) : 0u;
    tile_count->col_dn_grid[1] = live_tiles;
    tile_count->col_dn_grid[2] = 1u;

    tile_count->nax_dn_grid[0] = live_tiles > 0u ? ((p.hidden + 63u) / 64u) : 0u;
    tile_count->nax_dn_grid[1] = live_tiles;
    tile_count->nax_dn_grid[2] = 1u;
  }
}

// ============================================================================
// Unified Direct-Gather NAX Gate/Up (`m8k1`, `m8k2`, `m16_unified`)
//   - Direct-gather from `x[routes[...]]` (ZERO `qwen4_moe_gather` dispatch!)
//   - Handles BOTH routed (Q4_K/Q5_K) AND shared (`expert == E`, Q8_0)
//   - `t.rows <= SimdCutoff`: coalesced SIMD path (no NAX padding waste)
//   - `t.rows > SimdCutoff`:  MPP `matmul2d(TileRows, 32, 32)` with KParts in {1, 2}
// ============================================================================

template <int GateBits, ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_gu_unified_run(
    device const bfloat* x,
    device const uint* routes,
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
    threadgroup bfloat* stage_x,
    threadgroup half* stage_w,
    threadgroup float* stage_sc,
    threadgroup float* stage_bi,
    threadgroup float* stage_xs,
    threadgroup uint* tg_rx,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= count->total_tiles) return;
  const uint K = p.hidden;
  const uint I = p.intermediate;
  const uint origin = group.x * 32u;
  if (origin >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const bool is_up = (sub_sg == 1u);

  if (n_rows <= SimdCutoff) {
    const uint k_lane = lane & 7u;
    const uint r_id = lane >> 3u; // 0..3
    const uint n_super = K >> 8u;
    const uint n_groups = K >> 5u;
    const uint sb_begin = (part * n_super) / KParts;
    const uint sb_end = ((part + 1u) * n_super) / KParts;
    const uint rx0 = routes[t.slot_base];
    const uint rx1 = (n_rows > 1u) ? routes[t.slot_base + 1u] : rx0;
    const uint rx2 = (n_rows > 2u) ? routes[t.slot_base + 2u] : rx0;
    const device bfloat* xp0 = x + ulong(rx0) * K;
    const device bfloat* xp1 = x + ulong(rx1) * K;
    const device bfloat* xp2 = x + ulong(rx2) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    for (uint cb = 0u; cb < 8u; ++cb) {
      const uint col_local = cb * 4u + r_id;
      const uint col = origin + col_local;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < I) {
        if (is_shared) {
          const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
              (is_up ? su_w : sg_w) + ulong(col) * ulong(K >> 2u));
          const device half* s_row = (is_up ? su_s : sg_s) + ulong(col) * ulong(n_groups);
          const device half* b_row = (is_up ? su_b : sg_b) + ulong(col) * ulong(n_groups);
          const uint g_begin = sb_begin << 3u;
          const uint g_end = sb_end << 3u;
          for (uint g = g_begin + k_lane; g < g_end; g += 8u) {
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint4 p0 = w_u4[g * 2u];
            const uint4 p1 = w_u4[g * 2u + 1u];
            const uint k0 = g << 5u;
            float4 x0[4], x1[4];
            moe_load_bf16_32(xp0 + k0, x0, x1);
            a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            if (n_rows > 1u) {
              moe_load_bf16_32(xp1 + k0, x0, x1);
              a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
            if (n_rows > 2u) {
              moe_load_bf16_32(xp2 + k0, x0, x1);
              a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
          }
        } else {
          const ulong row_idx = ulong(t.expert) * I + col;
          const ulong row_w_words = ulong(n_groups) * ulong(GateBits);
          const device uint* w_row = (is_up ? ru_w : rg_w) + row_idx * row_w_words;
          const device uchar2* s_row =
              reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
              row_idx * ulong(n_groups);
          const device half2* b_row =
              reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b) +
              row_idx * ulong(n_super);
          for (uint sb = sb_begin; sb < sb_end; ++sb) {
            const uint g = (sb << 3u) + k_lane;
            const half2 dm = b_row[sb];
            const uchar2 sm = s_row[g];
            const float sc = float(dm.x) * float(sm.x);
            const float bi = -(float(dm.y) * float(sm.y));
            uchar4 cw[8];
            if constexpr (GateBits == 4) {
              const uint4 gp = *reinterpret_cast<device const uint4*>(w_row + ulong(g) * 4ul);
              q4_decode_q4_32_regs(gp, cw);
            } else {
              moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
            }
            const uint k0 = g << 5u;
            float4 x0[4], x1[4];
            moe_load_bf16_32(xp0 + k0, x0, x1);
            a0 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            if (n_rows > 1u) {
              moe_load_bf16_32(xp1 + k0, x0, x1);
              a1 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
            if (n_rows > 2u) {
              moe_load_bf16_32(xp2 + k0, x0, x1);
              a2 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
          }
        }
      }
      a0 = moe_reduce_k_lanes<8>(a0);
      if (k_lane == 0u) {
        part_f32[sg * kRowBuf + col_local] = a0;
      }
      if (n_rows > 1u) {
        a1 = moe_reduce_k_lanes<8>(a1);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 32u + col_local] = a1;
        }
      }
      if (n_rows > 2u) {
        a2 = moe_reduce_k_lanes<8>(a2);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 64u + col_local] = a2;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && origin + lane < I) {
      for (uint r = 0u; r < n_rows; ++r) {
        float gv = part_f32[0u * kRowBuf + r * 32u + lane];
        float uv = part_f32[1u * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          gv += part_f32[2u * kRowBuf + r * 32u + lane];
          uv += part_f32[3u * kRowBuf + r * 32u + lane];
        }
        hidden[ulong(t.slot_base + r) * I + origin + lane] = is_shared
            ? q4_shared_swiglu(gv, uv, sigmoid_table)
            : q4_routed_swiglu(gv, uv);
      }
    }
    return;
  }

  // NAX direct-gather path (`n_rows > SimdCutoff`).
  if (tid < uint(TileRows)) {
    tg_rx[tid] = (tid < n_rows) ? routes[t.slot_base + tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup bfloat* my_sx = stage_x + part * uint(TileRows) * 32u;
  threadgroup half* my_sw = stage_w + sg * 1024u;
  threadgroup float* my_sc = stage_sc + sg * 32u;
  threadgroup float* my_bi = stage_bi + sg * 32u;
  threadgroup float* my_xs = stage_xs + part * uint(TileRows);

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at(
      my_sx, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, TileRows>(0, 0);
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint max_iters = (n_steps + KParts - 1u) / KParts;
  const uint local_tid = sub_sg * 32u + lane;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < I;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            (is_up ? su_w : sg_w) + ulong(min(col_lane, I - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? (is_up ? su_s : sg_s) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? (is_up ? su_b : sg_b) + ulong(min(col_lane, I - 1u)) * ulong(n_steps)
      : nullptr;

  const ulong r_row_idx = ulong(t.expert) * I + min(col_lane, I - 1u);
  const uint n_super = K >> 8u;
  const device uint* rw_row = !is_shared
      ? (is_up ? ru_w : rg_w) + r_row_idx * (ulong(n_steps) * ulong(GateBits))
      : nullptr;
  const device uchar2* rs_row = !is_shared
      ? reinterpret_cast<device const uchar2*>(is_up ? ru_s : rg_s) +
            r_row_idx * ulong(n_steps)
      : nullptr;
  const device half2* rb_row = !is_shared
      ? reinterpret_cast<device const half2*>(is_up ? ru_b : rg_b) +
            r_row_idx * ulong(n_super)
      : nullptr;

  for (uint it = 0u; it < max_iters; ++it) {
    const uint step = step_begin + it;
    const bool active = step < step_end;
    if (active) {
      if constexpr (TileRows == 8) {
        if (sub_sg == 0u) {
          const uint r = lane >> 2u;
          const uint c = (lane & 3u) * 8u;
          const uint4 xv = (r < n_rows)
              ? *reinterpret_cast<device const uint4*>(
                    x + ulong(tg_rx[r]) * K + step * 32u + c)
              : uint4(0u);
          *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
          const float4 s4 =
              float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
          float s = (s4.x + s4.y) + (s4.z + s4.w);
          s += simd_shuffle_xor(s, 1u);
          s += simd_shuffle_xor(s, 2u);
          if ((lane & 3u) == 0u) {
            my_xs[r] = s;
          }
        }
      } else {
        const uint r = local_tid >> 2u;
        const uint c = (local_tid & 3u) * 8u;
        const uint4 xv = (r < n_rows)
            ? *reinterpret_cast<device const uint4*>(
                  x + ulong(tg_rx[r]) * K + step * 32u + c)
            : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
        const float4 s4 =
            float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
        float s = (s4.x + s4.y) + (s4.z + s4.w);
        s += simd_shuffle_xor(s, 1u);
        s += simd_shuffle_xor(s, 2u);
        if ((lane & 3u) == 0u) {
          my_xs[r] = s;
        }
      }

      if (col_valid) {
        if (is_shared) {
          q4_stage_q8_32_raw_half(
              sw_u4[step * 2u], sw_u4[step * 2u + 1u], my_sw + lane * 32u);
          my_sc[lane] = float(ss_row[step]);
          my_bi[lane] = float(sb_row[step]);
        } else {
          if constexpr (GateBits == 4) {
            const uint4 packed =
                *reinterpret_cast<device const uint4*>(rw_row + ulong(step) * 4ul);
            q4_stage_q4_32_raw_half(packed, my_sw + lane * 32u);
          } else {
            q4_stage_q5_32_raw_half(rw_row + ulong(step) * 5ul, my_sw + lane * 32u);
          }
          const half2 dm = rb_row[step >> 3u];
          const uchar2 sm = rs_row[step];
          my_sc[lane] = float(dm.x) * float(sm.x);
          my_bi[lane] = -(float(dm.y) * float(sm.y));
        }
      } else {
        threadgroup half4* dst4 =
            reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          dst4[j] = half4(0.0h);
        }
        my_sc[lane] = 0.0f;
        my_bi[lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      op.run(a0, b0, tmp);
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              my_sc[uint(idx[0])],
              my_xs[uint(idx[1])] * my_bi[uint(idx[0])]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // Reuse `stage_w` as FP32 partial table `[2 * KParts][TileRows * 32]`.
  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kTileElems = uint(TileRows) * 32u;
  threadgroup float* my_part = part_f32 + sg * kTileElems;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 32u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 5u;
    const uint c = idx & 31u;
    if (origin + c < I) {
      float gv = part_f32[0u * kTileElems + idx];
      float uv = part_f32[1u * kTileElems + idx];
      if constexpr (KParts == 2u) {
        gv += part_f32[2u * kTileElems + idx];
        uv += part_f32[3u * kTileElems + idx];
      }
      hidden[ulong(t.slot_base + r) * I + origin + c] = is_shared
          ? q4_shared_swiglu(gv, uv, sigmoid_table)
          : q4_routed_swiglu(gv, uv);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(NAME, BITS, TILE_ROWS, KPARTS, CUTOFF)  \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(         \
      device const bfloat* x [[buffer(0)]],                                     \
      device const uint* routes [[buffer(1)]],                                  \
      device const bfloat* sigmoid_table [[buffer(2)]],                         \
      device const Q4MoeTile* tiles [[buffer(3)]],                              \
      device const uint* tile_lists [[buffer(4)]],                              \
      device const uint* rg_w [[buffer(5)]],                                    \
      device const uchar* rg_s [[buffer(6)]],                                   \
      device const half* rg_b [[buffer(7)]],                                    \
      device const uint* ru_w [[buffer(8)]],                                    \
      device const uchar* ru_s [[buffer(9)]],                                   \
      device const half* ru_b [[buffer(10)]],                                   \
      device const Q4MoeTileCount* count [[buffer(11)]],                        \
      device bfloat* hidden [[buffer(12)]],                                     \
      constant Q4MoeParams& p [[buffer(13)]],                                   \
      device const uint* sg_w [[buffer(14)]],                                   \
      device const half* sg_s [[buffer(15)]],                                   \
      device const half* sg_b [[buffer(16)]],                                   \
      device const uint* su_w [[buffer(17)]],                                   \
      device const half* su_s [[buffer(18)]],                                   \
      device const half* su_b [[buffer(19)]],                                   \
      uint2 group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    alignas(16) threadgroup bfloat stage_x[KPARTS * TILE_ROWS * 32];            \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                    \
    threadgroup float stage_sc[2 * KPARTS * 32];                                \
    threadgroup float stage_bi[2 * KPARTS * 32];                                \
    threadgroup float stage_xs[KPARTS * TILE_ROWS];                             \
    threadgroup uint tg_rx[TILE_ROWS];                                          \
    qwen4_moe_nax_gu_unified_run<BITS, TILE_ROWS, KPARTS, CUTOFF>(              \
        x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,          \
        ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b, \
        stage_x, stage_w, stage_sc, stage_bi, stage_xs, tg_rx,                  \
        group, tid, lane, sg);                                                  \
  }

DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m8k1, 4, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m8k1, 5, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m8k2, 4, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m8k2, 5, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q4k_m16_unified, 4, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_GU_UNIFIED(qwen4_moe_nax_gu_q5k_m16_unified, 5, 16, 2, 3)

// ============================================================================
// Unified Direct-Gather NAX Down (`m8k1`, `m8k2`, `m16_unified`)
//   - Direct-gather from `hidden[t.slot_base + r]` (ZERO extra padding rows!)
//   - Handles BOTH routed (Affine Q5_1/Q8_0) AND shared (`expert == E`, Q8_0)
// ============================================================================

template <int DownBits, ushort TileRows, uint KParts, uint SimdCutoff>
inline void qwen4_moe_nax_dn_unified_run(
    device const bfloat* hidden,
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
    threadgroup bfloat* stage_x,
    threadgroup half* stage_w,
    threadgroup float* stage_sc,
    threadgroup float* stage_bi,
    threadgroup float* stage_xs,
    uint2 group,
    uint tid,
    uint lane,
    uint sg) {
  if (group.y >= count->total_tiles) return;
  const uint D = p.hidden;
  const uint K = p.intermediate;
  const uint origin_tg = group.x * 64u;
  if (origin_tg >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint n_rows = t.rows;
  const bool is_shared = (t.expert == p.experts);
  const uint part = (KParts == 2u) ? (sg >> 1u) : 0u;
  const uint sub_sg = sg & 1u;
  const uint origin = origin_tg + sub_sg * 32u;

  if (n_rows <= SimdCutoff) {
    const uint k_lane = lane & 3u;
    const uint r_id = lane >> 2u; // 0..7
    const uint n_groups = K >> 5u;
    const uint g_begin = (part * n_groups) / KParts;
    const uint g_end = ((part + 1u) * n_groups) / KParts;
    const device bfloat* x0_row = hidden + ulong(t.slot_base) * K;
    const device bfloat* x1_row = hidden + ulong(t.slot_base + min(1u, n_rows - 1u)) * K;
    const device bfloat* x2_row = hidden + ulong(t.slot_base + min(2u, n_rows - 1u)) * K;
    threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
    constexpr uint kRowBuf = 3u * 32u;

    for (uint cb = 0u; cb < 4u; ++cb) {
      const uint col_local = cb * 8u + r_id;
      const uint col = origin + col_local;
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
      if (col < D) {
        if (is_shared) {
          const device uint4* w_u4 = reinterpret_cast<device const uint4*>(
              sd_w + ulong(col) * ulong(K >> 2u));
          const device half* s_row = sd_s + ulong(col) * ulong(n_groups);
          const device half* b_row = sd_b + ulong(col) * ulong(n_groups);
          for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint4 p0 = w_u4[g * 2u];
            const uint4 p1 = w_u4[g * 2u + 1u];
            const uint k0 = g << 5u;
            float4 x0[4], x1[4];
            moe_load_bf16_32(x0_row + k0, x0, x1);
            a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            if (n_rows > 1u) {
              moe_load_bf16_32(x1_row + k0, x0, x1);
              a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
            if (n_rows > 2u) {
              moe_load_bf16_32(x2_row + k0, x0, x1);
              a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
            }
          }
        } else {
          const ulong row_idx = ulong(t.expert) * D + col;
          const device uint* w_row = rd_w + row_idx * (ulong(n_groups) * ulong(DownBits));
          const device half* s_row = rd_s + row_idx * ulong(n_groups);
          const device half* b_row = rd_b + row_idx * ulong(n_groups);
          for (uint g = g_begin + k_lane; g < g_end; g += 4u) {
            const float sc = float(s_row[g]);
            const float bi = float(b_row[g]);
            const uint k0 = g << 5u;
            if constexpr (DownBits == 5) {
              uchar4 cw[8];
              moe_decode_q5_32_regs(w_row + ulong(g) * 5ul, cw);
              float4 x0[4], x1[4];
              moe_load_bf16_32(x0_row + k0, x0, x1);
              a0 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(x1_row + k0, x0, x1);
                a1 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(x2_row + k0, x0, x1);
                a2 += fma(sc, q4_dot_u8_32_regs(cw, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            } else {
              const device uint4* w_u4 = reinterpret_cast<device const uint4*>(w_row);
              const uint4 p0 = w_u4[g * 2u];
              const uint4 p1 = w_u4[g * 2u + 1u];
              float4 x0[4], x1[4];
              moe_load_bf16_32(x0_row + k0, x0, x1);
              a0 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              if (n_rows > 1u) {
                moe_load_bf16_32(x1_row + k0, x0, x1);
                a1 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
              if (n_rows > 2u) {
                moe_load_bf16_32(x2_row + k0, x0, x1);
                a2 += fma(sc, q4_dot_q8_32_u4(p0, p1, x0, x1), bi * q4_sum_bf16_32(x0, x1));
              }
            }
          }
        }
      }
      a0 = moe_reduce_k_lanes<4>(a0);
      if (k_lane == 0u) {
        part_f32[sg * kRowBuf + col_local] = a0;
      }
      if (n_rows > 1u) {
        a1 = moe_reduce_k_lanes<4>(a1);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 32u + col_local] = a1;
        }
      }
      if (n_rows > 2u) {
        a2 = moe_reduce_k_lanes<4>(a2);
        if (k_lane == 0u) {
          part_f32[sg * kRowBuf + 64u + col_local] = a2;
        }
      }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0u && origin + lane < D) {
      for (uint r = 0u; r < n_rows; ++r) {
        float v = part_f32[sub_sg * kRowBuf + r * 32u + lane];
        if constexpr (KParts == 2u) {
          v += part_f32[(2u + sub_sg) * kRowBuf + r * 32u + lane];
        }
        projected[ulong(t.slot_base + r) * D + origin + lane] = bfloat(v);
      }
    }
    return;
  }

  // NAX direct-gather path (`n_rows > SimdCutoff`).
  threadgroup bfloat* my_sx = stage_x + part * uint(TileRows) * 32u;
  threadgroup half* my_sw = stage_w + sg * 1024u;
  threadgroup float* my_sc = stage_sc + sg * 32u;
  threadgroup float* my_bi = stage_bi + sg * 32u;
  threadgroup float* my_xs = stage_xs + part * uint(TileRows);

  constexpr auto desc = matmul2d_descriptor(
      TileRows, 32, 32, false, true, false,
      matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<1>> op;
  tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> at(
      my_sx, dextents<int, 2>{32, int(TileRows)}, array<int, 2>{1, 32});
  tensor<threadgroup half, dextents<int, 2>, tensor_inline> bt(
      my_sw, dextents<int, 2>{32, 32}, array<int, 2>{1, 32});
  auto a0 = at.template slice<32, TileRows>(0, 0);
  auto b0 = bt.template slice<32, 32>(0, 0);
  auto acc = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
  auto tmp = op.template get_destination_cooperative_tensor<
      decltype(a0), decltype(b0), float>();
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    acc[i] = 0.0f;
  }

  const uint n_steps = K >> 5u;
  const uint step_begin = (part * n_steps) / KParts;
  const uint step_end = ((part + 1u) * n_steps) / KParts;
  const uint max_iters = (n_steps + KParts - 1u) / KParts;
  const uint local_tid = sub_sg * 32u + lane;
  const uint col_lane = origin + lane;
  const bool col_valid = col_lane < D;

  const device uint4* sw_u4 = is_shared
      ? reinterpret_cast<device const uint4*>(
            sd_w + ulong(min(col_lane, D - 1u)) * ulong(K >> 2u))
      : nullptr;
  const device half* ss_row = is_shared
      ? sd_s + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;
  const device half* sb_row = is_shared
      ? sd_b + ulong(min(col_lane, D - 1u)) * ulong(n_steps)
      : nullptr;

  const ulong r_row_idx = ulong(t.expert) * D + min(col_lane, D - 1u);
  const device uint* rw_row = !is_shared
      ? rd_w + r_row_idx * (ulong(n_steps) * ulong(DownBits))
      : nullptr;
  const device half* rs_row = !is_shared
      ? rd_s + r_row_idx * ulong(n_steps)
      : nullptr;
  const device half* rb_row = !is_shared
      ? rd_b + r_row_idx * ulong(n_steps)
      : nullptr;

  for (uint it = 0u; it < max_iters; ++it) {
    const uint step = step_begin + it;
    const bool active = step < step_end;
    if (active) {
      if constexpr (TileRows == 8) {
        if (sub_sg == 0u) {
          const uint r = lane >> 2u;
          const uint c = (lane & 3u) * 8u;
          const uint4 xv = (r < n_rows)
              ? *reinterpret_cast<device const uint4*>(
                    hidden + ulong(t.slot_base + r) * K + step * 32u + c)
              : uint4(0u);
          *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
          const float4 s4 =
              float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
          float s = (s4.x + s4.y) + (s4.z + s4.w);
          s += simd_shuffle_xor(s, 1u);
          s += simd_shuffle_xor(s, 2u);
          if ((lane & 3u) == 0u) {
            my_xs[r] = s;
          }
        }
      } else {
        const uint r = local_tid >> 2u;
        const uint c = (local_tid & 3u) * 8u;
        const uint4 xv = (r < n_rows)
            ? *reinterpret_cast<device const uint4*>(
                  hidden + ulong(t.slot_base + r) * K + step * 32u + c)
            : uint4(0u);
        *reinterpret_cast<threadgroup uint4*>(my_sx + r * 32u + c) = xv;
        const float4 s4 =
            float4(as_type<bfloat4>(xv.xy)) + float4(as_type<bfloat4>(xv.zw));
        float s = (s4.x + s4.y) + (s4.z + s4.w);
        s += simd_shuffle_xor(s, 1u);
        s += simd_shuffle_xor(s, 2u);
        if ((lane & 3u) == 0u) {
          my_xs[r] = s;
        }
      }

      if (col_valid) {
        if (is_shared) {
          q4_stage_q8_32_raw_half(
              sw_u4[step * 2u], sw_u4[step * 2u + 1u], my_sw + lane * 32u);
          my_sc[lane] = float(ss_row[step]);
          my_bi[lane] = float(sb_row[step]);
        } else {
          if constexpr (DownBits == 5) {
            q4_stage_q5_32_raw_half(rw_row + ulong(step) * 5ul, my_sw + lane * 32u);
          } else {
            const device uint4* rw_u4 = reinterpret_cast<device const uint4*>(rw_row);
            q4_stage_q8_32_raw_half(
                rw_u4[step * 2u], rw_u4[step * 2u + 1u], my_sw + lane * 32u);
          }
          my_sc[lane] = float(rs_row[step]);
          my_bi[lane] = float(rb_row[step]);
        }
      } else {
        threadgroup half4* dst4 =
            reinterpret_cast<threadgroup half4*>(my_sw + lane * 32u);
#pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
          dst4[j] = half4(0.0h);
        }
        my_sc[lane] = 0.0f;
        my_bi[lane] = 0.0f;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
      op.run(a0, b0, tmp);
#pragma unroll
      for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (acc.is_valid_element(i)) {
          const auto idx = tmp.get_multidimensional_index(i);
          acc[i] += fma(
              tmp[i],
              my_sc[uint(idx[0])],
              my_xs[uint(idx[1])] * my_bi[uint(idx[0])]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup float* part_f32 = reinterpret_cast<threadgroup float*>(stage_w);
  constexpr uint kTileElems = uint(TileRows) * 32u;
  threadgroup float* my_part = part_f32 + sg * kTileElems;
#pragma unroll
  for (ushort i = 0; i < acc.get_capacity(); ++i) {
    if (acc.is_valid_element(i)) {
      const auto idx = acc.get_multidimensional_index(i);
      my_part[uint(idx[1]) * 32u + uint(idx[0])] = float(acc[i]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint total_out = n_rows * 64u;
  const uint n_threads = 64u * KParts;
  for (uint idx = tid; idx < total_out; idx += n_threads) {
    const uint r = idx >> 6u;
    const uint c = idx & 63u;
    if (origin_tg + c < D) {
      const uint sub = c >> 5u;
      const uint cc = c & 31u;
      float v = part_f32[sub * kTileElems + r * 32u + cc];
      if constexpr (KParts == 2u) {
        v += part_f32[(2u + sub) * kTileElems + r * 32u + cc];
      }
      projected[ulong(t.slot_base + r) * D + origin_tg + c] = bfloat(v);
    }
  }
}

#define DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(NAME, BITS, TILE_ROWS, KPARTS, CUTOFF)  \
  [[kernel, max_total_threads_per_threadgroup(64 * KPARTS)]] void NAME(         \
      device const bfloat* hidden [[buffer(0)]],                                \
      device const Q4MoeTile* tiles [[buffer(1)]],                              \
      device const uint* tile_lists [[buffer(2)]],                              \
      device const Q4MoeTileCount* count [[buffer(3)]],                         \
      device const uint* rd_w [[buffer(4)]],                                    \
      device const half* rd_s [[buffer(5)]],                                    \
      device const half* rd_b [[buffer(6)]],                                    \
      device bfloat* projected [[buffer(7)]],                                   \
      constant Q4MoeParams& p [[buffer(8)]],                                    \
      device const uint* sd_w [[buffer(9)]],                                    \
      device const half* sd_s [[buffer(10)]],                                   \
      device const half* sd_b [[buffer(11)]],                                   \
      uint2 group [[threadgroup_position_in_grid]],                             \
      uint tid [[thread_index_in_threadgroup]],                                 \
      uint lane [[thread_index_in_simdgroup]],                                  \
      uint sg [[simdgroup_index_in_threadgroup]]) {                             \
    alignas(16) threadgroup bfloat stage_x[KPARTS * TILE_ROWS * 32];            \
    alignas(16) threadgroup half stage_w[2 * KPARTS * 1024];                    \
    threadgroup float stage_sc[2 * KPARTS * 32];                                \
    threadgroup float stage_bi[2 * KPARTS * 32];                                \
    threadgroup float stage_xs[KPARTS * TILE_ROWS];                             \
    qwen4_moe_nax_dn_unified_run<BITS, TILE_ROWS, KPARTS, CUTOFF>(              \
        hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,       \
        sd_w, sd_s, sd_b, stage_x, stage_w, stage_sc, stage_bi, stage_xs,       \
        group, tid, lane, sg);                                                  \
  }

DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m8k1, 5, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m8k1, 8, 8, 1, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m8k2, 5, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m8k2, 8, 8, 2, 2)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a5_m16_unified, 5, 16, 2, 3)
DEFINE_QWEN4_MOE_NAX_DN_UNIFIED(qwen4_moe_nax_dn_a8_m16_unified, 8, 16, 2, 3)

// ============================================================================
// Bit-Exact AOT Direct-Gather COL Unified (M = 1..=4 on NAX, M = 1..=32 non-NAX)
//   - Zero MPP/NAX instructions, handles BOTH routed + shared (`expert == E`)
//   - Preserves exact `kquant.h` `load_vector` + `qdot` + 32-lane `simd_sum`
//     arithmetic and ascending K order of `quantized_expert_gate_up`,
//     `q4_shared_gu`, `affine_expert_down_combine`, and `q4_shared_down`,
//     giving 0-ULP bit-exact parity with host MoE and batch-invariance across M!
// ============================================================================

inline float q4_kquant_load_vec_bf16_q4(
    const device bfloat* x,
    thread float (&x_thread)[16]) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; i += 4) {
    bfloat s = x[i] + x[i + 1];
    s = s + x[i + 2];
    s = s + x[i + 3];
    sum += float(s);
    x_thread[i] = float(x[i]);
    x_thread[i + 1] = float(x[i + 1]) / 16.0f;
    x_thread[i + 2] = float(x[i + 2]) / 256.0f;
    x_thread[i + 3] = float(x[i + 3]) / 4096.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_bf16_q5(
    const device bfloat* x,
    thread float (&x_thread)[16]) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < 16; i += 8) {
    bfloat s = x[i] + x[i + 1];
    s = s + x[i + 2];
    s = s + x[i + 3];
    s = s + x[i + 4];
    s = s + x[i + 5];
    s = s + x[i + 6];
    s = s + x[i + 7];
    sum += float(s);
    x_thread[i] = float(x[i]);
    x_thread[i + 1] = float(x[i + 1]) / 32.0f;
    x_thread[i + 2] = float(x[i + 2]) / 4.0f;
    x_thread[i + 3] = float(x[i + 3]) / 128.0f;
    x_thread[i + 4] = float(x[i + 4]) / 16.0f;
    x_thread[i + 5] = float(x[i + 5]) / 2.0f;
    x_thread[i + 6] = float(x[i + 6]) / 64.0f;
    x_thread[i + 7] = float(x[i + 7]) / 8.0f;
  }
  return sum;
}

inline float q4_kquant_load_vec_f32_q5(
    const device bfloat* x,
    thread float (&x_thread)[8]) {
  const float x0 = float(x[0]);
  const float x1 = float(x[1]);
  const float x2 = float(x[2]);
  const float x3 = float(x[3]);
  const float x4 = float(x[4]);
  const float x5 = float(x[5]);
  const float x6 = float(x[6]);
  const float x7 = float(x[7]);
  const float sum = ((((((x0 + x1) + x2) + x3) + x4) + x5) + x6) + x7;
  x_thread[0] = x0;
  x_thread[1] = x1 / 32.0f;
  x_thread[2] = x2 / 4.0f;
  x_thread[3] = x3 / 128.0f;
  x_thread[4] = x4 / 16.0f;
  x_thread[5] = x5 / 2.0f;
  x_thread[6] = x6 / 64.0f;
  x_thread[7] = x7 / 8.0f;
  return sum;
}

template <int VP>
inline float q4_kquant_load_vec_q8(
    const device bfloat* x,
    thread float (&x_thread)[VP]) {
  float sum = 0.0f;
#pragma unroll
  for (int i = 0; i < VP; ++i) {
    const float v = float(x[i]);
    sum += v;
    x_thread[i] = v;
  }
  return sum;
}

inline float q4_kquant_qdot_q4(
    const device uint8_t* w,
    const thread float (&x_thread)[16],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  const device uint16_t* ws = reinterpret_cast<const device uint16_t*>(w);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    accum +=
        (x_thread[4 * i] * float(ws[i] & 0x000fu) +
         x_thread[4 * i + 1] * float(ws[i] & 0x00f0u) +
         x_thread[4 * i + 2] * float(ws[i] & 0x0f00u) +
         x_thread[4 * i + 3] * float(ws[i] & 0xf000u));
  }
  return scale * accum + sum * bias;
}

template <int VP>
inline float q4_kquant_qdot_q5(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
#pragma unroll
  for (int i = 0; i < (VP / 8); ++i) {
    const thread float* xt = x_thread + 8 * i;
    const device uint8_t* wb = w + 5 * i;
    accum += float(wb[0] & 0x1fu) * xt[0];
    accum += float(wb[0] & 0xe0u) * xt[1];
    accum += float(wb[1] & 0x03u) * (xt[1] * 256.0f);
    accum += float(wb[1] & 0x7cu) * xt[2];
    accum += float(wb[1] & 0x80u) * xt[3];
    accum += float(wb[2] & 0x0fu) * (xt[3] * 256.0f);
    accum += float(wb[2] & 0xf0u) * xt[4];
    accum += float(wb[3] & 0x01u) * (xt[4] * 256.0f);
    accum += float(wb[3] & 0x3eu) * xt[5];
    accum += float(wb[3] & 0xc0u) * xt[6];
    accum += float(wb[4] & 0x07u) * (xt[6] * 256.0f);
    accum += float(wb[4] & 0xf8u) * xt[7];
  }
  return scale * accum + sum * bias;
}

template <int VP>
inline float q4_kquant_qdot_q8(
    const device uint8_t* w,
    const thread float (&x_thread)[VP],
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
#pragma unroll
  for (int i = 0; i < VP; ++i) {
    accum += x_thread[i] * float(w[i]);
  }
  return scale * accum + sum * bias;
}

template <int GateBits>
inline void qwen4_moe_col_gu_unified_run(
    device const bfloat* x,
    device const uint* routes,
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
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->total_tiles) return;
  const uint I = p.intermediate;
  const uint first = group.x * 16u + sg * 4u;
  if (first >= I) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint K = p.hidden;
  const uint n_groups = K >> 5u;
  const uint n_super = K >> 8u;
  const bool is_shared = (t.expert == p.experts);

  if (is_shared) {
    const device uint8_t* gw_bytes = reinterpret_cast<const device uint8_t*>(sg_w);
    const device uint8_t* uw_bytes = reinterpret_cast<const device uint8_t*>(su_w);
    for (uint row_i = 0u; row_i < t.rows; ++row_i) {
      const device bfloat* xp = x + ulong(routes[t.slot_base + row_i]) * K;
      float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (uint base = 0u; base < K; base += 256u) {
        const uint col = base + lane * 8u;
        float values[8];
        const float sum = q4_kquant_load_vec_q8<8>(xp + col, values);
        const uint grp = col >> 5u;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
          const ulong wrow = ulong(first + r);
          const ulong side = wrow * ulong(n_groups) + ulong(grp);
          const ulong woff = wrow * ulong(K) + ulong(col);
          g_acc[r] += q4_kquant_qdot_q8<8>(
              gw_bytes + woff, values, float(sg_s[side]), float(sg_b[side]), sum);
          u_acc[r] += q4_kquant_qdot_q8<8>(
              uw_bytes + woff, values, float(su_s[side]), float(su_b[side]), sum);
        }
      }
      device bfloat* dst = hidden + ulong(t.slot_base + row_i) * I + first;
#pragma unroll
      for (uint r = 0u; r < 4u; ++r) {
        const float gv = simd_sum(g_acc[r]);
        const float uv = simd_sum(u_acc[r]);
        if (lane == 0u) {
          dst[r] = q4_shared_swiglu(gv, uv, sigmoid_table);
        }
      }
    }
    return;
  }

  // Routed Q4_K / Q5_K: VP = 16, BLOCK = 512 (exact match to `quantized_expert_gate_up`).
  constexpr ulong kBP = (GateBits == 4) ? 4ul : 5ul;
  const ulong row_bytes = ulong(K) * kBP / 8ul;
  const ulong base_wrow = ulong(t.expert) * ulong(I) + ulong(first);
  const device uint8_t* gw_base =
      reinterpret_cast<const device uint8_t*>(rg_w) + base_wrow * row_bytes;
  const device uint8_t* uw_base =
      reinterpret_cast<const device uint8_t*>(ru_w) + base_wrow * row_bytes;
  const device uchar2* gs_base =
      reinterpret_cast<const device uchar2*>(rg_s) + base_wrow * ulong(n_groups);
  const device uchar2* us_base =
      reinterpret_cast<const device uchar2*>(ru_s) + base_wrow * ulong(n_groups);
  const device half2* gb_base =
      reinterpret_cast<const device half2*>(rg_b) + base_wrow * ulong(n_super);
  const device half2* ub_base =
      reinterpret_cast<const device half2*>(ru_b) + base_wrow * ulong(n_super);

  for (uint row_i = 0u; row_i < t.rows; ++row_i) {
    const device bfloat* xp = x + ulong(routes[t.slot_base + row_i]) * K;
    float g_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float u_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint base = 0u; base < K; base += 512u) {
      const uint col = base + lane * 16u;
      if (col < K) {
        float values[16];
        float sum;
        if constexpr (GateBits == 4) {
          sum = q4_kquant_load_vec_bf16_q4(xp + col, values);
        } else {
          sum = q4_kquant_load_vec_bf16_q5(xp + col, values);
        }
        const uint grp = col >> 5u;
        const uint sb = grp >> 3u;
        const ulong col_bytes = ulong(col) * kBP / 8ul;
#pragma unroll
        for (uint r = 0u; r < 4u; ++r) {
          const half2 gdm = gb_base[ulong(r) * ulong(n_super) + ulong(sb)];
          const uchar2 gsm = gs_base[ulong(r) * ulong(n_groups) + ulong(grp)];
          const float gscale = float(gdm.x) * float(gsm.x);
          const float gbias = -(float(gdm.y) * float(gsm.y));

          const half2 udm = ub_base[ulong(r) * ulong(n_super) + ulong(sb)];
          const uchar2 usm = us_base[ulong(r) * ulong(n_groups) + ulong(grp)];
          const float uscale = float(udm.x) * float(usm.x);
          const float ubias = -(float(udm.y) * float(usm.y));

          const device uint8_t* gw_ptr = gw_base + ulong(r) * row_bytes + col_bytes;
          const device uint8_t* uw_ptr = uw_base + ulong(r) * row_bytes + col_bytes;
          if constexpr (GateBits == 4) {
            g_acc[r] += q4_kquant_qdot_q4(gw_ptr, values, gscale, gbias, sum);
            u_acc[r] += q4_kquant_qdot_q4(uw_ptr, values, uscale, ubias, sum);
          } else {
            g_acc[r] += q4_kquant_qdot_q5<16>(gw_ptr, values, gscale, gbias, sum);
            u_acc[r] += q4_kquant_qdot_q5<16>(uw_ptr, values, uscale, ubias, sum);
          }
        }
      }
    }
    device bfloat* dst = hidden + ulong(t.slot_base + row_i) * I + first;
#pragma unroll
    for (uint r = 0u; r < 4u; ++r) {
      const float gv = simd_sum(g_acc[r]);
      const float uv = simd_sum(u_acc[r]);
      if (lane == 0u) {
        dst[r] = q4_routed_swiglu(gv, uv);
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_gu_q4k_unified(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4MoeTile* tiles [[buffer(3)]],
    device const uint* tile_lists [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const half* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const half* ru_b [[buffer(10)]],
    device const Q4MoeTileCount* count [[buffer(11)]],
    device bfloat* hidden [[buffer(12)]],
    constant Q4MoeParams& p [[buffer(13)]],
    device const uint* sg_w [[buffer(14)]],
    device const half* sg_s [[buffer(15)]],
    device const half* sg_b [[buffer(16)]],
    device const uint* su_w [[buffer(17)]],
    device const half* su_s [[buffer(18)]],
    device const half* su_b [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_unified_run<4>(
      x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,
      ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_gu_q5k_unified(
    device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]],
    device const bfloat* sigmoid_table [[buffer(2)]],
    device const Q4MoeTile* tiles [[buffer(3)]],
    device const uint* tile_lists [[buffer(4)]],
    device const uint* rg_w [[buffer(5)]],
    device const uchar* rg_s [[buffer(6)]],
    device const half* rg_b [[buffer(7)]],
    device const uint* ru_w [[buffer(8)]],
    device const uchar* ru_s [[buffer(9)]],
    device const half* ru_b [[buffer(10)]],
    device const Q4MoeTileCount* count [[buffer(11)]],
    device bfloat* hidden [[buffer(12)]],
    constant Q4MoeParams& p [[buffer(13)]],
    device const uint* sg_w [[buffer(14)]],
    device const half* sg_s [[buffer(15)]],
    device const half* sg_b [[buffer(16)]],
    device const uint* su_w [[buffer(17)]],
    device const half* su_s [[buffer(18)]],
    device const half* su_b [[buffer(19)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
  qwen4_moe_col_gu_unified_run<5>(
      x, routes, sigmoid_table, tiles, tile_lists, rg_w, rg_s, rg_b,
      ru_w, ru_s, ru_b, count, hidden, p, sg_w, sg_s, sg_b, su_w, su_s, su_b,
      group, lane, sg);
}

template <int DownBits>
inline void qwen4_moe_col_dn_unified_run(
    device const bfloat* hidden,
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
    uint2 group,
    uint lane,
    uint sg) {
  if (group.y >= count->total_tiles) return;
  const uint D = p.hidden;
  const uint first8 = group.x * 32u + sg * 8u;
  if (first8 >= D) return;

  const uint tile_idx = tile_lists[group.y];
  const Q4MoeTile t = tiles[tile_idx];
  const uint K = p.intermediate;
  const uint n_groups = K >> 5u;
  const bool is_shared = (t.expert == p.experts);

  if (is_shared) {
    const device uint8_t* w_bytes = reinterpret_cast<const device uint8_t*>(sd_w);
    for (uint row_i = 0u; row_i < t.rows; ++row_i) {
      const device bfloat* xp = hidden + ulong(t.slot_base + row_i) * K;
      float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      for (uint base = 0u; base < K; base += 128u) {
        const uint col = base + lane * 4u;
        if (col < K) {
          float values[4];
          const float sum = q4_kquant_load_vec_q8<4>(xp + col, values);
          const uint grp = col >> 5u;
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong wrow = ulong(first8 + r);
            const ulong side = wrow * ulong(n_groups) + ulong(grp);
            const ulong woff = wrow * ulong(K) + ulong(col);
            acc[r] += q4_kquant_qdot_q8<4>(
                w_bytes + woff, values, float(sd_s[side]), float(sd_b[side]), sum);
          }
        }
      }
      device bfloat* dst = projected + ulong(t.slot_base + row_i) * D + first8;
#pragma unroll
      for (uint r = 0u; r < 8u; ++r) {
        const bfloat v = bfloat(simd_sum(acc[r]));
        if (lane == 0u) {
          dst[r] = v;
        }
      }
    }
    return;
  }

  // Routed Affine Q5_1 (VP=8, BLOCK=256) or Q8_0 (VP=4, BLOCK=128).
  constexpr uint kVP = (DownBits == 5) ? 8u : 4u;
  constexpr ulong kBP = (DownBits == 5) ? 5ul : 4ul;
  constexpr uint kBlock = kVP * 32u;
  const ulong row_bytes = ulong(K) * kBP / ulong(kVP);
  const ulong base_wrow = ulong(t.expert) * ulong(D) + ulong(first8);
  const device uint8_t* w_base =
      reinterpret_cast<const device uint8_t*>(rd_w) + base_wrow * row_bytes;
  const device half* s_base = rd_s + base_wrow * ulong(n_groups);
  const device half* b_base = rd_b + base_wrow * ulong(n_groups);

  for (uint row_i = 0u; row_i < t.rows; ++row_i) {
    const device bfloat* xp = hidden + ulong(t.slot_base + row_i) * K;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint base = 0u; base < K; base += kBlock) {
      const uint col = base + lane * kVP;
      if (col < K) {
        const uint grp = col >> 5u;
        const ulong col_bytes = ulong(col) * kBP / ulong(kVP);
        if constexpr (DownBits == 5) {
          float values[8];
          const float sum = q4_kquant_load_vec_f32_q5(xp + col, values);
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong side = ulong(r) * ulong(n_groups) + ulong(grp);
            acc[r] += q4_kquant_qdot_q5<8>(
                w_base + ulong(r) * row_bytes + col_bytes,
                values,
                float(s_base[side]),
                float(b_base[side]),
                sum);
          }
        } else {
          float values[4];
          const float sum = q4_kquant_load_vec_q8<4>(xp + col, values);
#pragma unroll
          for (uint r = 0u; r < 8u; ++r) {
            const ulong side = ulong(r) * ulong(n_groups) + ulong(grp);
            acc[r] += q4_kquant_qdot_q8<4>(
                w_base + ulong(r) * row_bytes + col_bytes,
                values,
                float(s_base[side]),
                float(b_base[side]),
                sum);
          }
        }
      }
    }
    device bfloat* dst = projected + ulong(t.slot_base + row_i) * D + first8;
#pragma unroll
    for (uint r = 0u; r < 8u; ++r) {
      const bfloat v = bfloat(simd_sum(acc[r]));
      if (lane == 0u) {
        dst[r] = v;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_a5_unified(
    device const bfloat* hidden [[buffer(0)]],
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
  qwen4_moe_col_dn_unified_run<5>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, group, lane, sg);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void qwen4_moe_col_dn_a8_unified(
    device const bfloat* hidden [[buffer(0)]],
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
  qwen4_moe_col_dn_unified_run<8>(
      hidden, tiles, tile_lists, count, rd_w, rd_s, rd_b, projected, p,
      sd_w, sd_s, sd_b, group, lane, sg);
}
