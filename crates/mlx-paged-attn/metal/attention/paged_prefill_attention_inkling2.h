// Inkling-2-Mini in-place MPP paged prefill / verify kernels (G=3, D=128):
// - INT8 32-token keys-token-major (`q8` BF16 queries + `q8q` INT8 queries on M5+)
// - BF16 vLLM pool (`block_size = 16` or `32`)
// - Sliding-window page range skip (splits only active pages `[first_page, last_page)`)
// - Relative bias (`R @ W_rel`) for tiles overlapping `[q_pos - rel_extent + 1, q_pos]`,
//   and zero-bias fast path for all distant tiles (`token_start + 32 <= q_tile_min + 1 - rel_extent`)
// - Emits both BF16 `output [rows, num_q_heads, 128]` and natural-log F32 `lse [rows, num_q_heads]`
//
// Kernel prefix is `inkling2_paged_prefill_` (separate from `paged_prefill_attention_`).

struct Inkling2PagedPrefillParams {
  uint committed_tokens;
  uint rows;
  uint chunk_stride;
  uint table_entries;
  uint split_count;
  uint max_splits;
  uint block_size;
  uint kv_heads;
  uint sliding_window;
  uint rel_extent;
  uint rel_bias_is_f32;
  uint rel_mode; // 0 = none, 1 = precomputed [rows,H,rel_extent], 2 = on-the-fly r [rows,H,16] x w [rel_extent,16]
  uint has_gate_sink;
  uint gate_row_stride;
  uint gate_is_f32;
  uint sink_row_stride;
  uint sink_is_f32;
  uint write_lse;
  uint has_tree; // 0 = linear causal chain, 1 = verify tree (tree_rows [rows, 2] u32: x=ancestors, y=parent|(depth<<16))
  uint _pad_tree;
};

inline bool inkling2_prefill_tree_visible(uint k_pos, uint anchor, bool in_tree,
                                          uint ancestors) {
  if (!in_tree || k_pos < anchor) {
    return true;
  }
  const uint rel = k_pos - anchor;
  return rel < 32u && (((ancestors >> rel) & 1u) != 0u);
}

inline uint inkling2_prefill_tree_dist(uint k_pos, uint anchor, uint q_pos,
                                       bool in_tree, uint ancestors,
                                       uint depth) {
  if (in_tree && k_pos >= anchor) {
    const uint rel = min(k_pos - anchor, 31u);
    return depth - popcount(ancestors & ((1u << rel) - 1u));
  }
  return q_pos - k_pos;
}

inline bool inkling2_prefill_contract_valid(
    constant Inkling2PagedPrefillParams &params) {
  return params.rows > 0 && params.rows <= PAGED_PREFILL_MAX_ROWS &&
         params.chunk_stride >= params.rows &&
         params.chunk_stride <= PAGED_PREFILL_MAX_ROWS &&
         params.chunk_stride % PAGED_PREFILL_PAGE_TOKENS == 0 &&
         (params.block_size == 16 || params.block_size == 32) &&
         ulong(params.table_entries) * params.block_size >=
             ulong(params.committed_tokens) + params.rows &&
         params.split_count > 0 && params.split_count <= params.max_splits &&
         params.max_splits <= PAGED_PREFILL_MAX_SPLITS;
}

template <uint Group, uint Rows, uint HeadDim>
inline PagedPrefillTile inkling2_prefill_tile(
    constant Inkling2PagedPrefillParams &params, uint kv_head, uint tile) {
  const uint start = tile * Rows;
  if (!inkling2_prefill_contract_valid(params) || kv_head >= params.kv_heads ||
      start >= params.rows)
    return {};
  return {(ulong(kv_head) * params.chunk_stride + start) * Group * HeadDim,
          (ulong(tile) * params.kv_heads + kv_head) * params.split_count,
          params.committed_tokens + start,
          min(Rows, params.rows - start),
          start,
          params.split_count,
          true};
}

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline float inkling2_prefill_rel_dot16(
    float4 r0, float4 r1, float4 r2, float4 r3, const device float4 *w4) {
  const float d0 = r0.x * w4[0].x + r0.y * w4[0].y + r0.z * w4[0].z + r0.w * w4[0].w;
  const float d1 = r1.x * w4[1].x + r1.y * w4[1].y + r1.z * w4[1].z + r1.w * w4[1].w;
  const float d2 = r2.x * w4[2].x + r2.y * w4[2].y + r2.z * w4[2].z + r2.w * w4[2].w;
  const float d3 = r3.x * w4[3].x + r3.y * w4[3].y + r3.z * w4[3].z + r3.w * w4[3].w;
  return (d0 + d1) + (d2 + d3);
}
#pragma clang fp reassociate(on)
#pragma clang fp contract(fast)

inline float inkling2_prefill_read_bias(device const uchar *rel_bias_raw,
                                        ulong idx, uint is_f32) {
  if (is_f32 != 0u)
    return reinterpret_cast<device const float *>(rel_bias_raw)[idx];
  return float(reinterpret_cast<device const bfloat *>(rel_bias_raw)[idx]);
}

// Compute active 32-token page range `[first_page, last_page_excl)` for a tile.
// For SWA (`sliding_window > 0`), skips all evicted pages before `window_pos + 1 - sliding_window`.
// In verify-tree mode (`has_tree != 0`), `window_pos` MUST be the sequence anchor (`committed_tokens`),
// not `tile.first_position`, because a shallow node in a later tile can have logical position `anchor + 1`.
inline void inkling2_active_page_range(uint window_pos, uint visible_tokens,
                                       uint sliding_window,
                                       thread uint &first_page,
                                       thread uint &last_page_excl) {
  const uint tile_min_k =
      (sliding_window > 0u && window_pos + 1u > sliding_window)
          ? (window_pos + 1u - sliding_window)
          : 0u;
  first_page = tile_min_k / PAGED_PREFILL_PAGE_TOKENS;
  last_page_excl = paged_prefill_pages(visible_tokens);
}

constexpr uint inkling2_prefill_matmul_rows(uint fused) {
  return (fused + 7u) / 8u * 8u;
}

// Per-lane hoisted state for SWA (`HasWindow == true`) kernels: loads `r0..r3`
// (16 floats), tree metadata, and row bounds ONCE before the 33-page SWA loop.
// Never instantiated on Global (`HasWindow == false`) kernels so Global's hot
// loop pays zero extra register pressure.
struct Inkling2PrefillHoistedLane {
  float4 r0;
  float4 r1;
  float4 r2;
  float4 r3;
  ulong bias_row_base;
  uint q_pos;
  uint limit;
  uint row_lower;
  uint tree_ancestors;
  uint tree_depth;
  bool in_tree;
};

// Unified page softmax for Inkling2 KTM INT8 and BF16 vLLM pages.
// - `HasBias == false`: zero-bias fast path (distant tiles on global layers).
// - `Masked == false`: whole-page unmasked fast path (interior pages where all
//   32 tokens are unconditionally visible to every active query row in the tile).
// - `Hoisted == true`: reads per-lane `r0..r3` / bounds from `hoisted` (SWA).
// - `NoWindow == true`: compile-time `sliding_window == 0` (KTM Global).
template <uint Group, uint Rows, uint HeadDim, typename Score, bool HasBias,
          bool IsInt8Ktm, bool Masked, bool Hoisted, bool NoWindow>
inline void inkling2_prefill_page_softmax(
    threadgroup const Score *scores, float score_scale,
    threadgroup bfloat *probabilities, threadgroup float *row_max,
    threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, device const float4 *key_scales4,
    device const float4 *value_scales4, device const uchar *rel_bias_raw,
    device const float *rel_bias_w, device const uint2 *tree_rows,
    uint rel_extent, uint rel_bias_is_f32, uint rel_mode, uint sliding_window,
    uint kv_head, uint num_q_heads, uint tile_first_row, uint token_start,
    uint visible_tokens, uint anchor, uint tile_first_pos, uint active_rows,
    uint has_tree, thread const Inkling2PrefillHoistedLane &hoisted,
    uint thread_index) {
  constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr uint FusedRows = Rows * Group;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  if (thread_index >= LanesPerRow * FusedRows)
    return;
  const uint fused_row = thread_index / LanesPerRow;
  const uint column = thread_index % LanesPerRow * TokensPerLane;
  const uint token = token_start + column;
  const uint vector = column / 4u;

  uint global_q_row = 0u;
  bool in_tree = false;
  uint tree_ancestors = 0u;
  uint tree_depth = 0u;
  uint q_pos = 0u;
  bool seen[TokensPerLane];
  if constexpr (Masked || HasBias) {
    uint limit = 0u;
    uint row_lower = 0u;
    if constexpr (Hoisted) {
      in_tree = hoisted.in_tree;
      tree_ancestors = hoisted.tree_ancestors;
      tree_depth = hoisted.tree_depth;
      q_pos = hoisted.q_pos;
      limit = hoisted.limit;
      row_lower = hoisted.row_lower;
      (void)tree_rows;
      (void)sliding_window;
      (void)tile_first_row;
      (void)visible_tokens;
      (void)tile_first_pos;
      (void)active_rows;
      (void)has_tree;
    } else {
      const uint query_row = min(fused_row / Group, active_rows - 1u);
      global_q_row = tile_first_row + query_row;
      in_tree = (has_tree != 0u);
      if (in_tree) {
        const uint2 trow = tree_rows[global_q_row];
        tree_ancestors = trow.x;
        tree_depth = trow.y >> 16u;
      }
      const uint slot_pos = tile_first_pos + query_row;
      q_pos = in_tree ? (anchor + tree_depth) : slot_pos;
      if constexpr (Masked) {
        limit = min(visible_tokens, slot_pos + 1u);
        if constexpr (!NoWindow) {
          row_lower =
              (sliding_window > 0u && q_pos + 1u > sliding_window)
                  ? (q_pos + 1u - sliding_window)
                  : 0u;
        }
      }
      (void)hoisted;
    }
    if constexpr (Masked) {
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j) {
        const uint k_pos = token + j;
        if constexpr (NoWindow) {
          seen[j] =
              k_pos < limit &&
              inkling2_prefill_tree_visible(k_pos, anchor, in_tree, tree_ancestors);
        } else {
          seen[j] =
              k_pos >= row_lower && k_pos < limit &&
              inkling2_prefill_tree_visible(k_pos, anchor, in_tree, tree_ancestors);
        }
      }
    }
  } else {
    (void)hoisted;
    (void)tree_rows;
    (void)sliding_window;
    (void)tile_first_row;
    (void)visible_tokens;
    (void)anchor;
    (void)tile_first_pos;
    (void)active_rows;
    (void)has_tree;
  }

  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(
          scores + fused_row * N + column);
  float score[TokensPerLane];
  {
    float4 low = float4(scores4[0]), high = float4(scores4[1]);
    if constexpr (IsInt8Ktm) {
      low *= key_scales4[vector];
      high *= key_scales4[vector + 1u];
    }
    low *= score_scale;
    high *= score_scale;
    score[0] = low.x, score[1] = low.y, score[2] = low.z, score[3] = low.w;
    score[4] = high.x, score[5] = high.y, score[6] = high.z, score[7] = high.w;
  }

  ulong bias_row_base = 0;
  float4 r0(0.0f), r1(0.0f), r2(0.0f), r3(0.0f);
  if constexpr (HasBias) {
    if constexpr (Hoisted) {
      if (rel_mode == 2u) {
        r0 = hoisted.r0;
        r1 = hoisted.r1;
        r2 = hoisted.r2;
        r3 = hoisted.r3;
      } else {
        bias_row_base = hoisted.bias_row_base;
      }
      (void)kv_head;
      (void)num_q_heads;
    } else {
      const uint global_q_head = kv_head * Group + (fused_row % Group);
      if (rel_mode == 2u) {
        const device float4 *r4 =
            reinterpret_cast<const device float4 *>(rel_bias_raw) +
            (ulong(global_q_row) * num_q_heads + global_q_head) * 4ul;
        r0 = r4[0];
        r1 = r4[1];
        r2 = r4[2];
        r3 = r4[3];
      } else {
        bias_row_base =
            (ulong(global_q_row) * num_q_heads + global_q_head) * rel_extent;
      }
    }
  } else {
    (void)rel_bias_raw;
    (void)rel_bias_w;
    (void)rel_extent;
    (void)rel_bias_is_f32;
    (void)rel_mode;
    (void)kv_head;
    (void)num_q_heads;
  }

  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    if constexpr (Masked) {
      if (seen[j]) {
        if constexpr (HasBias) {
          const uint k_pos = token + j;
          const uint dist = inkling2_prefill_tree_dist(
              k_pos, anchor, q_pos, in_tree, tree_ancestors, tree_depth);
          if (dist < rel_extent) {
            if (rel_mode == 2u) {
              const device float4 *w4 =
                  reinterpret_cast<const device float4 *>(rel_bias_w) +
                  ulong(dist) * 4ul;
              score[j] += inkling2_prefill_rel_dot16(r0, r1, r2, r3, w4);
            } else {
              score[j] += inkling2_prefill_read_bias(
                  rel_bias_raw, bias_row_base + dist, rel_bias_is_f32);
            }
          }
        }
        local_max = max(local_max, score[j]);
      } else {
        score[j] = -INFINITY;
      }
    } else {
      if constexpr (HasBias) {
        // Whole-page unmasked guarantees `k_pos < anchor` whenever `in_tree`,
        // so `dist == q_pos - k_pos` unconditionally.
        const uint dist = q_pos - (token + j);
        if (dist < rel_extent) {
          if (rel_mode == 2u) {
            const device float4 *w4 =
                reinterpret_cast<const device float4 *>(rel_bias_w) +
                ulong(dist) * 4ul;
            score[j] += inkling2_prefill_rel_dot16(r0, r1, r2, r3, w4);
          } else {
            score[j] += inkling2_prefill_read_bias(
                rel_bias_raw, bias_row_base + dist, rel_bias_is_f32);
          }
        }
      }
      local_max = max(local_max, score[j]);
    }
  }
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  const bool finite_max = next_max > -INFINITY;
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    if constexpr (Masked) {
      probability[j] =
          (seen[j] && finite_max) ? fast::exp(score[j] - next_max) : 0.0f;
    } else {
      probability[j] = finite_max ? fast::exp(score[j] - next_max) : 0.0f;
    }
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0u) {
    const float scale = (!finite_max || previous_max == -INFINITY ||
                         next_max == previous_max)
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = row_sum[fused_row] * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  float4 low, high;
  if constexpr (IsInt8Ktm) {
    const float4 low_scales = value_scales4[vector];
    const float4 high_scales = value_scales4[vector + 1u];
    if constexpr (Masked) {
      low = float4(seen[0] ? probability[0] * low_scales.x : 0.0f,
                   seen[1] ? probability[1] * low_scales.y : 0.0f,
                   seen[2] ? probability[2] * low_scales.z : 0.0f,
                   seen[3] ? probability[3] * low_scales.w : 0.0f);
      high = float4(seen[4] ? probability[4] * high_scales.x : 0.0f,
                    seen[5] ? probability[5] * high_scales.y : 0.0f,
                    seen[6] ? probability[6] * high_scales.z : 0.0f,
                    seen[7] ? probability[7] * high_scales.w : 0.0f);
    } else {
      low = float4(probability[0], probability[1], probability[2], probability[3]) *
            low_scales;
      high = float4(probability[4], probability[5], probability[6], probability[7]) *
             high_scales;
    }
  } else {
    low = float4(probability[0], probability[1], probability[2], probability[3]);
    high = float4(probability[4], probability[5], probability[6], probability[7]);
  }
  threadgroup bfloat4 *probabilities4 =
      reinterpret_cast<threadgroup bfloat4 *>(probabilities + fused_row * N + column);
  probabilities4[0] = bfloat4(low);
  probabilities4[1] = bfloat4(high);
}

// Quantize the tile's active fused query rows directly from `raw_queries`
// (`[params.rows, num_q_heads, HeadDim]` BF16) in registers into device
// `q_codes_dev [MM, HeadDim]` (`int8_t`), zero-padding inactive and trailing
// pad rows up to `MM`. Returns each softmax lane's row scale with 0-ULP parity
// to `paged_prefill_query_codes`, eliminating `threadgroup bfloat q_tile` on
// `q8q` kernels (`11,056 B -> 4,912 B` for r8, `22,096 B -> 9,808 B` for r16).
template <uint Group, uint Rows, uint MM, uint HeadDim>
inline float inkling2_prefill_query_codes_dev(
    device const bfloat *raw_queries,
    device int8_t *q_codes_dev,
    uint kv_head,
    uint num_q_heads,
    uint tile_first_row,
    uint active_rows,
    uint thread_index) {
  constexpr uint M = Rows * Group;
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  static_assert(LanesPerRow == 4u, "two xor shuffles reduce a row's four lanes");
  static_assert(LanesPerRow * MM <= PAGED_PREFILL_THREADS,
                "one quantizer lane per thread of the 256-thread tile");
  constexpr uint Quarter = HeadDim / LanesPerRow;
  constexpr uint Vecs = Quarter / 4u;
  using Codes = PagedInt8Codes<int8_t>;
  if (thread_index >= LanesPerRow * MM)
    return 0.0f;
  const uint fused_r = thread_index / LanesPerRow;
  const uint lane_in_row = thread_index % LanesPerRow;
  const uint quarter_off = lane_in_row * Quarter;
  device typename Codes::Vec *target =
      reinterpret_cast<device typename Codes::Vec *>(
          q_codes_dev + ulong(fused_r) * HeadDim + quarter_off);
  const uint r = fused_r / Group;
  const uint g = fused_r % Group;
  if (fused_r < M && r < active_rows) {
    const ulong src_row = ulong(tile_first_row + r) * ulong(num_q_heads) +
                          ulong(kv_head * Group + g);
    device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(
        raw_queries + src_row * HeadDim + quarter_off);
    bfloat4 cached[Vecs];
    float maximum = 0.0f;
    uint finite = 1u;
#pragma unroll
    for (uint i = 0; i < Vecs; ++i) {
      const bfloat4 query = source[i];
      cached[i] = query;
      finite &= !paged_int8_activation_not_finite(query);
      const float4 value = abs(float4(query));
      maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
    }
    maximum = max(maximum, simd_shuffle_xor(maximum, 1));
    maximum = max(maximum, simd_shuffle_xor(maximum, 2));
    finite &= simd_shuffle_xor(finite, 1);
    finite &= simd_shuffle_xor(finite, 2);
    const PagedInt8Block block = paged_int8_activation_block(maximum);
#pragma unroll
    for (uint i = 0; i < Vecs; ++i) {
      target[i] = Codes::of(
          paged_int8_activation_code(float4(cached[i]), block.inverse));
    }
    return as_type<float>(paged_int8_activation_bits(block.scale, finite != 0u));
  }
#pragma unroll
  for (uint i = 0; i < Vecs; ++i) {
    target[i] = typename Codes::Vec(0);
  }
  return 0.0f;
}

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
inline float inkling2_prefill_precise_sigmoid(float x) {
  return precise::divide(1.0f, 1.0f + precise::exp(-x));
}

inline float inkling2_prefill_apply_gate_sink_prescaled(
    float o_f, float g_val, float sink_scale) {
  const float o_bf16 = float(bfloat(o_f));
  const float g_sig = inkling2_prefill_precise_sigmoid(g_val);
  return (o_bf16 * g_sig) * sink_scale;
}

inline float inkling2_prefill_apply_gate_sink(
    float o_f, float g_val, float lse_val, float sink_val) {
  const float sink_scale = inkling2_prefill_precise_sigmoid(lse_val - sink_val);
  return inkling2_prefill_apply_gate_sink_prescaled(o_f, g_val, sink_scale);
}
#pragma clang fp reassociate(on)
#pragma clang fp contract(fast)

// Single-page QK -> softmax -> Splash BoundedRescale -> PV step with compile-time
// `HasBias` and `Masked` (used for the branch-free Global hot loop).
template <uint Group, uint Rows, uint MM, uint HeadDim, bool IsInt8Ktm,
          typename Score, bool BoundedRescale, bool HasBias, bool Masked,
          bool Hoisted, bool NoWindow, typename Q0Tensor, typename StTensor,
          typename PtTensor, typename P0Tensor, typename QkOp, typename PvOp,
          typename RunningTensor>
__attribute__((always_inline)) inline void inkling2_prefill_page_step(
    uint page, thread Q0Tensor &q0, thread StTensor &st, thread PtTensor &pt,
    thread P0Tensor &p0, thread QkOp &qk, thread PvOp &pv,
    thread RunningTensor &running, bool running_full, device const int *table,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *key_pool,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *value_pool,
    device const float *key_scales, device const float *value_scales,
    device const uchar *rel_bias_raw, device const float *rel_bias_w,
    device const uint2 *tree_rows,
    constant Inkling2PagedPrefillParams &params, uint kv_head,
    uint num_q_heads, uint tile_first_row, uint visible_tokens,
    uint visible_blocks, uint anchor, uint tile_first_pos, uint active_rows,
    threadgroup Score *page_score_tile, float score_scale,
    threadgroup bfloat *probabilities,
    threadgroup conditional_t<IsInt8Ktm, int8_t, bfloat> *keys,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    thread const Inkling2PrefillHoistedLane &hoisted, uint thread_index) {
  using CacheElement = conditional_t<IsInt8Ktm, int8_t, bfloat>;
  constexpr ushort M = Rows * Group;
  constexpr ushort N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr ushort Half = PAGED_PREFILL_HALF_TOKENS;
  constexpr ushort D = HeadDim;
  constexpr uint X = 16u / sizeof(CacheElement);
  constexpr uint Chunks = D / X;
  const uint block_size = params.block_size;
  const uint kv_heads = params.kv_heads;
  const uint token_start = page * N;
  ulong ktm_first = 0;
  if constexpr (IsInt8Ktm) {
    ktm_first = (ulong(uint(table[page])) * kv_heads + kv_head) * N;
    auto kt = tensor(key_pool + ktm_first * D, dextents<int, 2>{D, N},
                     array<int, 2>{1, D});
    auto ks = kt.template slice<D, N>(0, 0);
    auto page_scores = qk.template get_destination_cooperative_tensor<
        Q0Tensor, decltype(ks), Score>();
    qk.run(q0, ks, page_scores);
    page_scores.store(st.template slice<N, MM>(0, 0));
  } else {
    const uint blocks_per_page = N / block_size;
    const uint vectors = Chunks * block_size;
    threadgroup uint4 *staged = reinterpret_cast<threadgroup uint4 *>(keys);
    for (uint j = 0; j < blocks_per_page; ++j) {
      const uint logical = page * blocks_per_page + j;
      if (logical < visible_blocks) {
        device const uint4 *source = reinterpret_cast<device const uint4 *>(
            key_pool +
            (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size);
        for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
          staged[(j * block_size + v % block_size) * Chunks + v / block_size] =
              source[v];
      } else {
        for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
          staged[(j * block_size + v % block_size) * Chunks + v / block_size] =
              uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto k0 = kt.template slice<D, N>(0, 0);
    auto page_scores = qk.template get_destination_cooperative_tensor<
        Q0Tensor, decltype(k0), Score>();
    qk.run(q0, k0, page_scores);
    page_scores.store(st.template slice<N, MM>(0, 0));
  }
  if (thread_index == 0)
    atomic_store_explicit(rescale, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float4 *ks4 =
      IsInt8Ktm ? reinterpret_cast<device const float4 *>(key_scales + ktm_first)
                : nullptr;
  device const float4 *vs4 =
      IsInt8Ktm ? reinterpret_cast<device const float4 *>(value_scales + ktm_first)
                : nullptr;
  inkling2_prefill_page_softmax<Group, Rows, HeadDim, Score, HasBias, IsInt8Ktm,
                                Masked, Hoisted, NoWindow>(
      page_score_tile, score_scale, probabilities, row_max, row_sum,
      previous_scale, rescale, ks4, vs4, rel_bias_raw, rel_bias_w, tree_rows,
      params.rel_extent, params.rel_bias_is_f32, params.rel_mode,
      params.sliding_window, kv_head, num_q_heads, tile_first_row, token_start,
      visible_tokens, anchor, tile_first_pos, active_rows, params.has_tree,
      hoisted, thread_index);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma clang loop unroll(full)
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index))
        continue;
      auto coordinates = running.get_multidimensional_index(index);
      if (!BoundedRescale || uint(coordinates[1]) < M) {
        running[index] *= previous_scale[coordinates[1]];
      }
    }
  }
  if constexpr (IsInt8Ktm) {
    auto vt = tensor(value_pool + ktm_first * D, dextents<int, 2>{N, D},
                     array<int, 2>{1, int(N)});
    auto vs = vt.template slice<N, D>(0, 0);
    pv.run(p0, vs, running);
  } else {
    for (uint step = 0; step < N / Half; ++step) {
      const uint first = token_start + step * Half;
      const uint logical = first / block_size;
      if (logical >= visible_blocks)
        continue;
      device CacheElement *values =
          value_pool +
          (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size +
          first % block_size;
      auto vt = tensor(values, dextents<int, 2>{Half, D},
                       array<int, 2>{1, int(block_size)});
      auto vs = vt.template slice<Half, D>(0, 0);
      auto ps = pt.template slice<Half, MM>(step * Half, 0);
      pv.run(ps, vs, running);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Single-page step for cold boundary/biased pages and SWA loops: runs QK and PV
// once while dispatching the uniform `(page_has_bias, page_unmasked)` softmax
// specialization.
template <uint Group, uint Rows, uint MM, uint HeadDim, bool IsInt8Ktm,
          typename Score, bool BoundedRescale, bool Hoisted, bool NoWindow,
          typename Q0Tensor, typename StTensor, typename PtTensor,
          typename P0Tensor, typename QkOp, typename PvOp,
          typename RunningTensor>
__attribute__((always_inline)) inline void inkling2_prefill_page_step_dynamic(
    uint page, bool page_has_bias, bool page_unmasked, thread Q0Tensor &q0,
    thread StTensor &st, thread PtTensor &pt, thread P0Tensor &p0,
    thread QkOp &qk, thread PvOp &pv, thread RunningTensor &running,
    bool running_full, device const int *table,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *key_pool,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *value_pool,
    device const float *key_scales, device const float *value_scales,
    device const uchar *rel_bias_raw, device const float *rel_bias_w,
    device const uint2 *tree_rows,
    constant Inkling2PagedPrefillParams &params, uint kv_head,
    uint num_q_heads, uint tile_first_row, uint visible_tokens,
    uint visible_blocks, uint anchor, uint tile_first_pos, uint active_rows,
    threadgroup Score *page_score_tile, float score_scale,
    threadgroup bfloat *probabilities,
    threadgroup conditional_t<IsInt8Ktm, int8_t, bfloat> *keys,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    thread const Inkling2PrefillHoistedLane &hoisted, uint thread_index) {
  using CacheElement = conditional_t<IsInt8Ktm, int8_t, bfloat>;
  constexpr ushort M = Rows * Group;
  constexpr ushort N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr ushort Half = PAGED_PREFILL_HALF_TOKENS;
  constexpr ushort D = HeadDim;
  constexpr uint X = 16u / sizeof(CacheElement);
  constexpr uint Chunks = D / X;
  const uint block_size = params.block_size;
  const uint kv_heads = params.kv_heads;
  const uint token_start = page * N;
  ulong ktm_first = 0;
  if constexpr (IsInt8Ktm) {
    ktm_first = (ulong(uint(table[page])) * kv_heads + kv_head) * N;
    auto kt = tensor(key_pool + ktm_first * D, dextents<int, 2>{D, N},
                     array<int, 2>{1, D});
    auto ks = kt.template slice<D, N>(0, 0);
    auto page_scores = qk.template get_destination_cooperative_tensor<
        Q0Tensor, decltype(ks), Score>();
    qk.run(q0, ks, page_scores);
    page_scores.store(st.template slice<N, MM>(0, 0));
  } else {
    const uint blocks_per_page = N / block_size;
    const uint vectors = Chunks * block_size;
    threadgroup uint4 *staged = reinterpret_cast<threadgroup uint4 *>(keys);
    for (uint j = 0; j < blocks_per_page; ++j) {
      const uint logical = page * blocks_per_page + j;
      if (logical < visible_blocks) {
        device const uint4 *source = reinterpret_cast<device const uint4 *>(
            key_pool +
            (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size);
        for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
          staged[(j * block_size + v % block_size) * Chunks + v / block_size] =
              source[v];
      } else {
        for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
          staged[(j * block_size + v % block_size) * Chunks + v / block_size] =
              uint4(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto k0 = kt.template slice<D, N>(0, 0);
    auto page_scores = qk.template get_destination_cooperative_tensor<
        Q0Tensor, decltype(k0), Score>();
    qk.run(q0, k0, page_scores);
    page_scores.store(st.template slice<N, MM>(0, 0));
  }
  if (thread_index == 0)
    atomic_store_explicit(rescale, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  device const float4 *ks4 =
      IsInt8Ktm ? reinterpret_cast<device const float4 *>(key_scales + ktm_first)
                : nullptr;
  device const float4 *vs4 =
      IsInt8Ktm ? reinterpret_cast<device const float4 *>(value_scales + ktm_first)
                : nullptr;
  if (page_has_bias) {
    if (page_unmasked) {
      inkling2_prefill_page_softmax<Group, Rows, HeadDim, Score, true,
                                    IsInt8Ktm, false, Hoisted, NoWindow>(
          page_score_tile, score_scale, probabilities, row_max, row_sum,
          previous_scale, rescale, ks4, vs4, rel_bias_raw, rel_bias_w,
          tree_rows, params.rel_extent, params.rel_bias_is_f32, params.rel_mode,
          params.sliding_window, kv_head, num_q_heads, tile_first_row,
          token_start, visible_tokens, anchor, tile_first_pos, active_rows,
          params.has_tree, hoisted, thread_index);
    } else {
      inkling2_prefill_page_softmax<Group, Rows, HeadDim, Score, true,
                                    IsInt8Ktm, true, Hoisted, NoWindow>(
          page_score_tile, score_scale, probabilities, row_max, row_sum,
          previous_scale, rescale, ks4, vs4, rel_bias_raw, rel_bias_w,
          tree_rows, params.rel_extent, params.rel_bias_is_f32, params.rel_mode,
          params.sliding_window, kv_head, num_q_heads, tile_first_row,
          token_start, visible_tokens, anchor, tile_first_pos, active_rows,
          params.has_tree, hoisted, thread_index);
    }
  } else {
    if (page_unmasked) {
      inkling2_prefill_page_softmax<Group, Rows, HeadDim, Score, false,
                                    IsInt8Ktm, false, Hoisted, NoWindow>(
          page_score_tile, score_scale, probabilities, row_max, row_sum,
          previous_scale, rescale, ks4, vs4, rel_bias_raw, rel_bias_w,
          tree_rows, params.rel_extent, params.rel_bias_is_f32, params.rel_mode,
          params.sliding_window, kv_head, num_q_heads, tile_first_row,
          token_start, visible_tokens, anchor, tile_first_pos, active_rows,
          params.has_tree, hoisted, thread_index);
    } else {
      inkling2_prefill_page_softmax<Group, Rows, HeadDim, Score, false,
                                    IsInt8Ktm, true, Hoisted, NoWindow>(
          page_score_tile, score_scale, probabilities, row_max, row_sum,
          previous_scale, rescale, ks4, vs4, rel_bias_raw, rel_bias_w,
          tree_rows, params.rel_extent, params.rel_bias_is_f32, params.rel_mode,
          params.sliding_window, kv_head, num_q_heads, tile_first_row,
          token_start, visible_tokens, anchor, tile_first_pos, active_rows,
          params.has_tree, hoisted, thread_index);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma clang loop unroll(full)
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index))
        continue;
      auto coordinates = running.get_multidimensional_index(index);
      if (!BoundedRescale || uint(coordinates[1]) < M) {
        running[index] *= previous_scale[coordinates[1]];
      }
    }
  }
  if constexpr (IsInt8Ktm) {
    auto vt = tensor(value_pool + ktm_first * D, dextents<int, 2>{N, D},
                     array<int, 2>{1, int(N)});
    auto vs = vt.template slice<N, D>(0, 0);
    pv.run(p0, vs, running);
  } else {
    for (uint step = 0; step < N / Half; ++step) {
      const uint first = token_start + step * Half;
      const uint logical = first / block_size;
      if (logical >= visible_blocks)
        continue;
      device CacheElement *values =
          value_pool +
          (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size +
          first % block_size;
      auto vt = tensor(values, dextents<int, 2>{Half, D},
                       array<int, 2>{1, int(block_size)});
      auto vs = vt.template slice<Half, D>(0, 0);
      auto ps = pt.template slice<Half, MM>(step * Half, 0);
      pv.run(ps, vs, running);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Core page loop body parameterized on the static `Q0Tensor` type (device int8_t
// for `Int8Queries == true`, threadgroup bfloat for `Int8Queries == false`).
template <uint Group, uint Rows, uint MM, uint HeadDim, bool IsInt8Ktm,
          bool Int8Queries, bool BoundedRescale, bool HasWindow,
          bool DirectStore, typename Q0Tensor>
__attribute__((always_inline)) inline void inkling2_prefill_run_pages(
    Q0Tensor q0, float score_scale, device const int *table,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *key_pool,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *value_pool,
    device const float *key_scales, device const float *value_scales,
    device const uchar *rel_bias_raw, device const float *rel_bias_w,
    device const uint2 *tree_rows,
    constant Inkling2PagedPrefillParams &params, uint kv_head,
    uint num_q_heads, uint tile_first_pos, uint tile_first_row,
    uint active_rows, uint visible_tokens, uint visible_blocks, uint anchor,
    uint page_begin, uint page_end, uint whole_begin, uint whole_end,
    uint bias_start_page, device float *partials, device float *statistics,
    device bfloat *output, device float *lse_out, device const uchar *gate_raw,
    device const uchar *sink_raw, ulong slot, threadgroup float *scores,
    threadgroup bfloat *probabilities,
    threadgroup conditional_t<IsInt8Ktm, int8_t, bfloat> *keys,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    uint thread_index) {
  using CacheElement = conditional_t<IsInt8Ktm, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  constexpr ushort M = Rows * Group;
  constexpr ushort N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr ushort Half = PAGED_PREFILL_HALF_TOKENS;
  constexpr ushort PvK = IsInt8Ktm ? N : Half;
  constexpr ushort D = HeadDim;
  constexpr bool NoWindow = IsInt8Ktm && !HasWindow;
  static_assert(DirectStore || M == MM,
                "two-stage split partials store requires M == MM");

  threadgroup Score *page_score_tile =
      reinterpret_cast<threadgroup Score *>(scores);
  auto st = tensor(page_score_tile, dextents<int, 2>{N, MM}, array<int, 2>{1, N});
  auto pt = tensor(probabilities, dextents<int, 2>{N, MM}, array<int, 2>{1, N});
  auto value_type = tensor(
      static_cast<device CacheElement *>(nullptr), dextents<int, 2>{PvK, D},
      array<int, 2>{1, IsInt8Ktm ? int(N) : int(params.block_size)});
  auto p0 = pt.template slice<PvK, MM>(0, 0);
  auto v0 = value_type.template slice<PvK, D>(0, 0);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(MM, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(MM, D, PvK, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(v0), float>();
  const bool running_full =
      uint(running.get_capacity()) * PAGED_PREFILL_THREADS == uint(MM) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  if constexpr (HasWindow) {
    // SWA (`sliding_window > 0`): hoist per-lane `r0..r3` and bounds ONCE across
    // the tile's <= 33-page window, avoiding 33x repeated `r` & `tree_rows` loads.
    Inkling2PrefillHoistedLane hoisted{};
    constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
    if (thread_index < LanesPerRow * M) {
      const uint fused_row = thread_index / LanesPerRow;
      const uint query_row = min(fused_row / Group, active_rows - 1u);
      const uint global_q_row = tile_first_row + query_row;
      const bool in_tree = (params.has_tree != 0u);
      uint tree_ancestors = 0u;
      uint tree_depth = 0u;
      if (in_tree) {
        const uint2 trow = tree_rows[global_q_row];
        tree_ancestors = trow.x;
        tree_depth = trow.y >> 16u;
      }
      const uint slot_pos = tile_first_pos + query_row;
      const uint q_pos = in_tree ? (anchor + tree_depth) : slot_pos;
      const uint limit = min(visible_tokens, slot_pos + 1u);
      const uint row_lower =
          (params.sliding_window > 0u && q_pos + 1u > params.sliding_window)
              ? (q_pos + 1u - params.sliding_window)
              : 0u;
      hoisted.q_pos = q_pos;
      hoisted.limit = limit;
      hoisted.row_lower = row_lower;
      hoisted.tree_ancestors = tree_ancestors;
      hoisted.tree_depth = tree_depth;
      hoisted.in_tree = in_tree;
      if (params.rel_extent > 0u && params.rel_mode != 0u) {
        const uint global_q_head = kv_head * Group + (fused_row % Group);
        if (params.rel_mode == 2u) {
          const device float4 *r4 =
              reinterpret_cast<const device float4 *>(rel_bias_raw) +
              (ulong(global_q_row) * num_q_heads + global_q_head) * 4ul;
          hoisted.r0 = r4[0];
          hoisted.r1 = r4[1];
          hoisted.r2 = r4[2];
          hoisted.r3 = r4[3];
        } else {
          hoisted.bias_row_base =
              (ulong(global_q_row) * num_q_heads + global_q_head) *
              params.rel_extent;
        }
      }
    }
    for (uint page = page_begin; page < page_end; ++page) {
      const bool page_has_bias = (page >= bias_start_page);
      const bool page_unmasked = (page >= whole_begin && page < whole_end);
      inkling2_prefill_page_step_dynamic<Group, Rows, MM, HeadDim, IsInt8Ktm,
                                         Score, BoundedRescale, true, false>(
          page, page_has_bias, page_unmasked, q0, st, pt, p0, qk, pv, running,
          running_full, table, key_pool, value_pool, key_scales, value_scales,
          rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, num_q_heads,
          tile_first_row, visible_tokens, visible_blocks, anchor,
          tile_first_pos, active_rows, page_score_tile, score_scale,
          probabilities, keys, row_max, row_sum, previous_scale, rescale,
          hoisted, thread_index);
    }
  } else {
    // Global (`HasWindow == false`, or runtime-windowed BF16): hot/cold fission
    // keeps `r0..r3`, `rel_bias`, `tree_rows`, and `seen` completely out of the
    // branch-free `[fast_begin, fast_end)` hot loop covering 99%+ of Global pages!
    Inkling2PrefillHoistedLane no_hoist{};
    const uint hot_lo = NoWindow ? page_begin : max(page_begin, whole_begin);
    const uint hot_hi = min(page_end, min(whole_end, bias_start_page));
    const bool has_hot = hot_lo < hot_hi;
    const uint fast_begin = has_hot ? hot_lo : page_begin;
    const uint fast_end = has_hot ? hot_hi : page_begin;

    if constexpr (!NoWindow) {
      // Cold head `[page_begin, fast_begin)`: window-clipped pages before `whole_begin`.
      for (uint page = page_begin; page < fast_begin; ++page) {
        const bool page_has_bias = (page >= bias_start_page);
        inkling2_prefill_page_step_dynamic<Group, Rows, MM, HeadDim, IsInt8Ktm,
                                           Score, BoundedRescale, false, false>(
            page, page_has_bias, false, q0, st, pt, p0, qk, pv, running,
            running_full, table, key_pool, value_pool, key_scales, value_scales,
            rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, num_q_heads,
            tile_first_row, visible_tokens, visible_blocks, anchor,
            tile_first_pos, active_rows, page_score_tile, score_scale,
            probabilities, keys, row_max, row_sum, previous_scale, rescale,
            no_hoist, thread_index);
      }
    }
    // Branch-free hot loop `[fast_begin, fast_end)`: HasBias=false, Masked=false!
    for (uint page = fast_begin; page < fast_end; ++page) {
      inkling2_prefill_page_step<Group, Rows, MM, HeadDim, IsInt8Ktm, Score,
                                 BoundedRescale, false, false, false, NoWindow>(
          page, q0, st, pt, p0, qk, pv, running, running_full, table, key_pool,
          value_pool, key_scales, value_scales, rel_bias_raw, rel_bias_w,
          tree_rows, params, kv_head, num_q_heads, tile_first_row,
          visible_tokens, visible_blocks, anchor, tile_first_pos, active_rows,
          page_score_tile, score_scale, probabilities, keys, row_max, row_sum,
          previous_scale, rescale, no_hoist, thread_index);
    }
    // Cold tail `[fast_end, page_end)`: biased and/or causal/tree-masked pages.
    for (uint page = fast_end; page < page_end; ++page) {
      const bool page_has_bias = (page >= bias_start_page);
      const bool page_unmasked = (page >= whole_begin && page < whole_end);
      inkling2_prefill_page_step_dynamic<Group, Rows, MM, HeadDim, IsInt8Ktm,
                                         Score, BoundedRescale, false,
                                         NoWindow>(
          page, page_has_bias, page_unmasked, q0, st, pt, p0, qk, pv, running,
          running_full, table, key_pool, value_pool, key_scales, value_scales,
          rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, num_q_heads,
          tile_first_row, visible_tokens, visible_blocks, anchor,
          tile_first_pos, active_rows, page_score_tile, score_scale,
          probabilities, keys, row_max, row_sum, previous_scale, rescale,
          no_hoist, thread_index);
    }
  }

  if constexpr (DirectStore) {
    (void)partials;
    (void)statistics;
    (void)slot;
    const uint active_fused = active_rows * Group;
    if ((params.write_lse != 0u || params.has_gate_sink != 0u) &&
        thread_index < active_fused) {
      const float denom = row_sum[thread_index];
      const float rmax = row_max[thread_index];
      const float lse_val =
          (denom > 0.0f) ? (rmax + precise::log(denom)) : -INFINITY;
      const uint local_row = thread_index / Group;
      const uint row = tile_first_row + local_row;
      const uint q_head = kv_head * Group + (thread_index % Group);
      if (params.write_lse != 0u) {
        lse_out[ulong(row) * ulong(num_q_heads) + ulong(q_head)] = lse_val;
      }
      if (params.has_gate_sink != 0u) {
        const ulong sink_idx =
            ulong(row) * ulong(params.sink_row_stride) + ulong(q_head);
        const float sink_val = inkling2_prefill_read_bias(
            sink_raw, sink_idx, params.sink_is_f32);
        previous_scale[thread_index] =
            inkling2_prefill_precise_sigmoid(lse_val - sink_val);
      }
    }
    if (params.has_gate_sink != 0u) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index))
        continue;
      const auto coordinates = running.get_multidimensional_index(index);
      const uint d = uint(coordinates[0]);
      const uint fused_row = uint(coordinates[1]);
      if (fused_row >= active_fused)
        continue;
      const float denom = row_sum[fused_row];
      float o_f = denom > 0.0f ? running[index] / denom : 0.0f;
      const uint row = tile_first_row + fused_row / Group;
      const uint q_head = kv_head * Group + (fused_row % Group);
      if (params.has_gate_sink != 0u) {
        const ulong gate_idx = ulong(row) * ulong(params.gate_row_stride) +
                               ulong(q_head) * D + ulong(d);
        const float g_val = inkling2_prefill_read_bias(
            gate_raw, gate_idx, params.gate_is_f32);
        o_f = inkling2_prefill_apply_gate_sink_prescaled(
            o_f, g_val, previous_scale[fused_row]);
      }
      output[(ulong(row) * ulong(num_q_heads) + ulong(q_head)) * D + ulong(d)] =
          bfloat(o_f);
    }
  } else {
    (void)output;
    (void)lse_out;
    (void)gate_raw;
    (void)sink_raw;
    if constexpr (Int8Queries) {
      // Ensure every thread's device reads of `q_codes_dev` (which aliases this
      // TG's `partials + slot * M * D` slice) complete before overwriting with FP32.
      threadgroup_barrier(mem_flags::mem_device);
    }
    auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                         array<int, 2>{1, D});
    running.store(target.template slice<D, M>(0, 0));
    if (thread_index < M) {
      statistics[(slot * M + thread_index) * 2] = row_max[thread_index];
      statistics[(slot * M + thread_index) * 2 + 1] = row_sum[thread_index];
    }
  }
}

// Unified page loop for Inkling2 KTM INT8 and BF16 vLLM pools (G=3, D=128):
// - `Int8Queries == false`: cooperatively stages raw `[params.rows, num_q_heads, HeadDim]`
//   BF16 queries into `q_tile [MM, HeadDim]` in threadgroup SRAM.
// - `Int8Queries == true`: quantizes directly from `raw_queries` in registers into
//   `q_codes_dev [MM, HeadDim]` in device memory (aliasing this TG's private `partials`
//   slice on split kernels, or compact `q_codes` scratch on `direct_r21`), removing
//   `q_tile` from threadgroup SRAM completely.
template <uint Group, uint Rows, uint HeadDim, bool IsInt8Ktm,
          bool Int8Queries, bool BoundedRescale, bool HasWindow,
          bool DirectStore>
inline void inkling2_prefill_page_loop(
    device const bfloat *raw_queries, device const int *table,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *key_pool,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *value_pool,
    device const float *key_scales, device const float *value_scales,
    device const uchar *rel_bias_raw, device const float *rel_bias_w,
    device const uint2 *tree_rows,
    constant Inkling2PagedPrefillParams &params, uint kv_head,
    uint tile_first_pos, uint tile_first_row, uint active_rows, uint splits,
    uint split, device float *partials, device float *statistics,
    device int8_t *q_codes_dev, device bfloat *output, device float *lse_out,
    device const uchar *gate_raw, device const uchar *sink_raw, ulong slot,
    threadgroup bfloat *q_tile, threadgroup float *scores,
    threadgroup bfloat *probabilities,
    threadgroup conditional_t<IsInt8Ktm, int8_t, bfloat> *keys,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    uint thread_index) {
  static_assert(IsInt8Ktm || !Int8Queries, "INT8 queries require KTM INT8 pages");
  static_assert(!DirectStore || IsInt8Ktm, "direct r21 requires KTM INT8 pages");
  constexpr ushort M = Rows * Group;
  constexpr ushort MM = inkling2_prefill_matmul_rows(M);
  constexpr ushort N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr ushort D = HeadDim;
  constexpr bool NoWindow = IsInt8Ktm && !HasWindow;
  if constexpr (IsInt8Ktm) {
    if (params.block_size != N)
      return;
  }
  const uint block_size = params.block_size;
  const uint kv_heads = params.kv_heads;
  const uint num_q_heads = kv_heads * Group;
  const uint anchor = params.committed_tokens;
  const uint window_pos = (params.has_tree != 0u) ? anchor : tile_first_pos;
  const uint visible_tokens = tile_first_pos + active_rows;
  const uint visible_blocks =
      IsInt8Ktm ? 0u : (visible_tokens + block_size - 1u) / block_size;
  uint first_page = 0u, last_page_excl = 0u;
  if constexpr (NoWindow) {
    first_page = 0u;
    last_page_excl = paged_prefill_pages(visible_tokens);
  } else {
    inkling2_active_page_range(window_pos, visible_tokens,
                               params.sliding_window, first_page, last_page_excl);
  }
  const uint active_pages =
      last_page_excl > first_page ? last_page_excl - first_page : 0u;
  if (active_pages == 0u) {
    if constexpr (DirectStore) {
      const uint active_fused = active_rows * Group;
      const uint total_elems = active_fused * HeadDim;
      for (uint idx = thread_index; idx < total_elems;
           idx += PAGED_PREFILL_THREADS) {
        const uint d = idx % HeadDim;
        const uint fused_r = idx / HeadDim;
        const uint row = tile_first_row + fused_r / Group;
        const uint q_head = kv_head * Group + fused_r % Group;
        output[(ulong(row) * ulong(num_q_heads) + ulong(q_head)) * HeadDim +
               ulong(d)] = bfloat(0.0f);
      }
      if (params.write_lse != 0u && thread_index < active_fused) {
        const uint row = tile_first_row + thread_index / Group;
        const uint q_head = kv_head * Group + thread_index % Group;
        lse_out[ulong(row) * ulong(num_q_heads) + ulong(q_head)] = -INFINITY;
      }
    }
    return;
  }
  const uint per_split = paged_prefill_pages_per_split(active_pages, splits);
  const uint page_begin = first_page + split * per_split;
  if (page_begin >= last_page_excl)
    return;
  const uint page_end = min(last_page_excl, page_begin + per_split);

  // Earliest key position that can ever receive a non-zero rel_bias in this tile.
  const uint bias_min_k =
      (params.rel_extent > 0u && window_pos + 1u > params.rel_extent)
          ? (window_pos + 1u - params.rel_extent)
          : 0u;
  const uint bias_start_page =
      (params.rel_extent == 0u || params.rel_mode == 0u) ? page_end
                                                         : (bias_min_k / N);
  // Latest sliding-window lower bound across all active query rows in this tile;
  // any page in `[whole_begin, whole_end)` is wholly unmasked for all rows.
  uint whole_begin = 0u;
  uint whole_end = 0u;
  if constexpr (NoWindow) {
    whole_begin = 0u;
    whole_end = (params.has_tree == 0u) ? (tile_first_pos / N) : (anchor / N);
  } else {
    const uint whole_min_k =
        (params.sliding_window > 0u && visible_tokens > params.sliding_window)
            ? (visible_tokens - params.sliding_window)
            : 0u;
    whole_begin =
        (params.has_tree == 0u)
            ? (whole_min_k / N + ((whole_min_k % N) != 0u ? 1u : 0u))
            : ((params.sliding_window == 0u) ? 0u : page_end);
    whole_end =
        (params.has_tree == 0u)
            ? (tile_first_pos / N)
            : ((params.sliding_window == 0u) ? (anchor / N) : 0u);
  }

  float score_scale = paged_prefill_scale<HeadDim>();
  if constexpr (Int8Queries) {
    (void)q_tile;
    score_scale = paged_int8_score_scale<HeadDim>(
        inkling2_prefill_query_codes_dev<Group, Rows, MM, HeadDim>(
            raw_queries, q_codes_dev, kv_head, num_q_heads, tile_first_row,
            active_rows, thread_index));
  } else {
    (void)q_codes_dev;
    // Cooperatively stage `[MM, HeadDim]` of raw `[params.rows, num_q_heads, HeadDim]`
    // into threadgroup SRAM `q_tile` via 16B `uint4` loads (0-padded past `active_rows`
    // and across any matmul pad rows `M .. MM-1`).
    constexpr uint QVecsPerRow = HeadDim / 8u;
    constexpr uint QTotalVecs = MM * QVecsPerRow;
    threadgroup uint4 *q_dst4 = reinterpret_cast<threadgroup uint4 *>(q_tile);
    for (uint idx = thread_index; idx < QTotalVecs; idx += PAGED_PREFILL_THREADS) {
      const uint fused_r = idx / QVecsPerRow;
      const uint vec = idx % QVecsPerRow;
      const uint r = fused_r / Group;
      const uint g = fused_r % Group;
      if (fused_r < M && r < active_rows) {
        const ulong src_row = ulong(tile_first_row + r) * ulong(num_q_heads) +
                              ulong(kv_head * Group + g);
        q_dst4[idx] = reinterpret_cast<device const uint4 *>(
            raw_queries + src_row * HeadDim)[vec];
      } else {
        q_dst4[idx] = uint4(0);
      }
    }
  }
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  } else if constexpr (MM > M) {
    if (thread_index < MM) {
      // Pad rows (row 63 for r21): no softmax lane owns them; keep scale = 1.0f.
      previous_scale[thread_index] = 1.0f;
    }
  }
  if constexpr (MM > M) {
    // Zero-initialize pad rows of `probabilities` once before the page loop.
    constexpr uint PadVecs = (MM - M) * (N / 8u);
    threadgroup uint4 *prob_pad4 =
        reinterpret_cast<threadgroup uint4 *>(probabilities + M * N);
    for (uint idx = thread_index; idx < PadVecs; idx += PAGED_PREFILL_THREADS) {
      prob_pad4[idx] = uint4(0);
    }
  }
  threadgroup_barrier(Int8Queries
                          ? (mem_flags::mem_threadgroup | mem_flags::mem_device)
                          : mem_flags::mem_threadgroup);

  if constexpr (Int8Queries) {
    auto qt = tensor(q_codes_dev, dextents<int, 2>{D, MM}, array<int, 2>{1, D});
    auto q0 = qt.template slice<D, MM>(0, 0);
    inkling2_prefill_run_pages<Group, Rows, MM, HeadDim, IsInt8Ktm, true,
                               BoundedRescale, HasWindow, DirectStore>(
        q0, score_scale, table, key_pool, value_pool, key_scales, value_scales,
        rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, num_q_heads,
        tile_first_pos, tile_first_row, active_rows, visible_tokens,
        visible_blocks, anchor, page_begin, page_end, whole_begin, whole_end,
        bias_start_page, partials, statistics, output, lse_out, gate_raw,
        sink_raw, slot, scores, probabilities, keys, row_max, row_sum,
        previous_scale, rescale, thread_index);
  } else {
    auto qt = tensor(q_tile, dextents<int, 2>{D, MM}, array<int, 2>{1, D});
    auto q0 = qt.template slice<D, MM>(0, 0);
    inkling2_prefill_run_pages<Group, Rows, MM, HeadDim, IsInt8Ktm, false,
                               BoundedRescale, HasWindow, DirectStore>(
        q0, score_scale, table, key_pool, value_pool, key_scales, value_scales,
        rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, num_q_heads,
        tile_first_pos, tile_first_row, active_rows, visible_tokens,
        visible_blocks, anchor, page_begin, page_end, whole_begin, whole_end,
        bias_start_page, partials, statistics, output, lse_out, gate_raw,
        sink_raw, slot, scores, probabilities, keys, row_max, row_sum,
        previous_scale, rescale, thread_index);
  }
}

// Inkling2 prefill reduce: emits BF16 `output` (with optional fused gate+sink) + optional F32 `lse`.
template <uint Group, uint Rows, uint HeadDim>
inline void inkling2_prefill_reduce_phase(
    device const float *partials, device const float *statistics,
    device bfloat *output, device float *lse_out,
    device const uchar *gate_raw, device const uchar *sink_raw,
    constant Inkling2PagedPrefillParams &params, uint3 group, uint thread_index,
    threadgroup float *weights, threadgroup float *group_values) {
  constexpr uint M = Rows * Group;
  constexpr uint D = HeadDim;
  const uint fused_row = group.y;
  const PagedPrefillTile tile =
      inkling2_prefill_tile<Group, Rows, HeadDim>(params, group.x, group.z);
  if (!tile.active || fused_row >= M || thread_index >= D)
    return;
  const uint row = tile.first_row + fused_row / Group;
  if (row >= params.rows)
    return;
  const uint query_heads = params.kv_heads * Group;
  const uint q_head = group.x * Group + fused_row % Group;
  const ulong out_head_idx = ulong(row) * query_heads + q_head;
  device bfloat *row_output = output + out_head_idx * D;

  uint first_page = 0u, last_page_excl = 0u;
  const uint window_pos =
      (params.has_tree != 0u) ? params.committed_tokens : tile.first_position;
  inkling2_active_page_range(window_pos, tile.first_position + tile.active_rows,
                             params.sliding_window, first_page, last_page_excl);
  const uint active_pages =
      last_page_excl > first_page ? last_page_excl - first_page : 0u;
  if (active_pages == 0u) {
    row_output[thread_index] = bfloat(0.0f);
    if (thread_index == 0u && params.write_lse != 0u)
      lse_out[out_head_idx] = -INFINITY;
    return;
  }
  const uint per_split = paged_prefill_pages_per_split(active_pages, tile.splits);
  const uint written = (active_pages + per_split - 1u) / per_split;

  const uint lane = thread_index % 32u, sg = thread_index / 32u;
  const ulong stat = ((tile.first_slot + thread_index) * M + fused_row) * 2u;
  const float split_sum = thread_index < written ? statistics[stat + 1u] : 0.0f;
  const float maximum =
      (thread_index < written && split_sum > 0.0f) ? statistics[stat] : -INFINITY;
  const float group_maximum = simd_max(maximum);
  if (lane == 0u)
    group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_maximum =
      simd_max(lane < D / 32u ? group_values[lane] : -INFINITY);
  if (thread_index < written) {
    weights[thread_index] = (split_sum > 0.0f && row_maximum > -INFINITY)
                                ? fast::exp(maximum - row_maximum)
                                : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  for (uint split = 0u; split < written; ++split) {
    const float weight = weights[split];
    if (weight > 0.0f) {
      const ulong slot = (tile.first_slot + split) * M + fused_row;
      numerator += weight * partials[slot * D + thread_index];
      denominator += weight * statistics[slot * 2u + 1u];
    }
  }
  float o_f = denominator > 0.0f ? numerator / denominator : 0.0f;
  const float lse_val =
      (denominator > 0.0f) ? (row_maximum + precise::log(denominator)) : -INFINITY;
  if (params.has_gate_sink != 0u) {
    const ulong sink_idx = ulong(row) * ulong(params.sink_row_stride) + ulong(q_head);
    const float sink_val = inkling2_prefill_read_bias(
        sink_raw, sink_idx, params.sink_is_f32);
    const ulong gate_idx = ulong(row) * ulong(params.gate_row_stride) +
                           ulong(q_head) * D + ulong(thread_index);
    const float g_val =
        inkling2_prefill_read_bias(gate_raw, gate_idx, params.gate_is_f32);
    o_f = inkling2_prefill_apply_gate_sink(o_f, g_val, lse_val, sink_val);
  }
  row_output[thread_index] = bfloat(o_f);
  if (thread_index == 0u && params.write_lse != 0u) {
    lse_out[out_head_idx] = lse_val;
  }
}

// Allocate `q_tile` in threadgroup SRAM ONLY for BF16-query (`Int8Queries == false`)
// kernels; INT8-query (`q8q`) kernels quantize directly into device memory so
// `staticTGMem` drops from 11,056 B -> 4,912 B (r8), 22,096 B -> 9,808 B (r16),
// and 29,456 B -> 13,072 B (direct r21).
#define INKLING2_Q_TILE_DECL_false(Size) alignas(16) threadgroup bfloat q_tile[Size];
#define INKLING2_Q_TILE_DECL_true(Size)  threadgroup bfloat *q_tile = static_cast<threadgroup bfloat *>(nullptr);

#define INKLING2_PAGED_PREFILL_KTM_SPLIT(Name, Group, Rows, HeadDim,             \
                                         Int8Queries, HasWindow)                 \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                  \
      device const bfloat *queries [[buffer(0)]],                                \
      device float *partials [[buffer(1)]],                                      \
      device float *statistics [[buffer(2)]],                                    \
      device const int *table [[buffer(3)]],                                     \
      device int8_t *key_pool [[buffer(4)]],                                     \
      device int8_t *value_pool [[buffer(5)]],                                   \
      device const float *key_scales [[buffer(6)]],                              \
      device const float *value_scales [[buffer(7)]],                            \
      device const uchar *rel_bias_raw [[buffer(8)]],                            \
      constant Inkling2PagedPrefillParams &params [[buffer(9)]],                 \
      device const float *rel_bias_w [[buffer(10)]],                             \
      device const uint2 *tree_rows [[buffer(11)]],                              \
      uint3 group [[threadgroup_position_in_grid]],                              \
      uint thread_index [[thread_index_in_threadgroup]]) {                       \
    constexpr uint M = Group * Rows;                                             \
    constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;                                \
    INKLING2_Q_TILE_DECL_##Int8Queries(M * HeadDim)                              \
    alignas(16) threadgroup float scores[M * N];                                 \
    alignas(16) threadgroup bfloat probabilities[M * N];                         \
    threadgroup float row_max[M];                                                \
    threadgroup float row_sum[M];                                                \
    threadgroup float previous_scale[M];                                         \
    threadgroup atomic_uint rescale;                                             \
    const uint split = group.z;                                                  \
    const uint kv_head = group.x;                                                \
    const PagedPrefillTile tile =                                                \
        inkling2_prefill_tile<Group, Rows, HeadDim>(params, kv_head, group.y);   \
    if (!tile.active || split >= tile.splits)                                    \
      return;                                                                    \
    const ulong slot = tile.first_slot + split;                                  \
    device int8_t *q_codes_dev =                                                 \
        reinterpret_cast<device int8_t *>(partials + slot * M * HeadDim);        \
    inkling2_prefill_page_loop<Group, Rows, HeadDim, true, Int8Queries, true,    \
                               HasWindow, false>(                                \
        queries, table, key_pool, value_pool, key_scales, value_scales,          \
        rel_bias_raw, rel_bias_w, tree_rows, params, kv_head,                    \
        tile.first_position, tile.first_row, tile.active_rows, tile.splits,      \
        split, partials, statistics, q_codes_dev, nullptr, nullptr, nullptr,     \
        nullptr, slot, q_tile, scores, probabilities,                            \
        static_cast<threadgroup int8_t *>(nullptr), row_max, row_sum,            \
        previous_scale, &rescale, thread_index);                                 \
  }

#define INKLING2_PAGED_PREFILL_KTM_DIRECT(Name, Group, Rows, HeadDim,            \
                                          Int8Queries, HasWindow)                \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                  \
      device const bfloat *queries [[buffer(0)]],                                \
      device int8_t *q_codes [[buffer(1)]],                                      \
      device bfloat *output [[buffer(2)]],                                       \
      device const int *table [[buffer(3)]],                                     \
      device int8_t *key_pool [[buffer(4)]],                                     \
      device int8_t *value_pool [[buffer(5)]],                                   \
      device const float *key_scales [[buffer(6)]],                              \
      device const float *value_scales [[buffer(7)]],                            \
      device const uchar *rel_bias_raw [[buffer(8)]],                            \
      constant Inkling2PagedPrefillParams &params [[buffer(9)]],                 \
      device const float *rel_bias_w [[buffer(10)]],                             \
      device float *lse_out [[buffer(11)]],                                      \
      device const uchar *gate_raw [[buffer(12)]],                               \
      device const uchar *sink_raw [[buffer(13)]],                               \
      uint3 group [[threadgroup_position_in_grid]],                              \
      uint thread_index [[thread_index_in_threadgroup]]) {                       \
    constexpr uint M = Group * Rows;                                             \
    constexpr uint MM = inkling2_prefill_matmul_rows(M);                         \
    constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;                                \
    INKLING2_Q_TILE_DECL_##Int8Queries(MM * HeadDim)                             \
    alignas(16) threadgroup float scores[MM * N];                                \
    alignas(16) threadgroup bfloat probabilities[MM * N];                        \
    threadgroup float row_max[MM];                                               \
    threadgroup float row_sum[MM];                                               \
    threadgroup float previous_scale[MM];                                        \
    threadgroup atomic_uint rescale;                                             \
    const uint kv_head = group.x;                                                \
    const PagedPrefillTile tile =                                                \
        inkling2_prefill_tile<Group, Rows, HeadDim>(params, kv_head, group.y);   \
    if (!tile.active || params.split_count != 1u || params.has_tree != 0u)       \
      return;                                                                    \
    const ulong slot = tile.first_slot;                                          \
    device int8_t *q_codes_dev =                                                 \
        Int8Queries ? (q_codes + slot * MM * HeadDim) : nullptr;                 \
    inkling2_prefill_page_loop<Group, Rows, HeadDim, true, Int8Queries, false,   \
                               HasWindow, true>(                                 \
        queries, table, key_pool, value_pool, key_scales, value_scales,          \
        rel_bias_raw, rel_bias_w, nullptr, params, kv_head, tile.first_position, \
        tile.first_row, tile.active_rows, 1u, 0u, nullptr, nullptr, q_codes_dev, \
        output, lse_out, gate_raw, sink_raw, slot, q_tile, scores,               \
        probabilities, static_cast<threadgroup int8_t *>(nullptr), row_max,      \
        row_sum, previous_scale, &rescale, thread_index);                        \
  }

#define INKLING2_PAGED_PREFILL_BF16_SPLIT(Name, Group, Rows, HeadDim)            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                  \
      device const bfloat *queries [[buffer(0)]],                                \
      device float *partials [[buffer(1)]],                                      \
      device float *statistics [[buffer(2)]],                                    \
      device const int *table [[buffer(3)]],                                     \
      device bfloat *key_pool [[buffer(4)]],                                     \
      device bfloat *value_pool [[buffer(5)]],                                   \
      device const uchar *rel_bias_raw [[buffer(6)]],                            \
      constant Inkling2PagedPrefillParams &params [[buffer(7)]],                 \
      device const float *rel_bias_w [[buffer(8)]],                              \
      device const uint2 *tree_rows [[buffer(9)]],                               \
      uint3 group [[threadgroup_position_in_grid]],                              \
      uint thread_index [[thread_index_in_threadgroup]]) {                       \
    constexpr uint M = Group * Rows;                                             \
    constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;                                \
    alignas(16) threadgroup bfloat q_tile[M * HeadDim];                          \
    alignas(16) threadgroup float scores[M * N];                                 \
    alignas(16) threadgroup bfloat probabilities[M * N];                         \
    alignas(16) threadgroup bfloat keys[N * HeadDim];                            \
    threadgroup float row_max[M];                                                \
    threadgroup float row_sum[M];                                                \
    threadgroup float previous_scale[M];                                         \
    threadgroup atomic_uint rescale;                                             \
    const uint split = group.z;                                                  \
    const uint kv_head = group.x;                                                \
    const PagedPrefillTile tile =                                                \
        inkling2_prefill_tile<Group, Rows, HeadDim>(params, kv_head, group.y);   \
    if (!tile.active || split >= tile.splits)                                    \
      return;                                                                    \
    inkling2_prefill_page_loop<Group, Rows, HeadDim, false, false, true, false,  \
                               false>(                                           \
        queries, table, key_pool, value_pool, nullptr, nullptr,                  \
        rel_bias_raw, rel_bias_w, tree_rows, params, kv_head, tile.first_position,\
        tile.first_row, tile.active_rows, tile.splits, split, partials,          \
        statistics, nullptr, nullptr, nullptr, nullptr, nullptr,                 \
        tile.first_slot + split, q_tile, scores, probabilities, keys,            \
        row_max, row_sum, previous_scale, &rescale, thread_index);               \
  }

#define INKLING2_PAGED_PREFILL_REDUCE(Name, Group, Rows, HeadDim)                \
  [[kernel, max_total_threads_per_threadgroup(HeadDim)]] void Name(              \
      device const float *partials [[buffer(0)]],                                \
      device const float *statistics [[buffer(1)]],                              \
      device bfloat *output [[buffer(2)]],                                       \
      device float *lse_out [[buffer(3)]],                                       \
      constant Inkling2PagedPrefillParams &params [[buffer(4)]],                 \
      device const uchar *gate_raw [[buffer(5)]],                                \
      device const uchar *sink_raw [[buffer(6)]],                                \
      uint3 group [[threadgroup_position_in_grid]],                              \
      uint thread_index [[thread_index_in_threadgroup]]) {                       \
    threadgroup float weights[PAGED_PREFILL_MAX_SPLITS];                         \
    threadgroup float group_values[HeadDim / 32];                                \
    inkling2_prefill_reduce_phase<Group, Rows, HeadDim>(                         \
        partials, statistics, output, lse_out, gate_raw, sink_raw, params,       \
        group, thread_index, weights, group_values);                             \
  }

// Two-stage r8 verify/prefill splits (`M = 24`, BoundedRescale=true): Global & SWA
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8_split_g3_d128_ktm, 3, 8, 128, false, false)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8q_split_g3_d128_ktm, 3, 8, 128, true, false)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8_split_g3_d128_ktm_swa, 3, 8, 128, false, true)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8q_split_g3_d128_ktm_swa, 3, 8, 128, true, true)
INKLING2_PAGED_PREFILL_BF16_SPLIT(inkling2_paged_prefill_bf16_split_g3_d128, 3, 8, 128)
INKLING2_PAGED_PREFILL_REDUCE(inkling2_paged_prefill_reduce_g3_d128, 3, 8, 128)

// Single-tile 16-row verify splits (`M = 48`, BoundedRescale=true): Global & SWA
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8_split_g3_d128_ktm_r16, 3, 16, 128, false, false)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8q_split_g3_d128_ktm_r16, 3, 16, 128, true, false)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8_split_g3_d128_ktm_r16_swa, 3, 16, 128, false, true)
INKLING2_PAGED_PREFILL_KTM_SPLIT(inkling2_paged_prefill_q8q_split_g3_d128_ktm_r16_swa, 3, 16, 128, true, true)
INKLING2_PAGED_PREFILL_BF16_SPLIT(inkling2_paged_prefill_bf16_split_g3_d128_r16, 3, 16, 128)
INKLING2_PAGED_PREFILL_REDUCE(inkling2_paged_prefill_reduce_g3_d128_r16, 3, 16, 128)

// Direct single-pass r21 prefill (`Rows = 21, M = 63 -> MM = 64`, BoundedRescale=false):
// skips FP32 partials/statistics + Stage 2 reduce completely (Splash 1.7.4 direct_r21).
INKLING2_PAGED_PREFILL_KTM_DIRECT(inkling2_paged_prefill_q8_direct_g3_d128_ktm_r21, 3, 21, 128, false, false)
INKLING2_PAGED_PREFILL_KTM_DIRECT(inkling2_paged_prefill_q8q_direct_g3_d128_ktm_r21, 3, 21, 128, true, false)
INKLING2_PAGED_PREFILL_KTM_DIRECT(inkling2_paged_prefill_q8_direct_g3_d128_ktm_r21_swa, 3, 21, 128, false, true)
INKLING2_PAGED_PREFILL_KTM_DIRECT(inkling2_paged_prefill_q8q_direct_g3_d128_ktm_r21_swa, 3, 21, 128, true, true)
