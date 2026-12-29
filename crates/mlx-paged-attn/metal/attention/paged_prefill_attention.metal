// Chunked prefill and verify attention in place over the block-paged KV pool
// (Splash kernels/common/paged_attention_tile.h and
// kernels/prefill/paged_attention.metal): the chunk's rows are stored into
// the pool first, then every query row reads its whole history, its own row
// included, back from the pool pages (INT8 rows with their f32 scales, or
// BF16).
//
// A threadgroup owns one KV head, one 8-row query tile (or a part of one,
// tile_part) and one history split; the GQA group is fused, M = rows x
// query heads per KV head <= 64. A page is 32 tokens (Splash
// SplashKvPageTokens): 32 / block_size pool blocks. Each split writes fp32
// partials and {max, sum} statistics for a reduce that combines the splits
// in their order.
//
// Pool layout (vLLM): K [blocks][KV][D / X][block_size][X] with X 16 bytes of
// elements, V [blocks][KV][D][block_size], INT8 scales [blocks][KV][block_size].
// K is staged into threadgroup memory token-major per page; V is a device
// operand of the PV product read in place, 16 tokens at a time.
//
// Queries are KV-head-major [KV][chunk_stride][G][D] (Splash Staging), so a
// tile's fused rows form one contiguous M x D tensor. The reduce writes the
// output token-major [rows][query heads][D].
//
// Over INT8 pages each split kernel also has an INT8-query entry (`q8q`,
// Splash Int8Queries): it quantizes its tile's queries once, a scale per
// fused row by the int8-activation rule, and scores the codes against the
// INT8 keys, exact in int32 (|sum| < 2^22 at 256 dimensions). The decode
// kernels read the same codes from paged_prefill_attention_query_codes.

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>

using namespace metal;
using namespace mpp::tensor_ops;

#define PAGED_PREFILL_PAGE_TOKENS 32u
#define PAGED_PREFILL_TILE_ROWS 8u
#define PAGED_PREFILL_MAX_ROWS 2048u
#define PAGED_PREFILL_MAX_SPLITS 128u
#define PAGED_PREFILL_HALF_TOKENS 16u
#define PAGED_PREFILL_THREADS 256u
// Lanes of one fused row in the page loop: the softmax's, eight of a page's
// tokens each, and the query quantizer's, so each lane holds its own row's
// query scale (Splash SplashAttentionLanesPerRow).
#define PAGED_PREFILL_LANES_PER_ROW 4u

// Mirrored by the host's PagedPrefillParams (mlx_paged_dispatch.h).
struct PagedPrefillParams {
  uint committed_tokens;
  uint rows;
  uint chunk_stride;
  uint table_entries;
  uint split_count;
  uint max_splits;
  uint block_size;
  uint kv_heads;
  uint sliding_window;
  uint has_tree;
};

// Mirrored by the host's PagedPrefillGateParams (mlx_paged_dispatch.cpp).
struct PagedPrefillGateParams {
  uint has_gate;
  uint gate_row_stride;
};

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)
// Bit-exact match for MLX's `unary_ops.h::Sigmoid` on `bfloat16_t` (with
// `bf16_math.h`, where `abs`, `precise::exp`, `+`, `/`, and `-` each round
// back to `bfloat`).
inline bfloat paged_prefill_sigmoid_bf16(bfloat x) {
  const bfloat ax = bfloat(abs(float(x)));
  const bfloat ex = bfloat(precise::exp(float(ax)));
  const bfloat denom = bfloat(1.0f + float(ex));
  const bfloat y = bfloat(precise::divide(1.0f, float(denom)));
  return float(x) < 0.0f ? y : bfloat(1.0f - float(y));
}
#pragma clang fp reassociate(on)
#pragma clang fp contract(fast)

// Splash SPLASH_ATTENTION_TILE_PARTS: the fewest parts of the 8-row tile with
// at most 64 fused rows each.
constexpr uint paged_prefill_tile_parts(uint group) {
  return group <= 8u ? 1u : group <= 16u ? 2u : group <= 32u ? 4u : 8u;
}

template <uint HeadDim> constexpr float paged_prefill_scale() {
  static_assert(HeadDim == 128 || HeadDim == 256, "a score scale for each compiled head dimension");
  return HeadDim == 256 ? 0.0625f : 0.08838834764831845f;
}

// The score scale of a row of INT8 query codes, in the tile and in the
// decode kernels alike: the literal times the row scale, one product.
template <uint HeadDim> inline float paged_int8_score_scale(float row_scale) {
  return paged_prefill_scale<HeadDim>() * row_scale;
}

// Splash splash_prefill_attention_contract_valid; an invalid contract makes
// every tile inactive.
inline bool paged_prefill_contract_valid(constant PagedPrefillParams &params) {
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

// Splash SplashAttentionTile, plus the chunk row of its first row for the
// token-major output.
struct PagedPrefillTile {
  ulong offset;
  ulong first_slot;
  uint first_position;
  uint active_rows;
  uint first_row;
  uint splits;
  bool active;
};

template <uint Group, uint HeadDim>
inline PagedPrefillTile paged_prefill_tile(constant PagedPrefillParams &params,
                                           uint kv_head, uint tile) {
  const uint start = tile * PAGED_PREFILL_TILE_ROWS;
  if (!paged_prefill_contract_valid(params) || kv_head >= params.kv_heads ||
      start >= params.rows)
    return {};
  return {(ulong(kv_head) * params.chunk_stride + start) * Group * HeadDim,
          (ulong(tile) * params.kv_heads + kv_head) * params.split_count,
          params.committed_tokens + start,
          min(PAGED_PREFILL_TILE_ROWS, params.rows - start),
          start,
          params.split_count,
          true};
}

// Splash splash_attention_tile_part: part `part` of a tile run as Parts parts
// of 8 / Parts rows, each a tile of its own rows.
template <uint Group, uint Parts, uint HeadDim>
inline PagedPrefillTile paged_prefill_tile_part(PagedPrefillTile tile, uint part,
                                                uint slot_stride) {
  static_assert(Parts > 0 && PAGED_PREFILL_TILE_ROWS % Parts == 0, "parts of whole rows");
  constexpr uint Rows = PAGED_PREFILL_TILE_ROWS / Parts;
  const uint first = part * Rows;
  if (!tile.active || first >= tile.active_rows)
    return {};
  return {tile.offset + ulong(first) * Group * HeadDim,
          tile.first_slot * Parts + ulong(part) * slot_stride,
          tile.first_position + first,
          min(Rows, tile.active_rows - first),
          tile.first_row + first,
          tile.splits,
          true};
}

inline uint paged_prefill_pages(uint visible_tokens) {
  return (visible_tokens + PAGED_PREFILL_PAGE_TOKENS - 1) / PAGED_PREFILL_PAGE_TOKENS;
}

inline uint paged_prefill_pages_per_split(uint pages, uint splits) {
  return (pages + splits - 1) / splits;
}

// Active 32-token page range [first_page, last_page_excl) for a tile starting
// at `first_pos` with `visible_tokens` visible history tokens.
// When `sliding_window == 0`, `first_page == 0` (full causal history).
inline void paged_prefill_active_page_range(uint first_pos, uint visible_tokens,
                                            uint sliding_window,
                                            thread uint &first_page,
                                            thread uint &last_page_excl) {
  const uint tile_min_k =
      (sliding_window > 0u && first_pos + 1u > sliding_window)
          ? (first_pos + 1u - sliding_window)
          : 0u;
  first_page = tile_min_k / PAGED_PREFILL_PAGE_TOKENS;
  last_page_excl = paged_prefill_pages(visible_tokens);
}

// Splash int8_activations.h, the int8-activation rule:
// - x codes as q = clamp(rint(x * (127 / m)), -127, 127), ties to even, and
//   stands for q * s, s = m / 127, m the block's largest magnitude; both
//   quotients are correctly rounded (precise::divide), so a host reference
//   computes the same codes and scales bit for bit;
// - a block whose m is 2^-100 or less codes as zeros with scale 0;
// - a block holding an infinity or a NaN takes a NaN scale made from its
//   bits (fast math cannot fold it); its row's scores are NaN, as in bf16.
struct PagedInt8Block {
  float scale;
  float inverse;
};

inline PagedInt8Block paged_int8_activation_block(float largest) {
  const bool coded = largest > 0x1p-100f;
  return {coded ? precise::divide(largest, 127.0f) : 0.0f,
          coded ? precise::divide(127.0f, largest) : 0.0f};
}

inline int4 paged_int8_activation_code(float4 x, float inverse) {
  return int4(clamp(rint(x * inverse), -127.0f, 127.0f));
}

inline uint paged_int8_activation_bits(float value, bool finite) {
  return finite ? as_type<uint>(value) : 0x7fc00000u;
}

// A bf16 input is found non-finite by its exponent bits: fast math may fold
// isfinite() to true.
inline bool paged_int8_activation_not_finite(bfloat4 value) {
  return any((as_type<ushort4>(value) & ushort(0x7f80)) == ushort(0x7f80));
}

// INT8 codes as the tile stores them (char) and as the decode kernels read
// them (bf16; |q| <= 127 is exact).
template <typename Code> struct PagedInt8Codes;
template <> struct PagedInt8Codes<int8_t> {
  using Vec = char4;
  static Vec of(int4 code) { return char4(code); }
};
template <> struct PagedInt8Codes<bfloat> {
  using Vec = bfloat4;
  static Vec of(int4 code) { return bfloat4(float4(code)); }
};

// Splash splash_attention_query_codes for one lane: a fused query row (one
// row, one query head) is quantized by its four adjacent lanes, a quarter of
// its dimensions each; two xor shuffles give the row's largest magnitude and
// finiteness. Writes the quarter's codes and returns the row's scale (NaN
// for a row holding an infinity or a NaN).
template <uint HeadDim, typename Code>
inline float paged_int8_quantize_quarter(device const bfloat *row_quarter,
                                         device Code *codes_quarter) {
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  static_assert(LanesPerRow == 4, "two xor shuffles reduce a row's four lanes");
  constexpr uint Quarter = HeadDim / LanesPerRow;
  device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(row_quarter);
  float maximum = 0.0f;
  uint finite = 1;
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i) {
    const bfloat4 query = source[i];
    finite &= !paged_int8_activation_not_finite(query);
    const float4 value = abs(float4(query));
    maximum = max(maximum, max(max(value.x, value.y), max(value.z, value.w)));
  }
  maximum = max(maximum, simd_shuffle_xor(maximum, 1));
  maximum = max(maximum, simd_shuffle_xor(maximum, 2));
  finite &= simd_shuffle_xor(finite, 1);
  finite &= simd_shuffle_xor(finite, 2);
  const PagedInt8Block block = paged_int8_activation_block(maximum);
  using Codes = PagedInt8Codes<Code>;
  device typename Codes::Vec *target =
      reinterpret_cast<device typename Codes::Vec *>(codes_quarter);
#pragma unroll
  for (uint i = 0; i < Quarter / 4; ++i)
    target[i] = Codes::of(paged_int8_activation_code(float4(source[i]), block.inverse));
  return as_type<float>(paged_int8_activation_bits(block.scale, finite != 0));
}

// The tile's M fused query rows as INT8 codes with one scale per row: each
// of a row's four softmax lanes returns its own row's scale; lanes past
// 4 x M return 0.
template <uint M, uint HeadDim>
inline float paged_prefill_query_codes(device const bfloat *queries,
                                       device int8_t *codes, uint thread_index) {
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  constexpr uint Quarter = HeadDim / LanesPerRow;
  if (thread_index >= LanesPerRow * M)
    return 0.0f;
  const uint first = thread_index / LanesPerRow * HeadDim +
                     thread_index % LanesPerRow * Quarter;
  return paged_int8_quantize_quarter<HeadDim>(queries + first, codes + first);
}

// Splash splash_attention_page_softmax over one 32-token page: key-scaled
// scores (fp32, or the int32 products of INT8 queries) times score_scale.
// An INT8 lane's eight tokens lie in one pool block; a block past the tile's
// visible tokens is never looked up in the table, its lanes read the page's
// first block's scales and the select masks them. Under KeysTokenMajor, a page
// is one 32-token block and `key_scales` / `value_scales` already point to the
// page's 32 scales.
template <uint Group, uint Rows, uint HeadDim, bool Quantized, typename Score,
          bool KeysTokenMajor = false, bool Masked = true>
inline void paged_prefill_page_softmax(
    threadgroup const Score *scores, float score_scale,
    threadgroup bfloat *probabilities,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    device const int *table, device const float *key_scales,
    device const float *value_scales, device const uint2 *tree_rows,
    constant PagedPrefillParams &params,
    uint kv_head, uint token_start, uint visible_tokens, uint visible_blocks,
    uint first_active_block, uint committed_tokens, uint tile_first_row,
    uint active_rows, uint thread_index) {
  constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr uint FusedRows = Rows * Group;
  constexpr uint TokensPerLane = 8;
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  static_assert(N == LanesPerRow * TokensPerLane, "four lanes of eight tokens span one page");
  static_assert(LanesPerRow * FusedRows <= PAGED_PREFILL_THREADS,
                "one softmax lane per thread of the 256-thread tile");
  if (thread_index >= LanesPerRow * FusedRows)
    return;
  const uint fused_row = thread_index / LanesPerRow;
  const uint column = thread_index % LanesPerRow * TokensPerLane;
  const uint token = token_start + column;
  bool seen[TokensPerLane];
  if constexpr (Masked) {
    const uint query_row = min(fused_row / Group, active_rows - 1u);
    if (params.has_tree != 0u) {
      const uint global_row = tile_first_row + query_row;
      const uint2 trow = tree_rows[global_row];
      const uint ancestors_mask = trow.x;
      const uint depth = trow.y;
      const uint anchor = params.committed_tokens;
      const uint q_pos_end = anchor + depth + 1u;
      const uint row_lower =
          (params.sliding_window > 0u && q_pos_end > params.sliding_window)
              ? (q_pos_end - params.sliding_window)
              : 0u;
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j) {
        const uint k_pos = token + j;
        if (k_pos < anchor) {
          seen[j] = (k_pos >= row_lower);
        } else if (k_pos < visible_tokens) {
          const uint k_node = k_pos - anchor;
          bool ok = (k_node < 32u) && (((ancestors_mask >> k_node) & 1u) != 0u);
          if (ok && params.sliding_window > 0u && depth >= params.sliding_window) {
            ok = (anchor + tree_rows[k_node].y) >= row_lower;
          }
          seen[j] = ok;
        } else {
          seen[j] = false;
        }
      }
    } else {
      const uint causal_end = committed_tokens + query_row + 1u;
      const uint limit = min(visible_tokens, causal_end);
      const uint row_lower =
          (params.sliding_window > 0u && causal_end > params.sliding_window)
              ? (causal_end - params.sliding_window)
              : 0u;
#pragma unroll
      for (uint j = 0; j < TokensPerLane; ++j) {
        const uint k_pos = token + j;
        seen[j] = (k_pos >= row_lower) && (k_pos < limit);
      }
    }
  } else {
    (void)tree_rows;
    (void)tile_first_row;
  }
  device const float4 *key_scales4 = nullptr;
  device const float4 *value_scales4 = nullptr;
  if constexpr (KeysTokenMajor) {
    key_scales4 = reinterpret_cast<device const float4 *>(key_scales + column);
    value_scales4 = reinterpret_cast<device const float4 *>(value_scales + column);
  } else if constexpr (Quantized) {
    const uint block_size = params.block_size;
    uint logical = token / block_size;
    if constexpr (Masked) {
      if (logical < first_active_block || logical >= visible_blocks)
        logical = max(token_start / block_size, first_active_block);
    }
    const ulong slot =
        (ulong(uint(table[logical])) * params.kv_heads + kv_head) * block_size +
        token % block_size;
    key_scales4 = reinterpret_cast<device const float4 *>(key_scales + slot);
    value_scales4 = reinterpret_cast<device const float4 *>(value_scales + slot);
  }
  threadgroup const vec<Score, 4> *scores4 =
      reinterpret_cast<threadgroup const vec<Score, 4> *>(scores + fused_row * N + column);
  float score[TokensPerLane];
  {
    float4 low = float4(scores4[0]), high = float4(scores4[1]);
    if constexpr (Quantized) {
      low *= key_scales4[0];
      high *= key_scales4[1];
    }
    low *= score_scale;
    high *= score_scale;
    score[0] = low.x, score[1] = low.y, score[2] = low.z, score[3] = low.w;
    score[4] = high.x, score[5] = high.y, score[6] = high.z, score[7] = high.w;
  }
  float local_max = -INFINITY;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    if constexpr (Masked) {
      score[j] = seen[j] ? score[j] : -INFINITY;
    }
    local_max = max(local_max, score[j]);
  }
  local_max = max(local_max, simd_shuffle_xor(local_max, 1));
  local_max = max(local_max, simd_shuffle_xor(local_max, 2));
  const float previous_max = row_max[fused_row];
  const float next_max = max(previous_max, local_max);
  float probability[TokensPerLane];
  float local_sum = 0.0f;
#pragma unroll
  for (uint j = 0; j < TokensPerLane; ++j) {
    if constexpr (Masked) {
      probability[j] = seen[j] ? fast::exp(score[j] - next_max) : 0.0f;
    } else {
      probability[j] = fast::exp(score[j] - next_max);
    }
    local_sum += probability[j];
  }
  local_sum += simd_shuffle_xor(local_sum, 1);
  local_sum += simd_shuffle_xor(local_sum, 2);
  if (column == 0) {
    const float prev_sum = row_sum[fused_row];
    const float scale = next_max == -INFINITY || prev_sum == 0.0f ||
                            next_max == previous_max
                            ? 1.0f
                            : fast::exp(previous_max - next_max);
    previous_scale[fused_row] = scale;
    row_sum[fused_row] = prev_sum * scale + local_sum;
    row_max[fused_row] = next_max;
    if (scale != 1.0f)
      atomic_store_explicit(rescale, 1u, memory_order_relaxed);
  }
  float4 low, high;
  if constexpr (Masked) {
    // Masked tokens stay exactly zero whatever their stored value scale holds.
    float4 low_scales(1.0f), high_scales(1.0f);
    if constexpr (Quantized) {
      low_scales = value_scales4[0];
      high_scales = value_scales4[1];
    }
    low = float4(
        seen[0] ? probability[0] * low_scales.x : 0.0f,
        seen[1] ? probability[1] * low_scales.y : 0.0f,
        seen[2] ? probability[2] * low_scales.z : 0.0f,
        seen[3] ? probability[3] * low_scales.w : 0.0f);
    high = float4(
        seen[4] ? probability[4] * high_scales.x : 0.0f,
        seen[5] ? probability[5] * high_scales.y : 0.0f,
        seen[6] ? probability[6] * high_scales.z : 0.0f,
        seen[7] ? probability[7] * high_scales.w : 0.0f);
  } else {
    low = float4(probability[0], probability[1], probability[2], probability[3]);
    high = float4(probability[4], probability[5], probability[6], probability[7]);
    if constexpr (Quantized) {
      low *= value_scales4[0];
      high *= value_scales4[1];
    }
  }
  threadgroup bfloat4 *probabilities4 =
      reinterpret_cast<threadgroup bfloat4 *>(probabilities + fused_row * N + column);
  probabilities4[0] = bfloat4(low);
  probabilities4[1] = bfloat4(high);
}

// Splash splash_paged_attention_tile over the pool: one tile (or part) over
// its split's pages. Only the blocks holding the tile's visible tokens are
// looked up and read; the K stage of a page's unread block is zero and its
// half of PV is skipped (its probabilities are zero). Under KeysTokenMajor,
// a page is one 32-token pool block and K/V are read directly in place without
// threadgroup staging (`keys` is unused/null). With Int8Queries the query
// codes live in the threadgroup's own partials slot, which it writes only
// after its last page. When `splits == 1`, the split normalizes and writes
// BF16 directly to `output` (with optional fused `sigmoid(gate)`) and skips
// writing FP32 partials/statistics.
template <uint Group, uint Rows, uint HeadDim, typename CacheElement,
          bool Int8Queries, bool KeysTokenMajor = false>
inline void paged_prefill_page_loop(
    device bfloat *tile_queries, device const int *table,
    device CacheElement *key_pool, device CacheElement *value_pool,
    device const float *key_scales, device const float *value_scales,
    constant PagedPrefillParams &params, uint kv_head, uint committed_tokens,
    uint tile_first_row, uint active_rows, uint splits, uint split,
    device float *partials, device float *statistics, device bfloat *output,
    device const bfloat *gate, constant PagedPrefillGateParams &gate_params,
    device const uint2 *tree_rows,
    ulong slot, threadgroup float *scores,
    threadgroup bfloat *probabilities, threadgroup CacheElement *keys,
    threadgroup float *row_max, threadgroup float *row_sum,
    threadgroup float *previous_scale, threadgroup atomic_uint *rescale,
    uint thread_index) {
  constexpr ushort M = Rows * Group;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  constexpr ushort N = PAGED_PREFILL_PAGE_TOKENS;
  constexpr ushort Half = PAGED_PREFILL_HALF_TOKENS;
  constexpr ushort PvK = KeysTokenMajor ? N : Half;
  constexpr ushort D = HeadDim;
  constexpr uint X = 16 / sizeof(CacheElement);
  constexpr uint Chunks = D / X;
  static_assert(!KeysTokenMajor || Quantized, "KTM prefill requires INT8 cache");
  if constexpr (KeysTokenMajor) {
    // A page that is not one pool block would read another page's rows.
    if (params.block_size != N)
      return;
  }
  const uint block_size = params.block_size;
  const uint kv_heads = params.kv_heads;
  // In verify-tree mode (`has_tree != 0`), anchor SWA lower bound and `whole_end`
  // to `params.committed_tokens` (NOT `tile.first_position`), and span all tree
  // slots `[0, committed_tokens + params.rows)`, so Tile 1 (rows 8..15) attends
  // to committed KV tokens AND tree rows `0..15` with exact depth-based SWA.
  const bool in_tree = (params.has_tree != 0u);
  const uint window_pos = in_tree ? params.committed_tokens : committed_tokens;
  const uint visible_tokens =
      in_tree ? (params.committed_tokens + params.rows)
              : (committed_tokens + active_rows);
  const uint visible_blocks =
      KeysTokenMajor ? 0u : (visible_tokens + block_size - 1) / block_size;
  const uint tile_min_k =
      (params.sliding_window > 0u && window_pos + 1u > params.sliding_window)
          ? (window_pos + 1u - params.sliding_window)
          : 0u;
  const uint first_active_block = KeysTokenMajor ? 0u : (tile_min_k / block_size);
  uint first_page = 0u;
  uint last_page_excl = 0u;
  paged_prefill_active_page_range(window_pos, visible_tokens,
                                  params.sliding_window, first_page,
                                  last_page_excl);
  const uint active_pages =
      last_page_excl > first_page ? (last_page_excl - first_page) : 0u;
  const uint per_split =
      active_pages > 0u ? paged_prefill_pages_per_split(active_pages, splits) : 0u;
  const uint page_begin = first_page + split * per_split;
  if (active_pages == 0u || page_begin >= last_page_excl) {
    if (splits == 1u) {
      const uint query_heads = kv_heads * Group;
      const uint total_elems = active_rows * Group * HeadDim;
      for (uint idx = thread_index; idx < total_elems; idx += PAGED_PREFILL_THREADS) {
        const uint d = idx % HeadDim;
        const uint fused_r = idx / HeadDim;
        const uint row = tile_first_row + fused_r / Group;
        const uint q_head = kv_head * Group + fused_r % Group;
        output[(ulong(row) * query_heads + q_head) * HeadDim + d] = bfloat(0.0f);
      }
    }
    return;
  }
  const uint page_end = min(last_page_excl, page_begin + per_split);
  const uint whole_min_k =
      (params.sliding_window > 0u && visible_tokens > params.sliding_window)
          ? (visible_tokens - params.sliding_window)
          : 0u;
  const uint whole_begin = (whole_min_k + N - 1u) / N;
  const uint whole_end = window_pos / N;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  device QueryElement *queries;
  float score_scale = paged_prefill_scale<HeadDim>();
  if constexpr (Int8Queries) {
    queries = reinterpret_cast<device int8_t *>(partials + slot * M * D);
    score_scale = paged_int8_score_scale<HeadDim>(
        paged_prefill_query_codes<M, HeadDim>(tile_queries, queries, thread_index));
  } else {
    queries = tile_queries;
  }
  if (thread_index < M) {
    row_max[thread_index] = -INFINITY;
    row_sum[thread_index] = 0.0f;
  }
  // The query codes are device writes the whole threadgroup reads.
  threadgroup_barrier(Int8Queries ? mem_flags::mem_threadgroup | mem_flags::mem_device
                                  : mem_flags::mem_threadgroup);

  threadgroup Score *page_score_tile = reinterpret_cast<threadgroup Score *>(scores);
  auto qt = tensor(queries, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto st = tensor(page_score_tile, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto pt = tensor(probabilities, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto value_type = tensor(
      static_cast<device CacheElement *>(nullptr), dextents<int, 2>{PvK, D},
      array<int, 2>{1, KeysTokenMajor ? int(N) : int(block_size)});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto p0 = pt.template slice<PvK, M>(0, 0);
  auto v0 = value_type.template slice<PvK, D>(0, 0);
  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, D, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, D, PvK, false, true, true,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroups<8>> qk;
  matmul2d<pv_descriptor, execution_simdgroups<8>> pv;
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(p0), decltype(v0), float>();
  const bool running_full =
      uint(running.get_capacity()) * PAGED_PREFILL_THREADS == uint(M) * D;
#pragma unroll
  for (ushort index = 0; index < running.get_capacity(); ++index) {
    if (running_full || running.is_valid_element(index))
      running[index] = 0.0f;
  }

  for (uint page = page_begin; page < page_end; ++page) {
    const uint token_start = page * N;
    ulong ktm_first = 0;
    if constexpr (KeysTokenMajor) {
      ktm_first = (ulong(uint(table[page])) * kv_heads + kv_head) * N;
      auto kt = tensor(key_pool + ktm_first * D, dextents<int, 2>{D, N},
                       array<int, 2>{1, D});
      auto ks = kt.template slice<D, N>(0, 0);
      auto page_scores = qk.template get_destination_cooperative_tensor<
          decltype(q0), decltype(ks), Score>();
      qk.run(q0, ks, page_scores);
      page_scores.store(st.template slice<N, M>(0, 0));
    } else {
      const uint blocks_per_page = N / block_size;
      const uint vectors = Chunks * block_size;
      constexpr uint TotalVectors = Chunks * N;
      const uint block_shift = (block_size == 32u) ? 5u : 4u;
      const uint block_mask = block_size - 1u;
      const uint logical0 = page * blocks_per_page;
      const bool valid0 = logical0 >= first_active_block && logical0 < visible_blocks;
      device const uint4 *source0 = valid0
          ? reinterpret_cast<device const uint4 *>(
                key_pool + (ulong(uint(table[logical0])) * kv_heads + kv_head) * D * block_size)
          : nullptr;
      const uint logical1 = logical0 + 1u;
      const bool valid1 = (blocks_per_page > 1u) &&
                          logical1 >= first_active_block && logical1 < visible_blocks;
      device const uint4 *source1 = valid1
          ? reinterpret_cast<device const uint4 *>(
                key_pool + (ulong(uint(table[logical1])) * kv_heads + kv_head) * D * block_size)
          : nullptr;
      threadgroup uint4 *staged = reinterpret_cast<threadgroup uint4 *>(keys);
      // Stage the page's keys token-major: a block's (chunk, token) vectors are
      // contiguous in the pool, vector lv = chunk * block_size + token.
      // Unify across `blocks_per_page` so all 256 threads cooperatively stage
      // both 16-token blocks in one coalesced pass when `vectors == 128`
      // (INT8, D = 128, block_size = 16).
      for (uint v = thread_index; v < TotalVectors; v += PAGED_PREFILL_THREADS) {
        const uint j = (v >= vectors) ? 1u : 0u;
        const uint lv = v - j * vectors;
        const uint tok = j * block_size + (lv & block_mask);
        const uint chunk = lv >> block_shift;
        const bool valid = (j == 0u) ? valid0 : valid1;
        device const uint4 *src = (j == 0u) ? source0 : source1;
        staged[tok * Chunks + chunk] = valid ? src[lv] : uint4(0);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      auto kt = tensor(keys, dextents<int, 2>{D, N}, array<int, 2>{1, D});
      auto k0 = kt.template slice<D, N>(0, 0);
      auto page_scores = qk.template get_destination_cooperative_tensor<
          decltype(q0), decltype(k0), Score>();
      qk.run(q0, k0, page_scores);
      page_scores.store(st.template slice<N, M>(0, 0));
    }
    if (thread_index == 0)
      atomic_store_explicit(rescale, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (page >= whole_begin && page < whole_end) {
      paged_prefill_page_softmax<Group, Rows, HeadDim, Quantized, Score,
                                 KeysTokenMajor, false>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale,
          rescale, table,
          KeysTokenMajor ? (key_scales + ktm_first) : key_scales,
          KeysTokenMajor ? (value_scales + ktm_first) : value_scales,
          tree_rows, params, kv_head, token_start, visible_tokens,
          visible_blocks, first_active_block, committed_tokens, tile_first_row,
          active_rows, thread_index);
    } else {
      paged_prefill_page_softmax<Group, Rows, HeadDim, Quantized, Score,
                                 KeysTokenMajor, true>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale,
          rescale, table,
          KeysTokenMajor ? (key_scales + ktm_first) : key_scales,
          KeysTokenMajor ? (value_scales + ktm_first) : value_scales,
          tree_rows, params, kv_head, token_start, visible_tokens,
          visible_blocks, first_active_block, committed_tokens, tile_first_row,
          active_rows, thread_index);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(rescale, memory_order_relaxed)) {
#pragma unroll
      for (ushort index = 0; index < running.get_capacity(); ++index) {
        if (!running_full && !running.is_valid_element(index))
          continue;
        auto coordinates = running.get_multidimensional_index(index);
        running[index] *= previous_scale[coordinates[1]];
      }
    }
    if constexpr (KeysTokenMajor) {
      auto vt = tensor(value_pool + ktm_first * D, dextents<int, 2>{N, D},
                       array<int, 2>{1, int(N)});
      auto vs = vt.template slice<N, D>(0, 0);
      pv.run(p0, vs, running);
    } else {
      for (uint step = 0; step < N / Half; ++step) {
        const uint first = token_start + step * Half;
        const uint logical = first / block_size;
        if (logical < first_active_block || logical >= visible_blocks)
          continue;
        device CacheElement *values =
            value_pool + (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size +
            first % block_size;
        auto vt = tensor(values, dextents<int, 2>{Half, D}, array<int, 2>{1, int(block_size)});
        auto vs = vt.template slice<Half, D>(0, 0);
        auto ps = pt.template slice<Half, M>(step * Half, 0);
        pv.run(ps, vs, running);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (splits == 1u) {
    const uint query_heads = kv_heads * Group;
    const bool has_gate = gate_params.has_gate != 0u;
#pragma unroll
    for (ushort index = 0; index < running.get_capacity(); ++index) {
      if (!running_full && !running.is_valid_element(index))
        continue;
      auto coordinates = running.get_multidimensional_index(index);
      const uint d = uint(coordinates[0]);
      const uint fused_row = uint(coordinates[1]);
      const uint local_row = fused_row / Group;
      if (local_row >= active_rows)
        continue;
      const float denom = row_sum[fused_row];
      bfloat out_val = bfloat(denom > 0.0f ? running[index] / denom : 0.0f);
      const uint row = tile_first_row + local_row;
      const uint q_head = kv_head * Group + (fused_row % Group);
      if (has_gate) {
        const ulong gate_idx = ulong(row) * ulong(gate_params.gate_row_stride) +
                               ulong(q_head) * HeadDim + ulong(d);
        const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx]);
        out_val = bfloat(float(out_val) * float(g_sig));
      }
      output[(ulong(row) * query_heads + q_head) * HeadDim + d] = out_val;
    }
    return;
  }
  auto target = tensor(partials + slot * M * D, dextents<int, 2>{D, M},
                       array<int, 2>{1, D});
  running.store(target.slice<D, M>(0, 0));
  if (thread_index < M) {
    statistics[(slot * M + thread_index) * 2] = row_max[thread_index];
    statistics[(slot * M + thread_index) * 2 + 1] = row_sum[thread_index];
  }
}

// Splash splash_prefill_attention_split_phase: KV heads (and each one's
// tile parts) vary first, then query tiles, then history splits.
template <uint Group, uint HeadDim, typename CacheElement, bool Int8Queries,
          bool KeysTokenMajor = false>
inline void paged_prefill_split_phase(
    device bfloat *queries, device float *partials, device float *statistics,
    device const int *table, device CacheElement *key_pool,
    device CacheElement *value_pool, device const float *key_scales,
    device const float *value_scales, constant PagedPrefillParams &params,
    device bfloat *output, device const bfloat *gate,
    constant PagedPrefillGateParams &gate_params,
    device const uint2 *tree_rows,
    threadgroup float *scores, threadgroup bfloat *probabilities,
    threadgroup CacheElement *keys, threadgroup float *row_max,
    threadgroup float *row_sum, threadgroup float *previous_scale,
    threadgroup atomic_uint *rescale, uint3 group, uint thread_index) {
  constexpr uint Parts = paged_prefill_tile_parts(Group);
  const uint split = group.z;
  const uint kv_head = group.x / Parts;
  const PagedPrefillTile tile = paged_prefill_tile_part<Group, Parts, HeadDim>(
      paged_prefill_tile<Group, HeadDim>(params, kv_head, group.y), group.x % Parts,
      params.split_count);
  if (!tile.active || split >= tile.splits)
    return;
  paged_prefill_page_loop<Group, PAGED_PREFILL_TILE_ROWS / Parts, HeadDim, CacheElement,
                          Int8Queries, KeysTokenMajor>(
      queries + tile.offset, table, key_pool, value_pool, key_scales, value_scales,
      params, kv_head, tile.first_position, tile.first_row, tile.active_rows,
      tile.splits, split, partials, statistics, output, gate, gate_params,
      tree_rows, tile.first_slot + split, scores, probabilities, keys, row_max,
      row_sum, previous_scale, rescale, thread_index);
}

// Splash splash_attention_combine_splits: one fused row's first `written`
// splits in split order, a threadgroup of HeadDim threads.
template <uint Group, uint Rows, uint HeadDim>
inline void paged_prefill_combine_splits(
    device const float *partials, device const float *statistics,
    device bfloat *row_output, device const bfloat *row_gate, bool has_gate,
    uint active_rows, uint written, ulong head_slot, uint fused_row,
    uint thread_index, threadgroup float *weights,
    threadgroup float *group_values) {
  constexpr uint M = Rows * Group;
  constexpr uint D = HeadDim;
  static_assert(D >= PAGED_PREFILL_MAX_SPLITS, "a thread per split");
  if (fused_row / Group >= active_rows) {
    row_output[thread_index] = bfloat(0.0f);
    return;
  }
  const uint lane = thread_index % 32, sg = thread_index / 32;
  const ulong stat = ((head_slot + thread_index) * M + fused_row) * 2;
  const float sum_val = thread_index < written ? statistics[stat + 1] : 0.0f;
  const float maximum = thread_index < written ? statistics[stat] : -INFINITY;
  const float group_maximum = simd_max(maximum);
  if (lane == 0)
    group_values[sg] = group_maximum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_maximum = simd_max(lane < D / 32 ? group_values[lane] : -INFINITY);
  if (thread_index < written)
    weights[thread_index] =
        (sum_val == 0.0f) ? 0.0f : fast::exp(maximum - row_maximum);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float numerator = 0.0f, denominator = 0.0f;
  // Keep both accumulations in the original split order. A parallel sum of
  // the denominator changes speculative acceptance (Splash).
  for (uint split = 0; split < written; ++split) {
    const float weight = weights[split];
    const ulong slot = (head_slot + split) * M + fused_row;
    numerator += weight * partials[slot * D + thread_index];
    denominator += weight * statistics[slot * 2 + 1];
  }
  bfloat out_val = bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
  if (has_gate) {
    const bfloat g_sig = paged_prefill_sigmoid_bf16(row_gate[thread_index]);
    out_val = bfloat(float(out_val) * float(g_sig));
  }
  row_output[thread_index] = out_val;
}

// Splash splash_prefill_attention_reduce_phase + splash_attention_reduce_row:
// a threadgroup of HeadDim threads per fused row of a whole tile; the row
// finds its part and recomputes that part's split partition.
template <uint Group, uint HeadDim>
inline void paged_prefill_reduce_phase(
    device const float *partials, device const float *statistics,
    device bfloat *output, constant PagedPrefillParams &params,
    device const bfloat *gate, constant PagedPrefillGateParams &gate_params,
    uint3 group, uint thread_index, threadgroup float *weights,
    threadgroup float *group_values) {
  constexpr uint M = PAGED_PREFILL_TILE_ROWS * Group;
  constexpr uint Parts = paged_prefill_tile_parts(Group);
  constexpr uint PartRows = PAGED_PREFILL_TILE_ROWS / Parts;
  constexpr uint PartM = PartRows * Group;
  const uint fused_row = group.y;
  const PagedPrefillTile whole = paged_prefill_tile<Group, HeadDim>(params, group.x, group.z);
  if (!whole.active || fused_row >= M || thread_index >= HeadDim)
    return;
  const uint row = whole.first_row + fused_row / Group;
  if (row >= params.rows)
    return;
  const uint query_heads = params.kv_heads * Group;
  const uint q_head = group.x * Group + fused_row % Group;
  device bfloat *row_output =
      output + (ulong(row) * query_heads + q_head) * HeadDim;
  const bool has_gate = gate_params.has_gate != 0u;
  device const bfloat *row_gate =
      has_gate
          ? (gate + ulong(row) * ulong(gate_params.gate_row_stride) +
             ulong(q_head) * HeadDim)
          : nullptr;
  const PagedPrefillTile tile = paged_prefill_tile_part<Group, Parts, HeadDim>(
      whole, fused_row / PartM, params.split_count);
  if (!tile.active) {
    row_output[thread_index] = bfloat(0.0f);
    return;
  }
  uint first_page = 0u;
  uint last_page_excl = 0u;
  const bool in_tree = (params.has_tree != 0u);
  const uint window_pos = in_tree ? params.committed_tokens : tile.first_position;
  const uint visible_tokens =
      in_tree ? (params.committed_tokens + params.rows)
              : (tile.first_position + tile.active_rows);
  paged_prefill_active_page_range(window_pos, visible_tokens,
                                  params.sliding_window, first_page,
                                  last_page_excl);
  const uint active_pages =
      last_page_excl > first_page ? (last_page_excl - first_page) : 0u;
  if (active_pages == 0u) {
    row_output[thread_index] = bfloat(0.0f);
    return;
  }
  const uint per_split = paged_prefill_pages_per_split(active_pages, tile.splits);
  const uint written = (active_pages + per_split - 1u) / per_split;
  paged_prefill_combine_splits<Group, PartRows, HeadDim>(
      partials, statistics, row_output, row_gate, has_gate, tile.active_rows,
      written, tile.first_slot, fused_row % PartM, thread_index, weights,
      group_values);
}

#define PAGED_PREFILL_SPLIT(Name, Group, HeadDim, CacheElement, Int8Queries)    \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const int *table [[buffer(3)]],                                   \
      device CacheElement *key_pool [[buffer(4)]],                             \
      device CacheElement *value_pool [[buffer(5)]],                           \
      device const float *key_scales [[buffer(6)]],                            \
      device const float *value_scales [[buffer(7)]],                          \
      constant PagedPrefillParams &params [[buffer(8)]],                       \
      device bfloat *output [[buffer(9)]],                                     \
      device const bfloat *gate [[buffer(10)]],                                \
      constant PagedPrefillGateParams &gate_params [[buffer(11)]],             \
      device const uint2 *tree_rows [[buffer(12)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    constexpr uint M = Group * PAGED_PREFILL_TILE_ROWS /                       \
                       paged_prefill_tile_parts(Group);                        \
    constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;                              \
    alignas(16) threadgroup float scores[M * N];                               \
    alignas(16) threadgroup bfloat probabilities[M * N];                       \
    alignas(16) threadgroup CacheElement keys[N * HeadDim];                    \
    threadgroup float row_max[M];                                              \
    threadgroup float row_sum[M];                                              \
    threadgroup float previous_scale[M];                                       \
    threadgroup atomic_uint rescale;                                           \
    paged_prefill_split_phase<Group, HeadDim, CacheElement, Int8Queries>(      \
        queries, partials, statistics, table, key_pool, value_pool,            \
        key_scales, value_scales, params, output, gate, gate_params,           \
        tree_rows, scores, probabilities, keys, row_max, row_sum,              \
        previous_scale, &rescale, group, thread_index);                        \
  }

#define PAGED_PREFILL_REDUCE(Name, Group, HeadDim)                              \
  [[kernel, max_total_threads_per_threadgroup(HeadDim)]] void Name(            \
      device const float *partials [[buffer(0)]],                              \
      device const float *statistics [[buffer(1)]],                            \
      device bfloat *output [[buffer(2)]],                                     \
      constant PagedPrefillParams &params [[buffer(3)]],                       \
      device const bfloat *gate [[buffer(4)]],                                 \
      constant PagedPrefillGateParams &gate_params [[buffer(5)]],              \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    threadgroup float weights[PAGED_PREFILL_MAX_SPLITS];                       \
    threadgroup float group_values[HeadDim / 32];                              \
    paged_prefill_reduce_phase<Group, HeadDim>(                                \
        partials, statistics, output, params, gate, gate_params, group,        \
        thread_index, weights, group_values);                                  \
  }

#define PAGED_PREFILL_INSTANCES(Group, HeadDim)                                 \
  PAGED_PREFILL_SPLIT(paged_prefill_attention_q8_split_g##Group##_d##HeadDim,   \
                      Group, HeadDim, int8_t, false)                           \
  PAGED_PREFILL_SPLIT(paged_prefill_attention_q8q_split_g##Group##_d##HeadDim,  \
                      Group, HeadDim, int8_t, true)                            \
  PAGED_PREFILL_SPLIT(paged_prefill_attention_bf16_split_g##Group##_d##HeadDim, \
                      Group, HeadDim, bfloat, false)                           \
  PAGED_PREFILL_REDUCE(paged_prefill_attention_reduce_g##Group##_d##HeadDim,    \
                       Group, HeadDim)

PAGED_PREFILL_INSTANCES(4, 128)
PAGED_PREFILL_INSTANCES(4, 256)
PAGED_PREFILL_INSTANCES(6, 128)
PAGED_PREFILL_INSTANCES(6, 256)
PAGED_PREFILL_INSTANCES(8, 128)
PAGED_PREFILL_INSTANCES(8, 256)
PAGED_PREFILL_INSTANCES(16, 128)
PAGED_PREFILL_INSTANCES(16, 256)

// Mirrored by the host's PagedQueryCodesParams (mlx_paged_dispatch.h).
struct PagedQueryCodesParams {
  uint rows;
  uint query_heads;
  uint from;
  float scale;
};

// The decode kernels' INT8 queries, by the tile's own quantizer: queries
// [rows][query heads][D] bf16 at `positions` (each row's KV index). A row at
// or past `from` writes its codes as bf16 integers and, per query head, the
// tile's score scale (1/sqrt(D) literal x the row scale); a row below keeps
// its queries and the caller's `scale`. One fused row per four threads.
template <uint HeadDim>
inline void paged_query_codes_lane(device const bfloat *queries,
                                   device const int *positions,
                                   device bfloat *codes, device float *score_scales,
                                   constant PagedQueryCodesParams &params,
                                   uint thread_index) {
  constexpr uint LanesPerRow = PAGED_PREFILL_LANES_PER_ROW;
  constexpr uint Quarter = HeadDim / LanesPerRow;
  const uint fused = thread_index / LanesPerRow;
  if (fused >= params.rows * params.query_heads)
    return;
  const uint lane = thread_index % LanesPerRow;
  const uint first = fused * HeadDim + lane * Quarter;
  if (uint(positions[fused / params.query_heads]) < params.from) {
    device const bfloat4 *source = reinterpret_cast<device const bfloat4 *>(queries + first);
    device bfloat4 *target = reinterpret_cast<device bfloat4 *>(codes + first);
    for (uint i = 0; i < Quarter / 4; ++i)
      target[i] = source[i];
    if (lane == 0)
      score_scales[fused] = params.scale;
    return;
  }
  const float score_scale = paged_int8_score_scale<HeadDim>(
      paged_int8_quantize_quarter<HeadDim>(queries + first, codes + first));
  if (lane == 0)
    score_scales[fused] = score_scale;
}

#define PAGED_QUERY_CODES(HeadDim)                                              \
  [[kernel, max_total_threads_per_threadgroup(256)]] void                      \
      paged_prefill_attention_query_codes_d##HeadDim(                          \
          device const bfloat *queries [[buffer(0)]],                          \
          device const int *positions [[buffer(1)]],                           \
          device bfloat *codes [[buffer(2)]],                                  \
          device float *score_scales [[buffer(3)]],                            \
          constant PagedQueryCodesParams &params [[buffer(4)]],                \
          uint thread_index [[thread_position_in_grid]]) {                     \
    paged_query_codes_lane<HeadDim>(queries, positions, codes, score_scales,   \
                                    params, thread_index);                     \
  }

PAGED_QUERY_CODES(128)
PAGED_QUERY_CODES(256)

// Keys-token-major split kernels: no threadgroup `keys[]` allocation because
// K and V are read directly in place from the 32-token pool page.
#define PAGED_PREFILL_KTM_SPLIT(Name, Group, HeadDim, Int8Queries)             \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const int *table [[buffer(3)]],                                   \
      device int8_t *key_pool [[buffer(4)]],                                   \
      device int8_t *value_pool [[buffer(5)]],                                 \
      device const float *key_scales [[buffer(6)]],                            \
      device const float *value_scales [[buffer(7)]],                          \
      constant PagedPrefillParams &params [[buffer(8)]],                       \
      device bfloat *output [[buffer(9)]],                                     \
      device const bfloat *gate [[buffer(10)]],                                \
      constant PagedPrefillGateParams &gate_params [[buffer(11)]],             \
      device const uint2 *tree_rows [[buffer(12)]],                            \
      uint3 group [[threadgroup_position_in_grid]],                            \
      uint thread_index [[thread_index_in_threadgroup]]) {                     \
    constexpr uint M = Group * PAGED_PREFILL_TILE_ROWS /                       \
                       paged_prefill_tile_parts(Group);                        \
    constexpr uint N = PAGED_PREFILL_PAGE_TOKENS;                              \
    alignas(16) threadgroup float scores[M * N];                               \
    alignas(16) threadgroup bfloat probabilities[M * N];                       \
    threadgroup float row_max[M];                                              \
    threadgroup float row_sum[M];                                              \
    threadgroup float previous_scale[M];                                       \
    threadgroup atomic_uint rescale;                                           \
    paged_prefill_split_phase<Group, HeadDim, int8_t, Int8Queries, true>(      \
        queries, partials, statistics, table, key_pool, value_pool,            \
        key_scales, value_scales, params, output, gate, gate_params,           \
        tree_rows, scores, probabilities,                                      \
        static_cast<threadgroup int8_t *>(nullptr), row_max, row_sum,          \
        previous_scale, &rescale, group, thread_index);                        \
  }

PAGED_PREFILL_KTM_SPLIT(paged_prefill_attention_q8_split_g6_d256_ktm, 6, 256, false)
PAGED_PREFILL_KTM_SPLIT(paged_prefill_attention_q8q_split_g6_d256_ktm, 6, 256, true)

// Explicit ABI marker exported in paged_attn.metallib once PagedPrefillParams
// carries the 36-byte `sliding_window` field and all split/reduce kernels
// honor it. Host dispatch probes for this symbol before admitting
// `sliding_window > 0` so a stale metallib cannot silently ignore the window.
[[kernel]] void paged_prefill_attention_swa_abi_v1(
    device uint *marker [[buffer(0)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid == 0u) {
    marker[0] = 1u;
  }
}

// =============================================================================
// Qwen3.5 Fused QK-Norm + Partial RoPE + Q Staging + Paged KV Write (D = 256)
// =============================================================================
// Distinct kernel prefix `qwen35_qkv_prep_*` (outside `paged_prefill_attention_`).
// Mirrored by host `Qwen35QkvPrepParams` (64 bytes).
struct Qwen35QkvPrepParams {
  uint num_tokens;
  uint chunk_stride;
  uint num_q_heads;
  uint num_kv_heads;
  uint block_size;
  uint rope_dims;
  int rope_offset;
  float eps;
  float log2_base;
  float rope_scale;
  uint q_row_stride;
  uint q_head_stride;
  uint k_row_stride;
  uint k_head_stride;
  uint v_row_stride;
  uint v_head_stride;
};

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// RMSNorm + partial NeoX half-split RoPE for one 256-dim BF16 vector (256 threads).
// Mirrors MLX `fast::rms_norm` + `fast::rope(traditional=false)` rounding normed
// values to BF16 before rotation.
inline bfloat qwen35_qkv_prep_rmsnorm_rope_d256(
    float x_f,
    bfloat w_d,
    uint t,
    uint d,
    uint simd_lane,
    uint simd_group,
    constant Qwen35QkvPrepParams &params,
    threadgroup float *tg_reduce,
    threadgroup float *tg_inv_rms,
    threadgroup bfloat *normed) {
  float acc = simd_sum(x_f * x_f);
  if (simd_lane == 0u) {
    tg_reduce[simd_group] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const float partial = simd_lane < 8u ? tg_reduce[simd_lane] : 0.0f;
    const float sum = simd_sum(partial);
    if (simd_lane == 0u) {
      *tg_inv_rms = precise::rsqrt(sum * (1.0f / 256.0f) + params.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bfloat normed_d = w_d * bfloat(x_f * (*tg_inv_rms));
  normed[d] = normed_d;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (params.rope_dims > 0u && d < params.rope_dims) {
    const uint half_rot = params.rope_dims >> 1u;
    const uint p = d < half_rot ? d : d - half_rot;
    const float dd = precise::divide(float(p), float(half_rot));
    const float inv_freq = precise::exp2(-dd * params.log2_base);
    const float L = params.rope_scale * float(int(t) + params.rope_offset);
    const float theta = L * inv_freq;
    const float costheta = fast::cos(theta);
    const float sintheta = fast::sin(theta);
    const float x1 = float(normed[p]);
    const float x2 = float(normed[p + half_rot]);
    const float r = d < half_rot ? (x1 * costheta - x2 * sintheta)
                                 : (x1 * sintheta + x2 * costheta);
    return bfloat(r);
  }
  return normed_d;
}

// Per-row symmetric INT8 quantization bit-identical to `kv_int8_store.metal`
// (`-fno-fast-math`, `precise::divide`, 8-simdgroup max reduction).
inline int8_t qwen35_qkv_prep_quantize_int8_d256(
    float val_f,
    uint simd_lane,
    uint simd_group,
    threadgroup float *tg_reduce,
    thread float &out_scale) {
  const float local_maximum = simd_max(abs(val_f));
  if (simd_lane == 0u) {
    tg_reduce[simd_group] = local_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    for (uint offset = 4u; offset != 0u; offset >>= 1u) {
      if (simd_lane < offset) {
        tg_reduce[simd_lane] = max(tg_reduce[simd_lane], tg_reduce[simd_lane + offset]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = tg_reduce[0];
  out_scale = maximum == 0.0f ? 0.0f : precise::divide(maximum, 127.0f);
  const int quantized =
      maximum == 0.0f
          ? 0
          : clamp(int(precise::rint(precise::divide(val_f * 127.0f, maximum))), -127, 127);
  return int8_t(quantized);
}

template <uint KvMode>
inline void qwen35_qkv_prep_impl(
    device const bfloat *q_raw,
    device const bfloat *k_raw,
    device const bfloat *v_raw,
    device const bfloat *wq,
    device const bfloat *wk,
    device const int64_t *slot_mapping,
    device bfloat *q_staged,
    device conditional_t<(KvMode == 0u || KvMode == 3u), int8_t, bfloat> *k_pool,
    device conditional_t<(KvMode == 0u || KvMode == 3u), int8_t, bfloat> *v_pool,
    device float *k_scale,
    device float *v_scale,
    constant Qwen35QkvPrepParams &params,
    threadgroup float *tg_reduce,
    threadgroup float *tg_inv_rms,
    threadgroup bfloat *normed,
    uint group_id,
    uint d,
    uint simd_lane,
    uint simd_group) {
  constexpr uint D = 256u;
  constexpr bool IsInt8 = (KvMode == 0u || KvMode == 3u);

  const uint q_groups = params.chunk_stride * params.num_q_heads;
  const uint kv_groups = params.num_tokens * params.num_kv_heads;

  if (group_id < q_groups) {
    const uint t = group_id % params.chunk_stride;
    const uint q_head = group_id / params.chunk_stride;
    const uint group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head = q_head / group;
    const uint g_in_kv = q_head % group;
    const ulong dst = ((ulong(kv_head) * ulong(params.chunk_stride) + ulong(t)) *
                           ulong(group) +
                       ulong(g_in_kv)) *
                          ulong(D) +
                      ulong(d);
    if (t >= params.num_tokens) {
      q_staged[dst] = bfloat(0.0f);
      return;
    }
    const ulong src = ulong(t) * ulong(params.q_row_stride) +
                      ulong(q_head) * ulong(params.q_head_stride) + ulong(d);
    const bfloat q_rot = qwen35_qkv_prep_rmsnorm_rope_d256(
        float(q_raw[src]), wq[d], t, d, simd_lane, simd_group, params, tg_reduce,
        tg_inv_rms, normed);
    q_staged[dst] = q_rot;
    return;
  }

  const uint kv_id = group_id - q_groups;
  const bool is_value = kv_id >= kv_groups;
  const uint row = is_value ? (kv_id - kv_groups) : kv_id;
  if (row >= kv_groups) {
    return;
  }
  const uint t = row % params.num_tokens;
  const uint kv_head = row / params.num_tokens;
  const int64_t slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }
  const ulong block = ulong(slot / int64_t(params.block_size));
  const ulong page_token = ulong(slot % int64_t(params.block_size));
  const ulong block_head = block * ulong(params.num_kv_heads) + ulong(kv_head);
  const ulong scale_index = block_head * ulong(params.block_size) + page_token;

  if (!is_value) {
    const ulong src = ulong(t) * ulong(params.k_row_stride) +
                      ulong(kv_head) * ulong(params.k_head_stride) + ulong(d);
    const bfloat k_rot = qwen35_qkv_prep_rmsnorm_rope_d256(
        float(k_raw[src]), wk[d], t, d, simd_lane, simd_group, params, tg_reduce,
        tg_inv_rms, normed);
    if constexpr (KvMode == 0u) {
      // INT8-KTM layout: [num_blocks, num_kv_heads, block_size, 256]
      float scale = 0.0f;
      const int8_t q_code = qwen35_qkv_prep_quantize_int8_d256(
          float(k_rot), simd_lane, simd_group, tg_reduce, scale);
      k_pool[scale_index * ulong(D) + ulong(d)] = q_code;
      if (d == 0u) {
        k_scale[scale_index] = scale;
      }
    } else if constexpr (KvMode == 3u) {
      // INT8 vLLM layout: [num_blocks, num_kv_heads, 256/16, block_size, 16]
      // Matches `reshape_and_cache_int8_kv_bfloat16_t_hd256` bit-for-bit.
      constexpr uint X = 16u;
      constexpr uint Chunks = D / X;
      float scale = 0.0f;
      const int8_t q_code = qwen35_qkv_prep_quantize_int8_d256(
          float(k_rot), simd_lane, simd_group, tg_reduce, scale);
      const ulong dst =
          ((block_head * ulong(Chunks) + ulong(d / X)) * ulong(params.block_size) +
           page_token) *
              ulong(X) +
          ulong(d % X);
      k_pool[dst] = q_code;
      if (d == 0u) {
        k_scale[scale_index] = scale;
      }
    } else {
      // BF16 vLLM layout: [num_blocks, num_kv_heads, 256/8, block_size, 8]
      constexpr uint X = 8u;
      constexpr uint Chunks = D / X;
      const ulong dst =
          ((block_head * ulong(Chunks) + ulong(d / X)) * ulong(params.block_size) +
           page_token) *
              ulong(X) +
          ulong(d % X);
      k_pool[dst] = k_rot;
    }
  } else {
    const ulong src = ulong(t) * ulong(params.v_row_stride) +
                      ulong(kv_head) * ulong(params.v_head_stride) + ulong(d);
    const bfloat v_val = v_raw[src];
    const ulong v_dst =
        (block_head * ulong(D) + ulong(d)) * ulong(params.block_size) + page_token;
    if constexpr (IsInt8) {
      float scale = 0.0f;
      const int8_t q_code = qwen35_qkv_prep_quantize_int8_d256(
          float(v_val), simd_lane, simd_group, tg_reduce, scale);
      v_pool[v_dst] = q_code;
      if (d == 0u) {
        v_scale[scale_index] = scale;
      }
    } else {
      v_pool[v_dst] = v_val;
    }
  }
}

#pragma clang fp reassociate(on)
#pragma clang fp contract(fast)

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen35_qkv_prep_int8_ktm_d256(
    device const bfloat *q_raw [[buffer(0)]],
    device const bfloat *k_raw [[buffer(1)]],
    device const bfloat *v_raw [[buffer(2)]],
    device const bfloat *wq [[buffer(3)]],
    device const bfloat *wk [[buffer(4)]],
    device const int64_t *slot_mapping [[buffer(5)]],
    device bfloat *q_staged [[buffer(6)]],
    device int8_t *k_pool [[buffer(7)]],
    device int8_t *v_pool [[buffer(8)]],
    device float *k_scale [[buffer(9)]],
    device float *v_scale [[buffer(10)]],
    constant Qwen35QkvPrepParams &params [[buffer(11)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_reduce[8];
  threadgroup float tg_inv_rms;
  threadgroup bfloat normed[256];
  qwen35_qkv_prep_impl<0u>(
      q_raw, k_raw, v_raw, wq, wk, slot_mapping, q_staged, k_pool, v_pool,
      k_scale, v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d,
      simd_lane, simd_group);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen35_qkv_prep_bf16_vllm_d256(
    device const bfloat *q_raw [[buffer(0)]],
    device const bfloat *k_raw [[buffer(1)]],
    device const bfloat *v_raw [[buffer(2)]],
    device const bfloat *wq [[buffer(3)]],
    device const bfloat *wk [[buffer(4)]],
    device const int64_t *slot_mapping [[buffer(5)]],
    device bfloat *q_staged [[buffer(6)]],
    device bfloat *k_pool [[buffer(7)]],
    device bfloat *v_pool [[buffer(8)]],
    device float *k_scale [[buffer(9)]],
    device float *v_scale [[buffer(10)]],
    constant Qwen35QkvPrepParams &params [[buffer(11)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_reduce[8];
  threadgroup float tg_inv_rms;
  threadgroup bfloat normed[256];
  qwen35_qkv_prep_impl<1u>(
      q_raw, k_raw, v_raw, wq, wk, slot_mapping, q_staged, k_pool, v_pool,
      k_scale, v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d,
      simd_lane, simd_group);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void qwen35_qkv_prep_int8_vllm_d256(
    device const bfloat *q_raw [[buffer(0)]],
    device const bfloat *k_raw [[buffer(1)]],
    device const bfloat *v_raw [[buffer(2)]],
    device const bfloat *wq [[buffer(3)]],
    device const bfloat *wk [[buffer(4)]],
    device const int64_t *slot_mapping [[buffer(5)]],
    device bfloat *q_staged [[buffer(6)]],
    device int8_t *k_pool [[buffer(7)]],
    device int8_t *v_pool [[buffer(8)]],
    device float *k_scale [[buffer(9)]],
    device float *v_scale [[buffer(10)]],
    constant Qwen35QkvPrepParams &params [[buffer(11)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_reduce[8];
  threadgroup float tg_inv_rms;
  threadgroup bfloat normed[256];
  qwen35_qkv_prep_impl<3u>(
      q_raw, k_raw, v_raw, wq, wk, slot_mapping, q_staged, k_pool, v_pool,
      k_scale, v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d,
      simd_lane, simd_group);
}

// =============================================================================
// Muse-Glimmer 1.5 Fused QK-Norm + Optional RoPE + Q Staging + Paged KV Write (D = 128)
// =============================================================================
// Distinct kernel prefix `muse_qkv_prep_*` (outside `paged_prefill_attention_`).
// Mirrored by host `MuseQkvPrepParams` (48 bytes).
struct MuseQkvPrepParams {
  uint num_tokens;
  uint chunk_stride;
  uint row_stride;
  uint num_q_heads;
  uint num_kv_heads;
  uint block_size;
  float q_scale;
  float eps;
  uint rope_dims;
  float log2_base;
  float rope_scale;
  uint traditional_rope;
};

#pragma clang fp reassociate(off)
#pragma clang fp contract(off)

// Weightless RMSNorm (with optional scalar `scale_bf16`, e.g. 3.87 for Q, 1.0 for K)
// + optional traditional interleaved OR NeoX half-split RoPE at per-row `offsets[t]`
// for one 128-dim BF16 head (128 threads = 4 simdgroups).
inline bfloat muse_qkv_prep_rmsnorm_rope_d128(
    float x_f,
    bfloat scale_bf16,
    device const int *offsets,
    uint t,
    uint d,
    uint simd_lane,
    uint simd_group,
    constant MuseQkvPrepParams &params,
    threadgroup float *tg_reduce,
    threadgroup float *tg_inv_rms,
    threadgroup bfloat *normed) {
  float acc = simd_sum(x_f * x_f);
  if (simd_lane == 0u) {
    tg_reduce[simd_group] = acc;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    const float partial = simd_lane < 4u ? tg_reduce[simd_lane] : 0.0f;
    const float sum = simd_sum(partial);
    if (simd_lane == 0u) {
      *tg_inv_rms = precise::rsqrt(sum * (1.0f / 128.0f) + params.eps);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const bfloat normed_d = scale_bf16 * bfloat(x_f * (*tg_inv_rms));

  if (params.rope_dims == 0u) {
    return normed_d;
  }

  const uint half_rot = params.rope_dims >> 1u;
  if (params.traditional_rope != 0u) {
    // Interleaved pairs (2*p, 2*p + 1) sit in adjacent lanes of the same simdgroup.
    const float partner = simd_shuffle_xor(float(normed_d), 1);
    if (d < params.rope_dims) {
      const uint p = d >> 1u;
      const float dd = precise::divide(float(p), float(half_rot));
      const float inv_freq = precise::exp2(-dd * params.log2_base);
      const float L = params.rope_scale * float(offsets[t]);
      const float theta = L * inv_freq;
      const float costheta = fast::cos(theta);
      const float sintheta = fast::sin(theta);
      const bool even = (d & 1u) == 0u;
      const float x1 = even ? float(normed_d) : partner;
      const float x2 = even ? partner : float(normed_d);
      const float r = even ? (x1 * costheta - x2 * sintheta)
                           : (x1 * sintheta + x2 * costheta);
      return bfloat(r);
    }
    return normed_d;
  }

  normed[d] = normed_d;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (d < params.rope_dims) {
    const uint p = d < half_rot ? d : d - half_rot;
    const float dd = precise::divide(float(p), float(half_rot));
    const float inv_freq = precise::exp2(-dd * params.log2_base);
    const float L = params.rope_scale * float(offsets[t]);
    const float theta = L * inv_freq;
    const float costheta = fast::cos(theta);
    const float sintheta = fast::sin(theta);
    const float x1 = float(normed[p]);
    const float x2 = float(normed[p + half_rot]);
    const float r = d < half_rot ? (x1 * costheta - x2 * sintheta)
                                 : (x1 * sintheta + x2 * costheta);
    return bfloat(r);
  }
  return normed_d;
}

// Per-row symmetric INT8 quantization bit-identical to `kv_int8_store.metal`
// (`-fno-fast-math`, `precise::divide`, `precise::rint`, 4-simdgroup max tree).
inline int8_t muse_qkv_prep_quantize_int8_d128(
    float val_f,
    uint simd_lane,
    uint simd_group,
    threadgroup float *tg_reduce,
    thread float &out_scale) {
  const float local_maximum = simd_max(abs(val_f));
  if (simd_lane == 0u) {
    tg_reduce[simd_group] = local_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (simd_group == 0u) {
    for (uint offset = 2u; offset != 0u; offset >>= 1u) {
      if (simd_lane < offset) {
        tg_reduce[simd_lane] = max(tg_reduce[simd_lane], tg_reduce[simd_lane + offset]);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float maximum = tg_reduce[0];
  out_scale = maximum == 0.0f ? 0.0f : precise::divide(maximum, 127.0f);
  const int quantized =
      maximum == 0.0f
          ? 0
          : clamp(int(precise::rint(precise::divide(val_f * 127.0f, maximum))), -127, 127);
  return int8_t(quantized);
}

template <bool IsInt8Vllm>
inline void muse_qkv_prep_impl(
    device const bfloat *qkv_gate,
    device const int *offsets,
    device const int64_t *slot_mapping,
    device bfloat *q_staged,
    device conditional_t<IsInt8Vllm, int8_t, bfloat> *k_pool,
    device conditional_t<IsInt8Vllm, int8_t, bfloat> *v_pool,
    device float *k_scale,
    device float *v_scale,
    constant MuseQkvPrepParams &params,
    threadgroup float *tg_reduce,
    threadgroup float *tg_inv_rms,
    threadgroup bfloat *normed,
    uint group_id,
    uint d,
    uint simd_lane,
    uint simd_group) {
  constexpr uint D = 128u;
  const uint q_groups = params.chunk_stride * params.num_q_heads;
  const uint kv_groups = params.num_tokens * params.num_kv_heads;
  const ulong q_dim = ulong(params.num_q_heads) * ulong(D);
  const ulong kv_dim = ulong(params.num_kv_heads) * ulong(D);

  if (group_id < q_groups) {
    const uint t = group_id % params.chunk_stride;
    const uint q_head = group_id / params.chunk_stride;
    const uint group = params.num_q_heads / params.num_kv_heads;
    const uint kv_head = q_head / group;
    const uint g_in_kv = q_head % group;
    const ulong dst = ((ulong(kv_head) * ulong(params.chunk_stride) + ulong(t)) *
                           ulong(group) +
                       ulong(g_in_kv)) *
                          ulong(D) +
                      ulong(d);
    if (t >= params.num_tokens) {
      q_staged[dst] = bfloat(0.0f);
      return;
    }
    const ulong src = ulong(t) * ulong(params.row_stride) +
                      ulong(q_head) * ulong(D) + ulong(d);
    const bfloat q_rot = muse_qkv_prep_rmsnorm_rope_d128(
        float(qkv_gate[src]), bfloat(params.q_scale), offsets, t, d, simd_lane,
        simd_group, params, tg_reduce, tg_inv_rms, normed);
    q_staged[dst] = q_rot;
    return;
  }

  const uint kv_id = group_id - q_groups;
  const bool is_value = kv_id >= kv_groups;
  const uint row = is_value ? (kv_id - kv_groups) : kv_id;
  if (row >= kv_groups) {
    return;
  }
  const uint t = row % params.num_tokens;
  const uint kv_head = row / params.num_tokens;
  const int64_t slot = slot_mapping[t];
  if (slot < 0) {
    return;
  }
  const ulong block = ulong(slot / int64_t(params.block_size));
  const ulong page_token = ulong(slot % int64_t(params.block_size));
  const ulong block_head = block * ulong(params.num_kv_heads) + ulong(kv_head);
  const ulong scale_index = block_head * ulong(params.block_size) + page_token;

  if (!is_value) {
    const ulong src = ulong(t) * ulong(params.row_stride) + q_dim +
                      ulong(kv_head) * ulong(D) + ulong(d);
    const bfloat k_rot = muse_qkv_prep_rmsnorm_rope_d128(
        float(qkv_gate[src]), bfloat(1.0f), offsets, t, d, simd_lane, simd_group,
        params, tg_reduce, tg_inv_rms, normed);
    if constexpr (IsInt8Vllm) {
      // INT8 vLLM layout: [num_blocks, num_kv_heads, 128/16, block_size, 16]
      constexpr uint X = 16u;
      constexpr uint Chunks = D / X;
      float scale = 0.0f;
      const int8_t q_code = muse_qkv_prep_quantize_int8_d128(
          float(k_rot), simd_lane, simd_group, tg_reduce, scale);
      const ulong dst =
          ((block_head * ulong(Chunks) + ulong(d / X)) * ulong(params.block_size) +
           page_token) *
              ulong(X) +
          ulong(d % X);
      k_pool[dst] = q_code;
      if (d == 0u) {
        k_scale[scale_index] = scale;
      }
    } else {
      // BF16 vLLM layout: [num_blocks, num_kv_heads, 128/8, block_size, 8]
      constexpr uint X = 8u;
      constexpr uint Chunks = D / X;
      const ulong dst =
          ((block_head * ulong(Chunks) + ulong(d / X)) * ulong(params.block_size) +
           page_token) *
              ulong(X) +
          ulong(d % X);
      k_pool[dst] = k_rot;
    }
  } else {
    const ulong src = ulong(t) * ulong(params.row_stride) + q_dim + kv_dim +
                      ulong(kv_head) * ulong(D) + ulong(d);
    const bfloat v_val = qkv_gate[src];
    const ulong v_dst =
        (block_head * ulong(D) + ulong(d)) * ulong(params.block_size) + page_token;
    if constexpr (IsInt8Vllm) {
      float scale = 0.0f;
      const int8_t q_code = muse_qkv_prep_quantize_int8_d128(
          float(v_val), simd_lane, simd_group, tg_reduce, scale);
      v_pool[v_dst] = q_code;
      if (d == 0u) {
        v_scale[scale_index] = scale;
      }
    } else {
      v_pool[v_dst] = v_val;
    }
  }
}

#pragma clang fp reassociate(on)
#pragma clang fp contract(fast)

[[kernel, max_total_threads_per_threadgroup(128)]] void muse_qkv_prep_bf16_vllm_d128(
    device const bfloat *qkv_gate [[buffer(0)]],
    device const int *offsets [[buffer(1)]],
    device const int64_t *slot_mapping [[buffer(2)]],
    device bfloat *q_staged [[buffer(3)]],
    device bfloat *k_pool [[buffer(4)]],
    device bfloat *v_pool [[buffer(5)]],
    device float *k_scale [[buffer(6)]],
    device float *v_scale [[buffer(7)]],
    constant MuseQkvPrepParams &params [[buffer(8)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_reduce[4];
  threadgroup float tg_inv_rms;
  threadgroup bfloat normed[128];
  muse_qkv_prep_impl<false>(
      qkv_gate, offsets, slot_mapping, q_staged, k_pool, v_pool, k_scale,
      v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d, simd_lane,
      simd_group);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void muse_qkv_prep_int8_vllm_d128(
    device const bfloat *qkv_gate [[buffer(0)]],
    device const int *offsets [[buffer(1)]],
    device const int64_t *slot_mapping [[buffer(2)]],
    device bfloat *q_staged [[buffer(3)]],
    device int8_t *k_pool [[buffer(4)]],
    device int8_t *v_pool [[buffer(5)]],
    device float *k_scale [[buffer(6)]],
    device float *v_scale [[buffer(7)]],
    constant MuseQkvPrepParams &params [[buffer(8)]],
    uint group_id [[threadgroup_position_in_grid]],
    uint d [[thread_position_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tg_reduce[4];
  threadgroup float tg_inv_rms;
  threadgroup bfloat normed[128];
  muse_qkv_prep_impl<true>(
      qkv_gate, offsets, slot_mapping, q_staged, k_pool, v_pool, k_scale,
      v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d, simd_lane,
      simd_group);
}

// =============================================================================
// Splash 1.9.1 Chunk Attention Prefill Tile (G = 16, D = 128, vLLM block_size = 16)
// =============================================================================
// Distinct kernel prefix `muse_chunk_attention_*` (outside `paged_prefill_attention_`).
// Apple10+ (MatmulLaneQuads): 4 simdgroups (128 threads), 32 fused rows (2 tokens x
// 16 heads), 4 32-token pages per step (1 page = 2 vLLM blocks per simdgroup),
// per-SG K slice staging overlaid with weights[4][32*32] (~9.2 KiB TG mem, 0.5
// threadgroup barriers per page), lazy base-2 FP16-weight softmax, KV-head-major
// 1D grid, multi-pass (4 MiB) + split-K, fused `paged_prefill_sigmoid_bf16(gate)`,
// and sliding_window support.
// Mirrored by host `MuseChunkAttnParams` (56 bytes).
struct MuseChunkAttnParams {
  uint committed_tokens;
  uint rows;
  uint chunk_stride;
  uint table_entries;
  uint split_count;
  uint kv_heads;
  uint sliding_window;
  uint pass;
  uint passes;
  uint pass_pages;
  uint has_gate;
  uint gate_row_stride;
  uint q_tail_float_offset;
  uint _pad0;
};

constant constexpr float MuseChunkLog2E = 1.44269504088896f;
constant constexpr float MuseChunkHead = 4.0f;
constant constexpr float MuseChunkMostWeight = 0x1p15f;
constant constexpr float MuseChunkLeastValueScale = 0x1p-40f;
constant constexpr float MuseChunkNegHuge = -1e38f;
constant constexpr float MuseChunkNegHugeThresh = -1e37f;

// Splash MatmulLaneQuads (Apple10+): matmul2d(32, 32, K, execution_simdgroup).
struct MuseChunkMatmulQuads {
  static constexpr constant ushort Run = 4, Stride = 16;
  static ushort2 at(ushort lane) {
    return ushort2(((lane >> 3) & 1) * 8 + (lane & 1) * 4,
                   ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3));
  }
  static constexpr ushort element(ushort r, ushort run, ushort runs) {
    return r / 2 * (8 * runs) + run * 8 + r % 2 * 4;
  }
};

inline float muse_chunk_row_sum(float v) {
  v += simd_shuffle_xor(v, 1);
  return v + simd_shuffle_xor(v, 8);
}

inline float muse_chunk_row_max(float v) {
  v = max(v, simd_shuffle_xor(v, 1));
  return max(v, simd_shuffle_xor(v, 8));
}

// ~9.2 KiB threadgroup scratch: `weights` (8 KiB = 4 * 2048 B) is overlaid
// per-simdgroup with the K slice staging buffer (BF16: 32x32x2 = 2048 B;
// INT8: 32x64x1 = 2048 B) during Phase 1 (QK) with zero cross-SG barriers.
// For INT8 PV (`q8q`), each SG writes 32x32 int8 weights into [0..1024) of
// its 2048 B slot and its 32 per-row float scales into [1024..1152).
struct MuseChunkScratch {
  static constexpr constant uint Simdgroups = 4u, Pages = 4u, M = 32u, N = 32u;
  alignas(16) half weights[Pages * M * N];
  float reference[M];
  float sums[M];
  float rescale[M];
  float scales[M];
  float reduced[Simdgroups * M];
  atomic_uint raised[1];
};

template <class Running>
__attribute__((always_inline)) inline void muse_chunk_raise(
    threadgroup MuseChunkScratch &scratch,
    thread Running &running,
    ushort thread_index) {
  constexpr ushort M = 32u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < M) {
    const float before = scratch.reference[thread_index];
    float largest = before;
    const uint raised_bits =
        atomic_load_explicit(&scratch.raised[0], memory_order_relaxed);
    if ((raised_bits >> thread_index) & 1u) {
#pragma unroll
      for (ushort g = 0; g < MuseChunkScratch::Simdgroups; ++g) {
        largest = max(largest, scratch.reduced[g * M + thread_index]);
      }
    }
    const float prev_sum = scratch.sums[thread_index];
    const float rescale =
        (largest == before)
            ? 1.0f
            : (prev_sum == 0.0f ? 0.0f : fast::exp2(before - largest));
    scratch.reference[thread_index] = largest;
    scratch.rescale[thread_index] = rescale;
    scratch.sums[thread_index] = prev_sum * rescale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.raised[0], 0u, memory_order_relaxed);
  }
#pragma unroll
  for (ushort e = 0; e < M; ++e) {
    running[e] *= scratch.rescale[running.get_multidimensional_index(e)[1]];
  }
}

template <class Scratch>
__attribute__((always_inline)) inline void muse_chunk_raise_quads(
    threadgroup Scratch &scratch,
    thread float (&running)[32],
    ushort thread_index,
    ushort y) {
  using Lanes = MuseChunkMatmulQuads;
  constexpr ushort M = 32u;
  constexpr ushort OwnRows = M / 8u;
  constexpr ushort Runs = 2u;
  constexpr ushort Run = Lanes::Run;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < M) {
    const float before = scratch.reference[thread_index];
    float largest = before;
    const uint raised_bits =
        atomic_load_explicit(&scratch.raised[0], memory_order_relaxed);
    if ((raised_bits >> thread_index) & 1u) {
#pragma unroll
      for (ushort g = 0; g < MuseChunkScratch::Simdgroups; ++g) {
        largest = max(largest, scratch.reduced[g * M + thread_index]);
      }
    }
    const float prev_sum = scratch.sums[thread_index];
    const float rescale =
        (largest == before)
            ? 1.0f
            : (prev_sum == 0.0f ? 0.0f : fast::exp2(before - largest));
    scratch.reference[thread_index] = largest;
    scratch.rescale[thread_index] = rescale;
    scratch.sums[thread_index] = prev_sum * rescale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.raised[0], 0u, memory_order_relaxed);
  }
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const float scale = scratch.rescale[y + 8u * r];
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const ushort base = Lanes::element(r, j, Runs);
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        running[base + i] *= scale;
      }
    }
  }
}

template <typename CacheElement, bool Int8Queries>
inline void muse_chunk_attention_impl(
    device bfloat *queries,
    device float *partials,
    device float *statistics,
    device const int *table,
    device CacheElement *key_pool,
    device CacheElement *value_pool,
    device const float *key_scales,
    device const float *value_scales,
    device bfloat *output,
    device const bfloat *gate,
    constant MuseChunkAttnParams &params,
    threadgroup MuseChunkScratch &scratch,
    uint group_id,
    ushort lane,
    ushort simd_group) {
  using Lanes = MuseChunkMatmulQuads;
  constexpr ushort Group = 16u;
  constexpr ushort D = 128u;
  constexpr ushort M = 32u;
  constexpr ushort N = 32u;
  constexpr ushort BlockSize = 16u;
  constexpr ushort Pages = 4u;
  constexpr ushort Run = Lanes::Run;
  constexpr ushort Stride = Lanes::Stride;
  constexpr ushort Runs = N / Stride;
  constexpr ushort OwnRows = M / 8u;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  constexpr ushort X = 16u / sizeof(CacheElement);
  // BF16: Slice = 32 (4 slices, 32*32*2 = 2048 B/SG);
  // INT8: Slice = 64 (2 slices, 32*64*1 = 2048 B/SG).
  constexpr ushort Slice = Quantized ? 64u : 32u;
  constexpr ushort SliceChunks = Slice / X; // 4 uint4 vectors per token for both BF16 & INT8
  static_assert(SliceChunks == 4u && N * Slice * sizeof(CacheElement) == M * N * sizeof(half),
                "per-SG K slice fits exactly inside one weights[sg] plane");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  using Few = vec<float, Run>;

  const uint kv_heads = params.kv_heads;
  const uint total_fused = params.rows * Group;
  const uint parts = (total_fused + M - 1u) / M;
  const uint split = group_id / (parts * kv_heads);
  const uint place = group_id % (parts * kv_heads);
  const uint kv_head = place / parts;
  const uint part = place % parts;
  if (kv_head >= kv_heads || part >= parts || split >= params.split_count) {
    return;
  }

  const uint part_first = part * M;
  const uint part_active = min(uint(M), total_fused - part_first);
  const uint first_pos = params.committed_tokens + part_first / Group;
  const uint last_pos = params.committed_tokens + (part_first + part_active - 1u) / Group;
  const uint visible_tokens = last_pos + 1u;
  const uint visible_blocks = (visible_tokens + BlockSize - 1u) / BlockSize;
  const uint part_min_k =
      (params.sliding_window > 0u && first_pos + 1u > params.sliding_window)
          ? (first_pos + 1u - params.sliding_window)
          : 0u;
  const uint first_active_block = part_min_k / BlockSize;
  const uint full_page_begin = part_min_k / N;
  const uint full_page_end = paged_prefill_pages(visible_tokens);

  const uint pass_begin = params.pass * params.pass_pages;
  const uint pass_end =
      (params.pass + 1u < params.passes) ? (pass_begin + params.pass_pages) : full_page_end;
  if (params.pass >= params.passes || pass_begin >= full_page_end) {
    return;
  }
  const bool resumes = full_page_begin < pass_begin;
  const bool pauses = full_page_end > pass_end;
  const uint eff_begin = max(full_page_begin, pass_begin);
  const uint eff_end = min(full_page_end, pass_end);
  if (eff_begin >= eff_end) {
    return;
  }
  const uint active_pages = eff_end - eff_begin;
  const uint pages_per_split = paged_prefill_pages_per_split(active_pages, params.split_count);
  const uint page_begin = eff_begin + split * pages_per_split;
  if (page_begin >= eff_end) {
    return;
  }
  const uint page_end = min(page_begin + pages_per_split, eff_end);
  const bool writes_rows = (params.split_count == 1u) && !pauses;

  const ulong tg_slot =
      (ulong(kv_head) * ulong(parts) + ulong(part)) * ulong(params.split_count) + ulong(split);
  device float *state = partials + tg_slot * M * D;
  device float2 *state_statistics = reinterpret_cast<device float2 *>(statistics) + tg_slot * M;

  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x;
  const ushort y = at.y;
  const ushort thread_index = simd_group * 32u + lane;

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, BlockSize, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;

  auto pv_w_dummy = tensor(static_cast<threadgroup half *>(nullptr),
                           extents<int, BlockSize, M>(), array<int, 2>{1, N});
  auto pv_v_dummy = tensor(static_cast<device CacheElement *>(nullptr),
                           extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(pv_w_dummy), decltype(pv_v_dummy), float>();

#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    Few value(0.0f);
    if (resumes) {
      value = *reinterpret_cast<device const Few *>(
          state + index[1] * D + simd_group * 32u + index[0]);
    }
#pragma unroll
    for (ushort i = 0; i < Run; ++i) {
      running[e + i] = value[i];
    }
  }
  if (Int8Queries && resumes) {
    threadgroup_barrier(mem_flags::mem_device);
  }

  device bfloat *part_queries =
      queries + (ulong(kv_head) * ulong(params.chunk_stride) * Group + ulong(part_first)) * D;
  constexpr float ScoreScale = paged_prefill_scale<D>() * MuseChunkLog2E;
  device QueryElement *scored;
  if constexpr (Int8Queries) {
    scored = reinterpret_cast<device int8_t *>(state);
    for (ushort row = simd_group; row < M; row += Pages) {
      device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
      if (row < part_active) {
        device const bfloat4 *source =
            reinterpret_cast<device const bfloat4 *>(part_queries + row * D);
        const bfloat4 query = source[lane];
        const float4 val = abs(float4(query));
        const float largest = max(max(val.x, val.y), max(val.z, val.w));
        const bool finite = !paged_int8_activation_not_finite(query);
        const PagedInt8Block blk = paged_int8_activation_block(simd_max(largest));
        codes[lane] = char4(paged_int8_activation_code(float4(query), blk.inverse));
        const float scale = as_type<float>(paged_int8_activation_bits(blk.scale, simd_all(finite)));
        if (lane == 0u) {
          scratch.scales[row] = ScoreScale * scale;
        }
      } else {
        codes[lane] = char4(0);
        if (lane == 0u) {
          scratch.scales[row] = 0.0f;
        }
      }
    }
  } else {
    scored = part_queries;
    if (thread_index < M) {
      scratch.scales[thread_index] = thread_index < part_active ? ScoreScale : 0.0f;
    }
  }
  if (thread_index < M) {
    const float2 resumed =
        resumes ? state_statistics[thread_index] : float2(MuseChunkNegHuge, 0.0f);
    scratch.reference[thread_index] = resumed.x;
    scratch.sums[thread_index] = resumed.y;
  }
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.raised[0], resumes ? 0u : ~0u, memory_order_relaxed);
  }
  threadgroup_barrier(Int8Queries ? (mem_flags::mem_threadgroup | mem_flags::mem_device)
                                  : mem_flags::mem_threadgroup);

  const uint whole_min_k =
      (params.sliding_window > 0u && visible_tokens > params.sliding_window)
          ? (visible_tokens - params.sliding_window)
          : 0u;
  const uint whole_begin = (whole_min_k + N - 1u) / N;
  const uint whole_end = first_pos / N;

  const auto position = [&](ushort row) __attribute__((always_inline)) {
    return params.committed_tokens + (part_first + min(uint(row), part_active - 1u)) / Group;
  };

  auto qk_q_dummy = tensor(static_cast<device QueryElement *>(nullptr),
                           extents<int, Slice, M>(), array<int, 2>{1, D});
  auto qk_k_dummy = tensor(static_cast<threadgroup CacheElement *>(nullptr),
                           extents<int, Slice, N>(), array<int, 2>{1, Slice});
  threadgroup CacheElement *sg_keys =
      reinterpret_cast<threadgroup CacheElement *>(scratch.weights + simd_group * M * N);
  threadgroup uint4 *sg_keys_u4 = reinterpret_cast<threadgroup uint4 *>(sg_keys);

  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    const uint b0 = page * 2u;
    const uint b1 = b0 + 1u;
    const bool has_b0 = held && (!General || (b0 >= first_active_block && b0 < visible_blocks));
    const bool has_b1 = held && (!General || (b1 >= first_active_block && b1 < visible_blocks));

    ulong base_k0 = 0u, base_k1 = 0u;
    device const float *ks0 = nullptr;
    device const float *ks1 = nullptr;
    device const float *vs0 = nullptr;
    device const float *vs1 = nullptr;
    if (has_b0) {
      const ulong bh0 = ulong(uint(table[b0])) * kv_heads + kv_head;
      base_k0 = bh0 * D * BlockSize;
      if constexpr (Quantized) {
        ks0 = key_scales + bh0 * BlockSize;
        vs0 = value_scales + bh0 * BlockSize;
      }
    }
    if (has_b1) {
      const ulong bh1 = ulong(uint(table[b1])) * kv_heads + kv_head;
      base_k1 = bh1 * D * BlockSize;
      if constexpr (Quantized) {
        ks1 = key_scales + bh1 * BlockSize;
        vs1 = value_scales + bh1 * BlockSize;
      }
    }

    auto scores = qk.template get_destination_cooperative_tensor<
        decltype(qk_q_dummy), decltype(qk_k_dummy), Score>();
    if (held) {
#pragma unroll
      for (ushort e = 0; e < M; ++e) {
        scores[e] = Score(0);
      }
      device const uint4 *src0 = reinterpret_cast<device const uint4 *>(key_pool + base_k0);
      device const uint4 *src1 = reinterpret_cast<device const uint4 *>(key_pool + base_k1);
#pragma unroll
      for (ushort offset = 0; offset < D; offset += Slice) {
        const uint chunk_base = offset / X;
        // 128 uint4 vectors (2 blocks x 4 chunks x 16 tokens) / 32 lanes = 4 loads/lane.
        // Lanes 0..15 read b0 chunks 0..3; lanes 16..31 read b1 chunks 0..3.
        const bool is_b1 = (lane >= 16u);
        const uint tok_in_blk = lane & 15u;
        const uint dst_tok = is_b1 ? (16u + tok_in_blk) : tok_in_blk;
        const bool blk_valid = is_b1 ? has_b1 : has_b0;
        device const uint4 *blk_src = is_b1 ? src1 : src0;
#pragma unroll
        for (ushort c = 0; c < SliceChunks; ++c) {
          sg_keys_u4[dst_tok * SliceChunks + c] =
              blk_valid ? blk_src[(chunk_base + c) * BlockSize + tok_in_blk] : uint4(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto q_slice = tensor(scored + offset, extents<int, Slice, M>(), array<int, 2>{1, D});
        auto k_slice = tensor(sg_keys, extents<int, Slice, N>(), array<int, 2>{1, Slice});
        qk.run(q_slice, k_slice, scores);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const auto key_scale_run = [&](ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized) {
        if (j == 0u) {
          return has_b0 ? *reinterpret_cast<device const Few *>(ks0 + x) : Few(0.0f);
        }
        return has_b1 ? *reinterpret_cast<device const Few *>(ks1 + x) : Few(0.0f);
      } else {
        return Few(1.0f);
      }
    };
    const auto val_scale_run = [&](ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized) {
        if (j == 0u) {
          return has_b0 ? *reinterpret_cast<device const Few *>(vs0 + x) : Few(0.0f);
        }
        return has_b1 ? *reinterpret_cast<device const Few *>(vs1 + x) : Few(0.0f);
      } else {
        return Few(1.0f);
      }
    };
    const auto scaled = [&](ushort row, ushort r, ushort j, Few kscales, Few offset)
        __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
      }
      return fma(raw, kscales * scratch.scales[row], offset);
    };
    const auto seen = [&](ushort row, ushort j) __attribute__((always_inline)) {
      const uint last = position(row);
      const uint start =
          (params.sliding_window > 0u && last + 1u > params.sliding_window)
              ? (last + 1u - params.sliding_window)
              : 0u;
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint tok = page * N + x + Stride * j + i;
        result[i] = (tok >= start) && (tok <= last);
      }
      return result;
    };

    if constexpr (General) {
      if (raise) {
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          float largest = MuseChunkNegHuge;
          if (held) {
#pragma unroll
            for (ushort j = 0; j < Runs; ++j) {
              const Few vscales = max(val_scale_run(j), Few(MuseChunkLeastValueScale));
              const Few kscales = key_scale_run(j);
              const Few s_val = scaled(row, r, j, kscales, log2(vscales));
              const vec<bool, Run> vis = seen(row, j);
#pragma unroll
              for (ushort i = 0; i < Run; ++i) {
                if (vis[i]) {
                  largest = max(largest, s_val[i]);
                }
              }
            }
          }
          largest = muse_chunk_row_max(largest);
          if (x == 0u) {
            scratch.reduced[simd_group * M + row] =
                (largest > MuseChunkNegHugeThresh) ? (largest - MuseChunkHead) : MuseChunkNegHuge;
          }
        }
        muse_chunk_raise(scratch, running, thread_index);
      }
    }

    float added[OwnRows];
    float largest_scale[General ? OwnRows : 1];
    bool need_raise[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[General ? r : 0] = Quantized ? 0.0f : 1.0f;
      need_raise[r] = false;
    }
    if (held) {
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const Few kscales = key_scale_run(j);
        const Few vscales = val_scale_run(j);
        if constexpr (Quantized && !General) {
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            largest_scale[0] = max(largest_scale[0], vscales[i]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          const float ref = scratch.reference[row];
          const bool ref_unset = (ref <= MuseChunkNegHugeThresh);
          Few diff = ref_unset ? Few(0.0f) : scaled(row, r, j, kscales, Few(-ref));
          if constexpr (General) {
            const vec<bool, Run> vis = seen(row, j);
            bool any_vis = false;
            bool any_big = false;
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              if (vis[i]) {
                any_vis = true;
                if (diff[i] > 80.0f) {
                  any_big = true;
                  diff[i] = 80.0f;
                }
              }
            }
            if (!raise && (any_big || (any_vis && ref_unset))) {
              need_raise[r] = true;
            }
            Few weight = ref_unset ? Few(0.0f) : select(Few(0.0f), fast::exp2(diff), vis);
            vec<half, Run> weighted = as_type<vec<half, Run>>(
                select(vec<ushort, Run>(0),
                       as_type<vec<ushort, Run>>(vec<half, Run>(weight * vscales)), vis));
            if constexpr (Quantized) {
#pragma unroll
              for (ushort i = 0; i < Run; ++i) {
                largest_scale[r] = max(largest_scale[r], vis[i] ? vscales[i] : 0.0f);
              }
            }
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              added[r] += weight[i];
            }
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
          } else {
            bool any_big = false;
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              if (diff[i] > 80.0f) {
                any_big = true;
                diff[i] = 80.0f;
              }
            }
            if (!raise && (any_big || ref_unset)) {
              need_raise[r] = true;
            }
            const Few weight = ref_unset ? Few(0.0f) : fast::exp2(diff);
            const vec<half, Run> weighted = vec<half, Run>(weight * vscales);
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              added[r] += weight[i];
            }
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
          }
        }
      }
      if (!raise) {
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          const float eff_scale = max(largest_scale[General ? r : 0], MuseChunkLeastValueScale);
          if (row < part_active &&
              (need_raise[r] || added[r] * eff_scale >= MuseChunkMostWeight)) {
            atomic_fetch_or_explicit(&scratch.raised[0], 1u << row, memory_order_relaxed);
          }
        }
      }
    }

#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const float sum = muse_chunk_row_sum(added[r]);
      if (x == 0u) {
        scratch.reduced[simd_group * M + y + 8u * r] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised[0], memory_order_relaxed) != 0u) {
      return false;
    }
    if (thread_index < M) {
      float sum = scratch.sums[thread_index];
#pragma unroll
      for (ushort g = 0; g < Pages; ++g) {
        sum += scratch.reduced[g * M + thread_index];
      }
      scratch.sums[thread_index] = sum;
    }

#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      const uint cur_page = first + p;
      if (General && cur_page >= page_end) {
        break;
      }
      const uint pb0 = cur_page * 2u;
      const uint pb1 = pb0 + 1u;
      if (!General || (pb0 >= first_active_block && pb0 < visible_blocks)) {
        const ulong v_base0 = (ulong(uint(table[pb0])) * kv_heads + kv_head) * D * BlockSize;
        auto w0 = tensor(scratch.weights + p * M * N, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v0 = tensor(value_pool + v_base0 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        pv.run(w0, v0, running);
      }
      if (!General || (pb1 >= first_active_block && pb1 < visible_blocks)) {
        const ulong v_base1 = (ulong(uint(table[pb1])) * kv_heads + kv_head) * D * BlockSize;
        auto w1 = tensor(scratch.weights + p * M * N + BlockSize, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v1 = tensor(value_pool + v_base1 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        pv.run(w1, v1, running);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const uint plain_begin = max(whole_begin, page_begin);
  const uint plain_end = min(whole_end, page_end);
  bool raise = !resumes;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    raise = !(plain ? step(first, false, false_type()) : step(first, raise, true_type()));
    if (!raise) {
      first += Pages;
    }
  }

  if (Int8Queries) {
    threadgroup_barrier(mem_flags::mem_device);
  }
  if (thread_index < M) {
    const float sum = scratch.sums[thread_index];
    const float ref = scratch.reference[thread_index];
    if (pauses) {
      state_statistics[thread_index] = float2(ref, sum);
    } else if (writes_rows) {
      scratch.rescale[thread_index] = sum;
    } else {
      const float maximum =
          (sum > 0.0f && ref > MuseChunkNegHugeThresh) ? (ref / MuseChunkLog2E) : MuseChunkNegHuge;
      state_statistics[thread_index] = float2(maximum, sum);
    }
  }
  if (!writes_rows) {
#pragma unroll
    for (ushort e = 0; e < M; e += Run) {
      const auto index = running.get_multidimensional_index(e);
      Few value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        value[i] = running[e + i];
      }
      *reinterpret_cast<device Few *>(
          state + index[1] * D + simd_group * 32u + index[0]) = value;
    }
    return;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint query_heads = kv_heads * Group;
  const bool has_gate = (params.has_gate != 0u);
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    const uint row = index[1];
    if (row >= part_active) {
      continue;
    }
    const uint fused = part_first + row;
    const uint token_row = fused / Group;
    const uint q_head = kv_head * Group + (fused % Group);
    const uint col = simd_group * 32u + index[0];
    const float denom = scratch.rescale[row];
    vec<bfloat, Run> value;
#pragma unroll
    for (ushort i = 0; i < Run; ++i) {
      value[i] = bfloat(denom > 0.0f ? running[e + i] / denom : 0.0f);
    }
    if (has_gate) {
      const ulong gate_idx = ulong(token_row) * ulong(params.gate_row_stride) +
                             ulong(q_head) * D + ulong(col);
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx + i]);
        value[i] = bfloat(float(value[i]) * float(g_sig));
      }
    }
    *reinterpret_cast<device vec<bfloat, Run> *>(
        output + (ulong(token_row) * query_heads + q_head) * D + col) = value;
  }
}

// ~5.5 KiB threadgroup scratch for `muse_chunk_attention_q8q_g16_d128`:
// halving `weights` from 8 KiB (FP16) to 4 KiB (INT8, 4 x 1024 B) overlaid
// with K slices of width `Slice = 32` (32x32x1 = 1024 B/SG) and overlaying
// `p_scales` onto `rescale` brings TG memory to 5,648 B (5 TGs/core = 20 SGs/core
// on 32 KiB TG SRAM vs 3 TGs/core at 9.2 KiB).
struct MuseChunkQ8qScratch {
  static constexpr constant uint Simdgroups = 4u, Pages = 4u, M = 32u, N = 32u;
  alignas(16) int8_t weights[Pages * M * N];
  float reference[M];
  float sums[M];
  float rescale[M];
  float scales[M];
  float reduced[Simdgroups * M];
  float max_w[Simdgroups * M];
  atomic_uint raised[1];
};

// Dedicated Apple10 INT8-NAX QK + INT8-NAX PV chunk attention kernel
// (`muse_chunk_attention_q8q_g16_d128`): both QxK^T (`int8 x int8 -> int32`,
// K=32) and PxV (`int8 x int8 -> int32`, K=16 direct device V via NAX matrix
// load engine) run on the 131 TFLOPS Apple10 INT8 NAX pipe with 5.5 KiB TG
// scratch.
inline void muse_chunk_attention_q8q_impl(
    device bfloat *queries,
    device float *partials,
    device float *statistics,
    device const int *table,
    device int8_t *key_pool,
    device int8_t *value_pool,
    device const float *key_scales,
    device const float *value_scales,
    device bfloat *output,
    device const bfloat *gate,
    constant MuseChunkAttnParams &params,
    threadgroup MuseChunkQ8qScratch &scratch,
    uint group_id,
    ushort lane,
    ushort simd_group) {
  using Lanes = MuseChunkMatmulQuads;
  constexpr ushort Group = 16u;
  constexpr ushort D = 128u;
  constexpr ushort M = 32u;
  constexpr ushort N = 32u;
  constexpr ushort BlockSize = 16u;
  constexpr ushort Pages = 4u;
  constexpr ushort Run = Lanes::Run;
  constexpr ushort Stride = Lanes::Stride;
  constexpr ushort Runs = N / Stride;
  constexpr ushort OwnRows = M / 8u;
  constexpr ushort X = 16u;
  constexpr ushort Slice = 32u;
  constexpr ushort SliceChunks = Slice / X;
  using Few = vec<float, Run>;

  const uint kv_heads = params.kv_heads;
  const uint total_fused = params.rows * Group;
  const uint parts = (total_fused + M - 1u) / M;
  const uint split = group_id / (parts * kv_heads);
  const uint place = group_id % (parts * kv_heads);
  const uint kv_head = place / parts;
  const uint part = place % parts;
  if (kv_head >= kv_heads || part >= parts || split >= params.split_count) {
    return;
  }

  const uint part_first = part * M;
  const uint part_active = min(uint(M), total_fused - part_first);
  const uint first_pos = params.committed_tokens + part_first / Group;
  const uint last_pos = params.committed_tokens + (part_first + part_active - 1u) / Group;
  const uint visible_tokens = last_pos + 1u;
  const uint visible_blocks = (visible_tokens + BlockSize - 1u) / BlockSize;
  const uint part_min_k =
      (params.sliding_window > 0u && first_pos + 1u > params.sliding_window)
          ? (first_pos + 1u - params.sliding_window)
          : 0u;
  const uint first_active_block = part_min_k / BlockSize;
  const uint full_page_begin = part_min_k / N;
  const uint full_page_end = paged_prefill_pages(visible_tokens);

  const uint pass_begin = params.pass * params.pass_pages;
  const uint pass_end =
      (params.pass + 1u < params.passes) ? (pass_begin + params.pass_pages) : full_page_end;
  if (params.pass >= params.passes || pass_begin >= full_page_end) {
    return;
  }
  const bool resumes = full_page_begin < pass_begin;
  const bool pauses = full_page_end > pass_end;
  const uint eff_begin = max(full_page_begin, pass_begin);
  const uint eff_end = min(full_page_end, pass_end);
  if (eff_begin >= eff_end) {
    return;
  }
  const uint active_pages = eff_end - eff_begin;
  const uint pages_per_split = paged_prefill_pages_per_split(active_pages, params.split_count);
  const uint page_begin = eff_begin + split * pages_per_split;
  if (page_begin >= eff_end) {
    return;
  }
  const uint page_end = min(page_begin + pages_per_split, eff_end);
  const bool writes_rows = (params.split_count == 1u) && !pauses;

  const ulong tg_slot =
      (ulong(kv_head) * ulong(parts) + ulong(part)) * ulong(params.split_count) + ulong(split);
  device float *state = partials + tg_slot * M * D;
  device float2 *state_statistics = reinterpret_cast<device float2 *>(statistics) + tg_slot * M;

  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x;
  const ushort y = at.y;
  const ushort thread_index = simd_group * 32u + lane;

  constexpr auto qk_set_descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto qk_acc_descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_i8_set_descriptor =
      matmul2d_descriptor(M, 32, BlockSize, false, true, false,
                          matmul2d_descriptor::mode::multiply);
  constexpr auto pv_i8_acc_descriptor =
      matmul2d_descriptor(M, 32, BlockSize, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_set_descriptor, execution_simdgroup> qk_set;
  matmul2d<qk_acc_descriptor, execution_simdgroup> qk_acc;
  matmul2d<pv_i8_set_descriptor, execution_simdgroup> pv_i8_set;
  matmul2d<pv_i8_acc_descriptor, execution_simdgroup> pv_i8_acc;

  float running_f[M];
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const ushort row = y + 8u * r;
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const ushort col = simd_group * 32u + x + Stride * j;
      Few value(0.0f);
      if (resumes) {
        value = *reinterpret_cast<device const Few *>(state + row * D + col);
      }
      const ushort base = Lanes::element(r, j, Runs);
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        running_f[base + i] = value[i];
      }
    }
  }
  const bool has_q_tail = (params.q_tail_float_offset != 0u);
  const ulong q_part_slot = ulong(kv_head) * ulong(parts) + ulong(part);
  const ulong q_parts_total = ulong(kv_heads) * ulong(parts);
  device int8_t *scored = has_q_tail
      ? (reinterpret_cast<device int8_t *>(partials + ulong(params.q_tail_float_offset)) +
         q_part_slot * M * D)
      : reinterpret_cast<device int8_t *>(state);
  device float *q_scales_slot = has_q_tail
      ? (partials + ulong(params.q_tail_float_offset) +
         q_parts_total * ulong(M * D / 4u) + q_part_slot * M)
      : nullptr;

  if (resumes && !has_q_tail) {
    threadgroup_barrier(mem_flags::mem_device);
  }

  constexpr float ScoreScale = paged_prefill_scale<D>() * MuseChunkLog2E;
  if (has_q_tail && resumes) {
    if (thread_index < M) {
      scratch.scales[thread_index] = q_scales_slot[thread_index];
    }
  } else {
    device bfloat *part_queries =
        queries + (ulong(kv_head) * ulong(params.chunk_stride) * Group + ulong(part_first)) * D;
    for (ushort row = simd_group; row < M; row += Pages) {
      device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
      if (row < part_active) {
        device const bfloat4 *source =
            reinterpret_cast<device const bfloat4 *>(part_queries + row * D);
        const bfloat4 query = source[lane];
        const float4 val = abs(float4(query));
        const float largest = max(max(val.x, val.y), max(val.z, val.w));
        const bool finite = !paged_int8_activation_not_finite(query);
        const PagedInt8Block blk = paged_int8_activation_block(simd_max(largest));
        codes[lane] = char4(paged_int8_activation_code(float4(query), blk.inverse));
        const float scale =
            as_type<float>(paged_int8_activation_bits(blk.scale, simd_all(finite)));
        if (lane == 0u) {
          const float scaled_q = ScoreScale * scale;
          scratch.scales[row] = scaled_q;
          if (has_q_tail) {
            q_scales_slot[row] = scaled_q;
          }
        }
      } else {
        codes[lane] = char4(0);
        if (lane == 0u) {
          scratch.scales[row] = 0.0f;
          if (has_q_tail) {
            q_scales_slot[row] = 0.0f;
          }
        }
      }
    }
  }
  if (thread_index < M) {
    const float2 resumed =
        resumes ? state_statistics[thread_index] : float2(MuseChunkNegHuge, 0.0f);
    scratch.reference[thread_index] = resumed.x;
    scratch.sums[thread_index] = resumed.y;
  }
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.raised[0], resumes ? 0u : ~0u, memory_order_relaxed);
  }
  threadgroup_barrier((has_q_tail && resumes)
                          ? mem_flags::mem_threadgroup
                          : (mem_flags::mem_threadgroup | mem_flags::mem_device));

  const uint whole_min_k =
      (params.sliding_window > 0u && visible_tokens > params.sliding_window)
          ? (visible_tokens - params.sliding_window)
          : 0u;
  const uint whole_begin = (whole_min_k + N - 1u) / N;
  const uint whole_end = first_pos / N;

  const auto position = [&](ushort row) __attribute__((always_inline)) {
    return params.committed_tokens + (part_first + min(uint(row), part_active - 1u)) / Group;
  };

  auto qk_q_dummy = tensor(static_cast<device int8_t *>(nullptr),
                           extents<int, Slice, M>(), array<int, 2>{1, D});
  auto qk_k_dummy = tensor(static_cast<threadgroup int8_t *>(nullptr),
                           extents<int, Slice, N>(), array<int, 2>{1, Slice});
  auto pv_i8_w_dummy = tensor(static_cast<threadgroup int8_t *>(nullptr),
                              extents<int, BlockSize, M>(), array<int, 2>{1, N});
  auto pv_i8_v_dummy = tensor(static_cast<device int8_t *>(nullptr),
                              extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
  threadgroup int8_t *w_i8_base = scratch.weights;
  threadgroup int8_t *sg_keys = w_i8_base + simd_group * 1024u;
  threadgroup uint4 *sg_keys_u4 = reinterpret_cast<threadgroup uint4 *>(sg_keys);

  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    const uint b0 = page * 2u;
    const uint b1 = b0 + 1u;
    const bool has_b0 = held && (!General || (b0 >= first_active_block && b0 < visible_blocks));
    const bool has_b1 = held && (!General || (b1 >= first_active_block && b1 < visible_blocks));

    ulong base_k0 = 0u, base_k1 = 0u;
    device const float *ks0_ptr = nullptr;
    device const float *ks1_ptr = nullptr;
    device const float *vs0_ptr = nullptr;
    device const float *vs1_ptr = nullptr;
    if (has_b0) {
      const ulong bh0 = ulong(uint(table[b0])) * kv_heads + kv_head;
      base_k0 = bh0 * D * BlockSize;
      ks0_ptr = key_scales + bh0 * BlockSize;
      vs0_ptr = value_scales + bh0 * BlockSize;
    }
    if (has_b1) {
      const ulong bh1 = ulong(uint(table[b1])) * kv_heads + kv_head;
      base_k1 = bh1 * D * BlockSize;
      ks1_ptr = key_scales + bh1 * BlockSize;
      vs1_ptr = value_scales + bh1 * BlockSize;
    }

    auto scores = qk_set.template get_destination_cooperative_tensor<
        decltype(qk_q_dummy), decltype(qk_k_dummy), int>();
    if (held) {
      device const uint4 *src0 = reinterpret_cast<device const uint4 *>(key_pool + base_k0);
      device const uint4 *src1 = reinterpret_cast<device const uint4 *>(key_pool + base_k1);
      const bool is_b1 = (lane >= 16u);
      const uint tok_in_blk = lane & 15u;
      const uint dst_tok = is_b1 ? (16u + tok_in_blk) : tok_in_blk;
      const bool blk_valid = is_b1 ? has_b1 : has_b0;
      device const uint4 *blk_src = is_b1 ? src1 : src0;
      uint4 k_cur0 = blk_valid ? blk_src[0u * BlockSize + tok_in_blk] : uint4(0);
      uint4 k_cur1 = blk_valid ? blk_src[1u * BlockSize + tok_in_blk] : uint4(0);
#pragma unroll
      for (ushort s = 0; s < D / Slice; ++s) {
        sg_keys_u4[dst_tok * SliceChunks + 0u] = k_cur0;
        sg_keys_u4[dst_tok * SliceChunks + 1u] = k_cur1;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (s + 1u < D / Slice) {
          const uint next_base = (s + 1u) * SliceChunks;
          k_cur0 = blk_valid ? blk_src[(next_base + 0u) * BlockSize + tok_in_blk] : uint4(0);
          k_cur1 = blk_valid ? blk_src[(next_base + 1u) * BlockSize + tok_in_blk] : uint4(0);
        }
        auto q_slice = tensor(scored + s * Slice, extents<int, Slice, M>(), array<int, 2>{1, D});
        auto k_slice = tensor(sg_keys, extents<int, Slice, N>(), array<int, 2>{1, Slice});
        if (s == 0u) {
          qk_set.run(q_slice, k_slice, scores);
        } else {
          qk_acc.run(q_slice, k_slice, scores);
        }
        if (s + 1u < D / Slice) {
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }

    const auto scaled = [&](ushort row, ushort r, ushort j, Few kscales, Few offset)
        __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
      }
      return fma(raw, kscales * scratch.scales[row], offset);
    };
    const auto seen = [&](ushort row, ushort j) __attribute__((always_inline)) {
      const uint last = position(row);
      const uint start =
          (params.sliding_window > 0u && last + 1u > params.sliding_window)
              ? (last + 1u - params.sliding_window)
              : 0u;
      vec<bool, Run> result;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const uint tok = page * N + x + Stride * j + i;
        result[i] = (tok >= start) && (tok <= last);
      }
      return result;
    };

    const Few ks0 = has_b0 ? *reinterpret_cast<device const Few *>(ks0_ptr + x) : Few(0.0f);
    const Few ks1 = has_b1 ? *reinterpret_cast<device const Few *>(ks1_ptr + x) : Few(0.0f);
    const Few vs0 = has_b0 ? *reinterpret_cast<device const Few *>(vs0_ptr + x) : Few(0.0f);
    const Few vs1 = has_b1 ? *reinterpret_cast<device const Few *>(vs1_ptr + x) : Few(0.0f);

    if constexpr (General) {
      if (raise) {
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          float largest = MuseChunkNegHuge;
          if (held) {
            const Few s0 = scaled(row, r, 0u, ks0, Few(0.0f));
            const Few s1 = scaled(row, r, 1u, ks1, Few(0.0f));
            const vec<bool, Run> vis0 = seen(row, 0u);
            const vec<bool, Run> vis1 = seen(row, 1u);
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              if (vis0[i]) {
                largest = max(largest, s0[i]);
              }
              if (vis1[i]) {
                largest = max(largest, s1[i]);
              }
            }
          }
          largest = muse_chunk_row_max(largest);
          if (x == 0u) {
            scratch.reduced[simd_group * M + row] =
                (largest > MuseChunkNegHugeThresh) ? (largest - MuseChunkHead) : MuseChunkNegHuge;
          }
        }
        muse_chunk_raise_quads(scratch, running_f, thread_index, y);
      }
    }

    Few ws_buf[OwnRows][2];
    uint raised_mask = 0u;
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const ushort row = y + 8u * r;
      if (held) {
        const float ref = scratch.reference[row];
        const bool ref_unset = (ref <= MuseChunkNegHugeThresh);
        Few diff0 = ref_unset ? Few(0.0f) : scaled(row, r, 0u, ks0, Few(-ref));
        Few diff1 = ref_unset ? Few(0.0f) : scaled(row, r, 1u, ks1, Few(-ref));
        Few w0, w1, ws0, ws1;
        bool need_raise_r = false;
        if constexpr (General) {
          const vec<bool, Run> vis0 = seen(row, 0u);
          const vec<bool, Run> vis1 = seen(row, 1u);
          bool any_vis = false;
          bool any_big = false;
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            if (vis0[i]) {
              any_vis = true;
              if (diff0[i] > 40.0f) {
                any_big = true;
                diff0[i] = 40.0f;
              }
            }
            if (vis1[i]) {
              any_vis = true;
              if (diff1[i] > 40.0f) {
                any_big = true;
                diff1[i] = 40.0f;
              }
            }
          }
          if (!raise && (any_big || (any_vis && ref_unset))) {
            need_raise_r = true;
          }
          w0 = ref_unset
                   ? Few(0.0f)
                   : as_type<Few>(select(uint4(0), as_type<uint4>(fast::exp2(diff0)), vis0));
          w1 = ref_unset
                   ? Few(0.0f)
                   : as_type<Few>(select(uint4(0), as_type<uint4>(fast::exp2(diff1)), vis1));
          ws0 = as_type<Few>(select(uint4(0), as_type<uint4>(w0 * vs0), vis0));
          ws1 = as_type<Few>(select(uint4(0), as_type<uint4>(w1 * vs1), vis1));
        } else {
          const float max_diff = max(
              max(max(diff0.x, diff0.y), max(diff0.z, diff0.w)),
              max(max(diff1.x, diff1.y), max(diff1.z, diff1.w)));
          need_raise_r = (max_diff > 40.0f) || ref_unset;
          w0 = fast::exp2(diff0);
          w1 = fast::exp2(diff1);
          ws0 = w0 * vs0;
          ws1 = w1 * vs1;
        }
        ws_buf[r][0] = ws0;
        ws_buf[r][1] = ws1;
        const float added_r = (w0.x + w0.y + w0.z + w0.w) + (w1.x + w1.y + w1.z + w1.w);
        if (!raise && row < part_active && (need_raise_r || added_r >= 0x1p30f)) {
          raised_mask |= (1u << row);
        }
        const float local_max = max(
            max(max(ws0.x, ws0.y), max(ws0.z, ws0.w)),
            max(max(ws1.x, ws1.y), max(ws1.z, ws1.w)));
        const float w_max = muse_chunk_row_max(local_max);
        const float row_sum = muse_chunk_row_sum(added_r);
        if (x == 0u) {
          scratch.max_w[simd_group * M + row] = w_max;
          scratch.reduced[simd_group * M + row] = row_sum;
        }
      } else {
        ws_buf[r][0] = Few(0.0f);
        ws_buf[r][1] = Few(0.0f);
        if (x == 0u) {
          scratch.max_w[simd_group * M + row] = 0.0f;
          scratch.reduced[simd_group * M + row] = 0.0f;
        }
      }
    }
    if (held && !raise && raised_mask != 0u) {
      atomic_fetch_or_explicit(&scratch.raised[0], raised_mask, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised[0], memory_order_relaxed) != 0u) {
      return false;
    }
    if (thread_index < M) {
      float sum = scratch.sums[thread_index];
      float step_max = 0.0f;
#pragma unroll
      for (ushort g = 0; g < Pages; ++g) {
        sum += scratch.reduced[g * M + thread_index];
        step_max = max(step_max, scratch.max_w[g * M + thread_index]);
      }
      scratch.sums[thread_index] = sum;
      scratch.rescale[thread_index] =
          (step_max > 0x1p-120f) ? (step_max * (1.0f / 127.0f)) : 0.0f;
    }
    if (held) {
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const ushort row = y + 8u * r;
        const float step_max = max(
            max(scratch.max_w[0u * M + row], scratch.max_w[1u * M + row]),
            max(scratch.max_w[2u * M + row], scratch.max_w[3u * M + row]));
        const float p_inv = (step_max > 0x1p-120f) ? (127.0f / step_max) : 0.0f;
        *reinterpret_cast<threadgroup char4 *>(sg_keys + row * N + x) =
            char4(min(rint(ws_buf[r][0] * p_inv), 127.0f));
        *reinterpret_cast<threadgroup char4 *>(sg_keys + row * N + Stride + x) =
            char4(min(rint(ws_buf[r][1] * p_inv), 127.0f));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto pv_i32 = pv_i8_set.template get_destination_cooperative_tensor<
        decltype(pv_i8_w_dummy), decltype(pv_i8_v_dummy), int>();
    bool pv_init = false;
#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      const uint cur_page = first + p;
      if (General && cur_page >= page_end) {
        break;
      }
      const uint pb0 = cur_page * 2u;
      const uint pb1 = pb0 + 1u;
      const bool has_pb0 = !General || (pb0 >= first_active_block && pb0 < visible_blocks);
      const bool has_pb1 = !General || (pb1 >= first_active_block && pb1 < visible_blocks);
      if (has_pb0) {
        const ulong v_base0 = (ulong(uint(table[pb0])) * kv_heads + kv_head) * D * BlockSize;
        auto w0 = tensor(w_i8_base + p * 1024u, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v0 = tensor(value_pool + v_base0 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        if (!General && p == 0u) {
          pv_i8_set.run(w0, v0, pv_i32);
        } else if (General && !pv_init) {
          pv_i8_set.run(w0, v0, pv_i32);
          pv_init = true;
        } else {
          pv_i8_acc.run(w0, v0, pv_i32);
        }
      }
      if (has_pb1) {
        const ulong v_base1 = (ulong(uint(table[pb1])) * kv_heads + kv_head) * D * BlockSize;
        auto w1 = tensor(w_i8_base + p * 1024u + BlockSize, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v1 = tensor(value_pool + v_base1 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        if (General && !pv_init) {
          pv_i8_set.run(w1, v1, pv_i32);
          pv_init = true;
        } else {
          pv_i8_acc.run(w1, v1, pv_i32);
        }
      }
    }
    if (!General || pv_init) {
#pragma unroll
      for (ushort r = 0; r < OwnRows; ++r) {
        const float ps = scratch.rescale[y + 8u * r];
#pragma unroll
        for (ushort j = 0; j < Runs; ++j) {
          const ushort base = Lanes::element(r, j, Runs);
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            running_f[base + i] = fma(float(pv_i32[base + i]), ps, running_f[base + i]);
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const uint plain_begin = max(whole_begin, page_begin);
  const uint plain_end = min(whole_end, page_end);
  bool raise = !resumes;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    raise = !(plain ? step(first, false, false_type()) : step(first, raise, true_type()));
    if (!raise) {
      first += Pages;
    }
  }

  if (!writes_rows && !has_q_tail) {
    threadgroup_barrier(mem_flags::mem_device);
  }
  if (thread_index < M) {
    const float sum = scratch.sums[thread_index];
    const float ref = scratch.reference[thread_index];
    if (pauses) {
      state_statistics[thread_index] = float2(ref, sum);
    } else if (writes_rows) {
      scratch.rescale[thread_index] = sum;
    } else {
      const float maximum =
          (sum > 0.0f && ref > MuseChunkNegHugeThresh) ? (ref / MuseChunkLog2E) : MuseChunkNegHuge;
      state_statistics[thread_index] = float2(maximum, sum);
    }
  }
  if (!writes_rows) {
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const ushort row = y + 8u * r;
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const ushort col = simd_group * 32u + x + Stride * j;
        const ushort base = Lanes::element(r, j, Runs);
        Few value;
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          value[i] = running_f[base + i];
        }
        *reinterpret_cast<device Few *>(state + row * D + col) = value;
      }
    }
    return;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint query_heads = kv_heads * Group;
  const bool has_gate = (params.has_gate != 0u);
#pragma unroll
  for (ushort r = 0; r < OwnRows; ++r) {
    const uint row = y + 8u * r;
    if (row >= part_active) {
      continue;
    }
    const uint fused = part_first + row;
    const uint token_row = fused / Group;
    const uint q_head = kv_head * Group + (fused % Group);
    const float denom = scratch.rescale[row];
#pragma unroll
    for (ushort j = 0; j < Runs; ++j) {
      const uint col = simd_group * 32u + x + Stride * j;
      const ushort base = Lanes::element(r, j, Runs);
      vec<bfloat, Run> value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        value[i] = bfloat(denom > 0.0f ? running_f[base + i] / denom : 0.0f);
      }
      if (has_gate) {
        const ulong gate_idx = ulong(token_row) * ulong(params.gate_row_stride) +
                               ulong(q_head) * D + ulong(col);
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx + i]);
          value[i] = bfloat(float(value[i]) * float(g_sig));
        }
      }
      *reinterpret_cast<device vec<bfloat, Run> *>(
          output + (ulong(token_row) * query_heads + q_head) * D + col) = value;
    }
  }
}

#define MUSE_CHUNK_ATTENTION(Name, CacheElement, Int8Queries)                  \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name(                \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *partials [[buffer(1)]],                                    \
      device float *statistics [[buffer(2)]],                                  \
      device const int *table [[buffer(3)]],                                   \
      device CacheElement *key_pool [[buffer(4)]],                             \
      device CacheElement *value_pool [[buffer(5)]],                           \
      device const float *key_scales [[buffer(6)]],                            \
      device const float *value_scales [[buffer(7)]],                          \
      device bfloat *output [[buffer(8)]],                                     \
      device const bfloat *gate [[buffer(9)]],                                 \
      constant MuseChunkAttnParams &params [[buffer(10)]],                     \
      uint group_id [[threadgroup_position_in_grid]],                          \
      ushort lane [[thread_index_in_simdgroup]],                               \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                  \
    threadgroup MuseChunkScratch scratch;                                      \
    muse_chunk_attention_impl<CacheElement, Int8Queries>(                      \
        queries, partials, statistics, table, key_pool, value_pool,            \
        key_scales, value_scales, output, gate, params, scratch, group_id,     \
        lane, simd_group);                                                     \
  }

MUSE_CHUNK_ATTENTION(muse_chunk_attention_bf16_g16_d128, bfloat, false)
MUSE_CHUNK_ATTENTION(muse_chunk_attention_q8_g16_d128, int8_t, false)

[[kernel, max_total_threads_per_threadgroup(128)]] void
muse_chunk_attention_q8q_g16_d128(
    device bfloat *queries [[buffer(0)]],
    device float *partials [[buffer(1)]],
    device float *statistics [[buffer(2)]],
    device const int *table [[buffer(3)]],
    device int8_t *key_pool [[buffer(4)]],
    device int8_t *value_pool [[buffer(5)]],
    device const float *key_scales [[buffer(6)]],
    device const float *value_scales [[buffer(7)]],
    device bfloat *output [[buffer(8)]],
    device const bfloat *gate [[buffer(9)]],
    constant MuseChunkAttnParams &params [[buffer(10)]],
    uint group_id [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]],
    ushort simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup MuseChunkQ8qScratch scratch;
  muse_chunk_attention_q8q_impl(
      queries, partials, statistics, table, key_pool, value_pool, key_scales,
      value_scales, output, gate, params, scratch, group_id, lane, simd_group);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void
muse_chunk_attention_reduce_g16_d128(
    device const float *partials [[buffer(0)]],
    device const float *statistics [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    device const bfloat *gate [[buffer(3)]],
    constant MuseChunkAttnParams &params [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint Group = 16u;
  constexpr uint D = 128u;
  constexpr uint M = 32u;
  constexpr uint N = 32u;
  const uint kv_head = group.x;
  const uint fused_row = group.y;
  const uint total_fused = params.rows * Group;
  if (kv_head >= params.kv_heads || fused_row >= total_fused || thread_index >= D) {
    return;
  }
  const uint parts = (total_fused + M - 1u) / M;
  const uint part = fused_row / M;
  const uint local_row = fused_row % M;
  const uint part_first = part * M;
  const uint part_active = min(M, total_fused - part_first);
  const uint first_pos = params.committed_tokens + part_first / Group;
  const uint last_pos = params.committed_tokens + (part_first + part_active - 1u) / Group;
  const uint part_min_k =
      (params.sliding_window > 0u && first_pos + 1u > params.sliding_window)
          ? (first_pos + 1u - params.sliding_window)
          : 0u;
  const uint page_begin = part_min_k / N;
  const uint page_end = paged_prefill_pages(last_pos + 1u);
  const uint active_pages = page_end > page_begin ? (page_end - page_begin) : 0u;

  const uint token_row = fused_row / Group;
  const uint query_heads = params.kv_heads * Group;
  const uint q_head = kv_head * Group + (fused_row % Group);
  device bfloat *row_output = output + (ulong(token_row) * query_heads + q_head) * D;
  if (active_pages == 0u) {
    row_output[thread_index] = bfloat(0.0f);
    return;
  }
  const uint per_split = paged_prefill_pages_per_split(active_pages, params.split_count);
  const uint written = (active_pages + per_split - 1u) / per_split;
  const ulong head_slot =
      (ulong(kv_head) * ulong(parts) + ulong(part)) * ulong(params.split_count);

  threadgroup float weights[PAGED_PREFILL_MAX_SPLITS];
  threadgroup float group_values[D / 32u];
  const uint lane = thread_index % 32u;
  const uint sg = thread_index / 32u;
  const ulong stat = ((head_slot + thread_index) * M + local_row) * 2u;
  const float sum_val = thread_index < written ? statistics[stat + 1u] : 0.0f;
  const float maximum =
      (thread_index < written && sum_val > 0.0f) ? statistics[stat] : MuseChunkNegHuge;
  const float group_maximum = simd_max(maximum);
  if (lane == 0u) {
    group_values[sg] = group_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_maximum = simd_max(lane < (D / 32u) ? group_values[lane] : MuseChunkNegHuge);
  if (thread_index < written) {
    weights[thread_index] =
        (sum_val > 0.0f && row_maximum > MuseChunkNegHugeThresh)
            ? fast::exp(maximum - row_maximum)
            : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float numerator = 0.0f;
  float denominator = 0.0f;
  for (uint s = 0u; s < written; ++s) {
    const float w = weights[s];
    if (w > 0.0f) {
      const ulong slot = (head_slot + s) * M + local_row;
      numerator += w * partials[slot * D + thread_index];
      denominator += w * statistics[slot * 2u + 1u];
    }
  }
  bfloat out_val = bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
  if (params.has_gate != 0u) {
    const ulong gate_idx = ulong(token_row) * ulong(params.gate_row_stride) +
                           ulong(q_head) * D + ulong(thread_index);
    const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx]);
    out_val = bfloat(float(out_val) * float(g_sig));
  }
  row_output[thread_index] = out_val;
}

// =============================================================================
// Apple10 MatmulLaneQuads VerifyTree Attention (G = 16, D = 128, M = 32, 1..=8 lanes)
// =============================================================================
// Distinct kernel prefix `muse_verify_attention_batch_*` (outside `paged_prefill_attention_`).
// Reuses Apple10 MatmulLaneQuads 4-SG (128-thread), 9.2 KiB TG (`MuseChunkScratch`,
// 4 TGs/core = 16 SGs/core on M5 Max), 4 pages (128 tokens) per step, 0.5 TG
// barriers per page, lazy base-2 `exp2` (`MuseChunkHead`), half weights x int8/bf16 V,
// unmasked plain fast path for all committed pages before the final tree window,
// and single-dispatch multi-lane (`1..=8` lanes) execution eliminating Metal
// hazard-tracker serialization and per-lane `concatenate_many` copies.
// Mirrored by host `MuseVerifyBatchLane` (64 B) & `MuseVerifyBatchParams` (544 B).
#define MUSE_VERIFY_MAX_BATCH_LANES 8u

struct MuseVerifyBatchLane {
  uint committed_tokens;
  uint rows;
  uint q_row_offset;
  uint out_row_offset;
  uint gate_row_offset;
  uint table_entries;
  uint split_count;
  uint has_tree;
  uint tg_start;
  uint tg_count;
  uint fused_row_start;
  uint _pad0;
  ulong partials_float_offset;
  ulong stats_float_offset;
};

struct MuseVerifyBatchParams {
  uint num_lanes;
  uint total_tgs;
  uint total_fused_rows;
  uint chunk_stride;
  uint kv_heads;
  uint sliding_window;
  uint has_gate;
  uint gate_row_stride;
  MuseVerifyBatchLane lanes[MUSE_VERIFY_MAX_BATCH_LANES];
};

template <typename CacheElement, bool Int8Queries>
inline void muse_verify_attention_batch_impl(
    device bfloat *queries,
    device float *workspace,
    device bfloat *output,
    device const bfloat *gate,
    device CacheElement *key_pool,
    device CacheElement *value_pool,
    device const float *key_scales,
    device const float *value_scales,
    constant MuseVerifyBatchParams &params,
    device const int *bt0,
    device const int *bt1,
    device const int *bt2,
    device const int *bt3,
    device const int *bt4,
    device const int *bt5,
    device const int *bt6,
    device const int *bt7,
    device const uint2 *tr0,
    device const uint2 *tr1,
    device const uint2 *tr2,
    device const uint2 *tr3,
    device const uint2 *tr4,
    device const uint2 *tr5,
    device const uint2 *tr6,
    device const uint2 *tr7,
    threadgroup MuseChunkScratch &scratch,
    uint global_gid,
    ushort lane,
    ushort simd_group) {
  using Lanes = MuseChunkMatmulQuads;
  constexpr ushort Group = 16u;
  constexpr ushort D = 128u;
  constexpr ushort M = 32u;
  constexpr ushort N = 32u;
  constexpr ushort BlockSize = 16u;
  constexpr ushort Pages = 4u;
  constexpr ushort TileRows = 2u;
  constexpr ushort Run = Lanes::Run;
  constexpr ushort Stride = Lanes::Stride;
  constexpr ushort Runs = N / Stride;
  constexpr ushort OwnRows = M / 8u;
  constexpr bool Quantized = is_same<CacheElement, int8_t>::value;
  static_assert(Quantized || !Int8Queries, "INT8 queries take INT8 keys");
  constexpr ushort X = 16u / sizeof(CacheElement);
  // BF16: Slice = 32 (4 slices, 32*32*2 = 2048 B/SG);
  // INT8: Slice = 64 (2 slices, 32*64*1 = 2048 B/SG).
  constexpr ushort Slice = Quantized ? 64u : 32u;
  constexpr ushort SliceChunks = Slice / X;
  static_assert(SliceChunks == 4u && N * Slice * sizeof(CacheElement) == M * N * sizeof(half),
                "per-SG K slice fits exactly inside one weights[sg] plane");
  using QueryElement = conditional_t<Int8Queries, int8_t, bfloat>;
  using Score = conditional_t<Int8Queries, int, float>;
  using Few = vec<float, Run>;

  if (global_gid >= params.total_tgs) {
    return;
  }
  uint lane_idx = 0u;
  for (; lane_idx < params.num_lanes; ++lane_idx) {
    const uint start = params.lanes[lane_idx].tg_start;
    const uint count = params.lanes[lane_idx].tg_count;
    if (global_gid >= start && global_gid < start + count) {
      break;
    }
  }
  if (lane_idx >= params.num_lanes) {
    return;
  }
  const MuseVerifyBatchLane ln = params.lanes[lane_idx];
  const uint group_id = global_gid - ln.tg_start;

  device const int *table =
      (lane_idx == 0u) ? bt0 : (lane_idx == 1u) ? bt1 :
      (lane_idx == 2u) ? bt2 : (lane_idx == 3u) ? bt3 :
      (lane_idx == 4u) ? bt4 : (lane_idx == 5u) ? bt5 :
      (lane_idx == 6u) ? bt6 : bt7;
  device const uint2 *tree_rows =
      (lane_idx == 0u) ? tr0 : (lane_idx == 1u) ? tr1 :
      (lane_idx == 2u) ? tr2 : (lane_idx == 3u) ? tr3 :
      (lane_idx == 4u) ? tr4 : (lane_idx == 5u) ? tr5 :
      (lane_idx == 6u) ? tr6 : tr7;

  const uint kv_heads = params.kv_heads;
  const uint total_fused = ln.rows * Group;
  const uint parts = (total_fused + M - 1u) / M;
  const uint split = group_id / (parts * kv_heads);
  const uint place = group_id % (parts * kv_heads);
  const uint kv_head = place / parts;
  const uint part = place % parts;
  if (kv_head >= kv_heads || part >= parts || split >= ln.split_count) {
    return;
  }

  const ushort thread_index = simd_group * 32u + lane;
  const uint part_first = part * M;
  const uint part_active = min(uint(M), total_fused - part_first);
  const uint part_first_row = part * TileRows;
  const uint part_active_rows = part_active / Group;
  const uint part_last_row = part_first_row + part_active_rows - 1u;
  const bool in_tree = (ln.has_tree != 0u);
  const uint anchor = ln.committed_tokens;
  const uint window_pos = in_tree ? anchor : (anchor + part_first_row);
  const uint visible_tokens =
      in_tree ? (anchor + ln.rows) : (anchor + part_last_row + 1u);
  const uint visible_blocks = (visible_tokens + BlockSize - 1u) / BlockSize;
  const uint part_min_k =
      (params.sliding_window > 0u && window_pos + 1u > params.sliding_window)
          ? (window_pos + 1u - params.sliding_window)
          : 0u;
  const uint first_active_block = part_min_k / BlockSize;
  const uint full_page_begin = part_min_k / N;
  const uint full_page_end = paged_prefill_pages(visible_tokens);
  const uint active_pages =
      full_page_end > full_page_begin ? (full_page_end - full_page_begin) : 0u;
  const uint pages_per_split =
      active_pages > 0u ? paged_prefill_pages_per_split(active_pages, ln.split_count) : 0u;
  const uint page_begin = full_page_begin + split * pages_per_split;
  const bool writes_rows = (ln.split_count == 1u);

  if (active_pages == 0u || page_begin >= full_page_end) {
    if (writes_rows) {
      const uint query_heads = kv_heads * Group;
      const uint total_elems = part_active * D;
      for (uint idx = thread_index; idx < total_elems; idx += 128u) {
        const uint d = idx % D;
        const uint local_fused = idx / D;
        const uint token_row = part_first_row + local_fused / Group;
        const uint q_head = kv_head * Group + (local_fused % Group);
        output[(ulong(ln.out_row_offset + token_row) * query_heads + q_head) * D + d] =
            bfloat(0.0f);
      }
    }
    return;
  }
  const uint page_end = min(page_begin + pages_per_split, full_page_end);

  // Hoist the 2 distinct query rows covered by this M=32 part (`r = 0,1` -> lo, `r = 2,3` -> hi).
  const uint q_row_lo = min(part_first_row, ln.rows - 1u);
  const uint q_row_hi = min(part_first_row + 1u, ln.rows - 1u);
  uint tree_mask_lo = 0u, tree_depth_lo = 0u, causal_limit_lo = 0u;
  uint tree_mask_hi = 0u, tree_depth_hi = 0u, causal_limit_hi = 0u;
  ulong row_lower_lo = 0ull, row_lower_hi = 0ull;
  if (in_tree) {
    const uint2 tlo = tree_rows[q_row_lo];
    const uint2 thi = tree_rows[q_row_hi];
    tree_mask_lo = tlo.x;
    tree_depth_lo = tlo.y;
    tree_mask_hi = thi.x;
    tree_depth_hi = thi.y;
    const ulong q_end_lo = ulong(anchor) + ulong(tree_depth_lo) + 1ull;
    const ulong q_end_hi = ulong(anchor) + ulong(tree_depth_hi) + 1ull;
    const ulong sw_u64 = ulong(params.sliding_window);
    row_lower_lo = (params.sliding_window > 0u && q_end_lo > sw_u64)
                       ? (q_end_lo - sw_u64)
                       : 0ull;
    row_lower_hi = (params.sliding_window > 0u && q_end_hi > sw_u64)
                       ? (q_end_hi - sw_u64)
                       : 0ull;
  } else {
    const uint c_end_lo = anchor + q_row_lo + 1u;
    const uint c_end_hi = anchor + q_row_hi + 1u;
    causal_limit_lo = min(visible_tokens, c_end_lo);
    causal_limit_hi = min(visible_tokens, c_end_hi);
    row_lower_lo = (params.sliding_window > 0u && c_end_lo > params.sliding_window)
                       ? ulong(c_end_lo - params.sliding_window)
                       : 0ull;
    row_lower_hi = (params.sliding_window > 0u && c_end_hi > params.sliding_window)
                       ? ulong(c_end_hi - params.sliding_window)
                       : 0ull;
  }

  uint whole_begin = 0u;
  if (params.sliding_window > 0u) {
    const ulong max_q_end = in_tree
                                ? (ulong(anchor) + ulong(max(tree_depth_lo, tree_depth_hi)) + 1ull)
                                : (ulong(anchor) + ulong(part_last_row) + 1ull);
    const ulong sw_u64 = ulong(params.sliding_window);
    const ulong whole_min_k =
        (max_q_end > sw_u64) ? (max_q_end - sw_u64) : 0ull;
    whole_begin = uint(min((whole_min_k + ulong(N) - 1ull) / ulong(N),
                           ulong(full_page_end)));
  }
  const uint whole_end = window_pos / N;

  const ulong tg_slot =
      (ulong(kv_head) * ulong(parts) + ulong(part)) * ulong(ln.split_count) + ulong(split);
  device float *state = workspace + ln.partials_float_offset + tg_slot * M * D;
  device float2 *state_statistics =
      reinterpret_cast<device float2 *>(workspace + ln.stats_float_offset) + tg_slot * M;

  const ushort2 at = Lanes::at(lane);
  const ushort x = at.x;
  const ushort y = at.y;

  constexpr auto qk_descriptor =
      matmul2d_descriptor(M, N, Slice, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  constexpr auto pv_descriptor =
      matmul2d_descriptor(M, 32, BlockSize, false, true, false,
                          matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<qk_descriptor, execution_simdgroup> qk;
  matmul2d<pv_descriptor, execution_simdgroup> pv;

  auto pv_w_dummy = tensor(static_cast<threadgroup half *>(nullptr),
                           extents<int, BlockSize, M>(), array<int, 2>{1, N});
  auto pv_v_dummy = tensor(static_cast<device CacheElement *>(nullptr),
                           extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
  auto running = pv.template get_destination_cooperative_tensor<
      decltype(pv_w_dummy), decltype(pv_v_dummy), float>();
#pragma unroll
  for (ushort e = 0; e < M; ++e) {
    running[e] = 0.0f;
  }

  device bfloat *part_queries =
      queries +
      ((ulong(kv_head) * ulong(params.chunk_stride) + ulong(ln.q_row_offset)) * Group +
       ulong(part_first)) *
          D;
  constexpr float ScoreScale = paged_prefill_scale<D>() * MuseChunkLog2E;
  device QueryElement *scored;
  if constexpr (Int8Queries) {
    scored = reinterpret_cast<device int8_t *>(state);
    for (ushort row = simd_group; row < M; row += Pages) {
      device char4 *codes = reinterpret_cast<device char4 *>(scored + row * D);
      if (row < part_active) {
        device const bfloat4 *source =
            reinterpret_cast<device const bfloat4 *>(part_queries + row * D);
        const bfloat4 query = source[lane];
        const float4 val = abs(float4(query));
        const float largest = max(max(val.x, val.y), max(val.z, val.w));
        const bool finite = !paged_int8_activation_not_finite(query);
        const PagedInt8Block blk = paged_int8_activation_block(simd_max(largest));
        codes[lane] = char4(paged_int8_activation_code(float4(query), blk.inverse));
        const float scale = as_type<float>(paged_int8_activation_bits(blk.scale, simd_all(finite)));
        if (lane == 0u) {
          scratch.scales[row] = ScoreScale * scale;
        }
      } else {
        codes[lane] = char4(0);
        if (lane == 0u) {
          scratch.scales[row] = 0.0f;
        }
      }
    }
  } else {
    scored = part_queries;
    if (thread_index < M) {
      scratch.scales[thread_index] = thread_index < part_active ? ScoreScale : 0.0f;
    }
  }
  if (thread_index < M) {
    scratch.reference[thread_index] = MuseChunkNegHuge;
    scratch.sums[thread_index] = 0.0f;
  }
  if (thread_index == 0u) {
    atomic_store_explicit(&scratch.raised[0], ~0u, memory_order_relaxed);
  }
  threadgroup_barrier(Int8Queries ? (mem_flags::mem_threadgroup | mem_flags::mem_device)
                                  : mem_flags::mem_threadgroup);

  auto qk_q_dummy = tensor(static_cast<device QueryElement *>(nullptr),
                           extents<int, Slice, M>(), array<int, 2>{1, D});
  auto qk_k_dummy = tensor(static_cast<threadgroup CacheElement *>(nullptr),
                           extents<int, Slice, N>(), array<int, 2>{1, Slice});
  threadgroup CacheElement *sg_keys =
      reinterpret_cast<threadgroup CacheElement *>(scratch.weights + simd_group * M * N);
  threadgroup uint4 *sg_keys_u4 = reinterpret_cast<threadgroup uint4 *>(sg_keys);

  const auto step = [&](uint first, bool raise, auto general) __attribute__((always_inline)) {
    constexpr bool General = decltype(general)::value;
    const uint page = first + simd_group;
    const bool held = !General || page < page_end;
    const uint b0 = page * 2u;
    const uint b1 = b0 + 1u;
    const bool has_b0 = held && (!General || (b0 >= first_active_block && b0 < visible_blocks));
    const bool has_b1 = held && (!General || (b1 >= first_active_block && b1 < visible_blocks));

    ulong base_k0 = 0u, base_k1 = 0u;
    device const float *ks0 = nullptr;
    device const float *ks1 = nullptr;
    device const float *vs0 = nullptr;
    device const float *vs1 = nullptr;
    if (has_b0) {
      const ulong bh0 = ulong(uint(table[b0])) * kv_heads + kv_head;
      base_k0 = bh0 * D * BlockSize;
      if constexpr (Quantized) {
        ks0 = key_scales + bh0 * BlockSize;
        vs0 = value_scales + bh0 * BlockSize;
      }
    }
    if (has_b1) {
      const ulong bh1 = ulong(uint(table[b1])) * kv_heads + kv_head;
      base_k1 = bh1 * D * BlockSize;
      if constexpr (Quantized) {
        ks1 = key_scales + bh1 * BlockSize;
        vs1 = value_scales + bh1 * BlockSize;
      }
    }

    auto scores = qk.template get_destination_cooperative_tensor<
        decltype(qk_q_dummy), decltype(qk_k_dummy), Score>();
    if (held) {
#pragma unroll
      for (ushort e = 0; e < M; ++e) {
        scores[e] = Score(0);
      }
      device const uint4 *src0 = reinterpret_cast<device const uint4 *>(key_pool + base_k0);
      device const uint4 *src1 = reinterpret_cast<device const uint4 *>(key_pool + base_k1);
#pragma unroll
      for (ushort offset = 0; offset < D; offset += Slice) {
        const uint chunk_base = offset / X;
        const bool is_b1 = (lane >= 16u);
        const uint tok_in_blk = lane & 15u;
        const uint dst_tok = is_b1 ? (16u + tok_in_blk) : tok_in_blk;
        const bool blk_valid = is_b1 ? has_b1 : has_b0;
        device const uint4 *blk_src = is_b1 ? src1 : src0;
#pragma unroll
        for (ushort c = 0; c < SliceChunks; ++c) {
          sg_keys_u4[dst_tok * SliceChunks + c] =
              blk_valid ? blk_src[(chunk_base + c) * BlockSize + tok_in_blk] : uint4(0);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto q_slice = tensor(scored + offset, extents<int, Slice, M>(), array<int, 2>{1, D});
        auto k_slice = tensor(sg_keys, extents<int, Slice, N>(), array<int, 2>{1, Slice});
        qk.run(q_slice, k_slice, scores);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    const auto key_scale_run = [&](ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized) {
        if (j == 0u) {
          return has_b0 ? *reinterpret_cast<device const Few *>(ks0 + x) : Few(0.0f);
        }
        return has_b1 ? *reinterpret_cast<device const Few *>(ks1 + x) : Few(0.0f);
      } else {
        return Few(1.0f);
      }
    };
    const auto val_scale_run = [&](ushort j) __attribute__((always_inline)) {
      if constexpr (Quantized) {
        if (j == 0u) {
          return has_b0 ? *reinterpret_cast<device const Few *>(vs0 + x) : Few(0.0f);
        }
        return has_b1 ? *reinterpret_cast<device const Few *>(vs1 + x) : Few(0.0f);
      } else {
        return Few(1.0f);
      }
    };
    const auto scaled = [&](ushort row, ushort r, ushort j, Few kscales, Few offset_v)
        __attribute__((always_inline)) {
      Few raw;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        raw[i] = float(scores[Lanes::element(r, j, Runs) + i]);
      }
      return fma(raw, kscales * scratch.scales[row], offset_v);
    };
    const auto seen = [&](ushort r, ushort j) __attribute__((always_inline)) {
      const bool is_hi = (r >= 2u);
      const ulong row_lower = is_hi ? row_lower_hi : row_lower_lo;
      vec<bool, Run> result;
      if (in_tree) {
        const uint mask = is_hi ? tree_mask_hi : tree_mask_lo;
        const uint depth = is_hi ? tree_depth_hi : tree_depth_lo;
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          const uint k_pos = page * N + x + Stride * j + i;
          if (k_pos < anchor) {
            result[i] = (ulong(k_pos) >= row_lower);
          } else if (k_pos < visible_tokens) {
            const uint k_node = k_pos - anchor;
            bool ok = (k_node < 32u) && (((mask >> k_node) & 1u) != 0u);
            if (ok && params.sliding_window > 0u && depth >= params.sliding_window) {
              ok = (ulong(anchor) + ulong(tree_rows[k_node].y)) >= row_lower;
            }
            result[i] = ok;
          } else {
            result[i] = false;
          }
        }
      } else {
        const uint limit = is_hi ? causal_limit_hi : causal_limit_lo;
#pragma unroll
        for (ushort i = 0; i < Run; ++i) {
          const uint k_pos = page * N + x + Stride * j + i;
          result[i] = (ulong(k_pos) >= row_lower) && (k_pos < limit);
        }
      }
      return result;
    };

    if constexpr (General) {
      if (raise) {
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          float largest = MuseChunkNegHuge;
          if (held && row < part_active) {
#pragma unroll
            for (ushort j = 0; j < Runs; ++j) {
              const Few vscales = max(val_scale_run(j), Few(MuseChunkLeastValueScale));
              const Few kscales = key_scale_run(j);
              const Few s_val = scaled(row, r, j, kscales, log2(vscales));
              const vec<bool, Run> vis = seen(r, j);
#pragma unroll
              for (ushort i = 0; i < Run; ++i) {
                if (vis[i]) {
                  largest = max(largest, s_val[i]);
                }
              }
            }
          }
          largest = muse_chunk_row_max(largest);
          if (x == 0u) {
            scratch.reduced[simd_group * M + row] =
                (largest > MuseChunkNegHugeThresh) ? (largest - MuseChunkHead) : MuseChunkNegHuge;
          }
        }
        muse_chunk_raise(scratch, running, thread_index);
      }
    }

    float added[OwnRows];
    float largest_scale[General ? OwnRows : 1];
    bool need_raise[OwnRows];
#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      added[r] = 0.0f;
      largest_scale[General ? r : 0] = Quantized ? 0.0f : 1.0f;
      need_raise[r] = false;
    }
    if (held) {
#pragma unroll
      for (ushort j = 0; j < Runs; ++j) {
        const Few kscales = key_scale_run(j);
        const Few vscales = val_scale_run(j);
        if constexpr (Quantized && !General) {
#pragma unroll
          for (ushort i = 0; i < Run; ++i) {
            largest_scale[0] = max(largest_scale[0], vscales[i]);
          }
        }
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          if (row >= part_active) {
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) =
                vec<half, Run>(0.0h);
            continue;
          }
          const float ref = scratch.reference[row];
          const bool ref_unset = (ref <= MuseChunkNegHugeThresh);
          Few diff = ref_unset ? Few(0.0f) : scaled(row, r, j, kscales, Few(-ref));
          if constexpr (General) {
            const vec<bool, Run> vis = seen(r, j);
            bool any_vis = false;
            bool any_big = false;
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              if (vis[i]) {
                any_vis = true;
                if (diff[i] > 80.0f) {
                  any_big = true;
                  diff[i] = 80.0f;
                }
              }
            }
            if (!raise && (any_big || (any_vis && ref_unset))) {
              need_raise[r] = true;
            }
            const Few weight = ref_unset ? Few(0.0f) : select(Few(0.0f), fast::exp2(diff), vis);
            const vec<half, Run> weighted = as_type<vec<half, Run>>(
                select(vec<ushort, Run>(0),
                       as_type<vec<ushort, Run>>(vec<half, Run>(weight * vscales)), vis));
            if constexpr (Quantized) {
#pragma unroll
              for (ushort i = 0; i < Run; ++i) {
                largest_scale[r] = max(largest_scale[r], vis[i] ? vscales[i] : 0.0f);
              }
            }
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              added[r] += weight[i];
            }
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
          } else {
            bool any_big = false;
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              if (diff[i] > 80.0f) {
                any_big = true;
                diff[i] = 80.0f;
              }
            }
            if (!raise && (any_big || ref_unset)) {
              need_raise[r] = true;
            }
            const Few weight = ref_unset ? Few(0.0f) : fast::exp2(diff);
            const vec<half, Run> weighted = vec<half, Run>(weight * vscales);
#pragma unroll
            for (ushort i = 0; i < Run; ++i) {
              added[r] += weight[i];
            }
            *reinterpret_cast<threadgroup vec<half, Run> *>(
                scratch.weights + (simd_group * M + row) * N + Stride * j + x) = weighted;
          }
        }
      }
      if (!raise) {
#pragma unroll
        for (ushort r = 0; r < OwnRows; ++r) {
          const ushort row = y + 8u * r;
          const float eff_scale = max(largest_scale[General ? r : 0], MuseChunkLeastValueScale);
          if (row < part_active &&
              (need_raise[r] || added[r] * eff_scale >= MuseChunkMostWeight)) {
            atomic_fetch_or_explicit(&scratch.raised[0], 1u << row, memory_order_relaxed);
          }
        }
      }
    }

#pragma unroll
    for (ushort r = 0; r < OwnRows; ++r) {
      const float sum = muse_chunk_row_sum(added[r]);
      if (x == 0u) {
        scratch.reduced[simd_group * M + y + 8u * r] = sum;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!raise && atomic_load_explicit(&scratch.raised[0], memory_order_relaxed) != 0u) {
      return false;
    }
    if (thread_index < M) {
      float sum = scratch.sums[thread_index];
#pragma unroll
      for (ushort g = 0; g < Pages; ++g) {
        sum += scratch.reduced[g * M + thread_index];
      }
      scratch.sums[thread_index] = sum;
    }

#pragma unroll
    for (ushort p = 0; p < Pages; ++p) {
      const uint cur_page = first + p;
      if (General && cur_page >= page_end) {
        break;
      }
      const uint pb0 = cur_page * 2u;
      const uint pb1 = pb0 + 1u;
      if (!General || (pb0 >= first_active_block && pb0 < visible_blocks)) {
        const ulong v_base0 = (ulong(uint(table[pb0])) * kv_heads + kv_head) * D * BlockSize;
        auto w0 = tensor(scratch.weights + p * M * N, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v0 = tensor(value_pool + v_base0 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        pv.run(w0, v0, running);
      }
      if (!General || (pb1 >= first_active_block && pb1 < visible_blocks)) {
        const ulong v_base1 = (ulong(uint(table[pb1])) * kv_heads + kv_head) * D * BlockSize;
        auto w1 = tensor(scratch.weights + p * M * N + BlockSize, extents<int, BlockSize, M>(),
                         array<int, 2>{1, N});
        auto v1 = tensor(value_pool + v_base1 + ulong(simd_group) * 32u * BlockSize,
                         extents<int, BlockSize, 32>(), array<int, 2>{1, BlockSize});
        pv.run(w1, v1, running);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return true;
  };

  const uint plain_begin = max(whole_begin, page_begin);
  const uint plain_end = min(whole_end, page_end);
  bool raise = true;
  for (uint first = page_begin; first < page_end;) {
    const bool plain = !raise && first >= plain_begin && first + Pages <= plain_end;
    raise = !(plain ? step(first, false, false_type()) : step(first, raise, true_type()));
    if (!raise) {
      first += Pages;
    }
  }

  if (Int8Queries) {
    threadgroup_barrier(mem_flags::mem_device);
  }
  if (thread_index < M) {
    const float sum = scratch.sums[thread_index];
    const float ref = scratch.reference[thread_index];
    if (writes_rows) {
      scratch.rescale[thread_index] = sum;
    } else {
      // Base-2 reference reduced directly with `fast::exp2` in batch reduce.
      const float ref_out =
          (sum > 0.0f && ref > MuseChunkNegHugeThresh) ? ref : MuseChunkNegHuge;
      state_statistics[thread_index] = float2(ref_out, sum);
    }
  }
  if (!writes_rows) {
#pragma unroll
    for (ushort e = 0; e < M; e += Run) {
      const auto index = running.get_multidimensional_index(e);
      Few value;
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        value[i] = running[e + i];
      }
      *reinterpret_cast<device Few *>(
          state + index[1] * D + simd_group * 32u + index[0]) = value;
    }
    return;
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint query_heads = kv_heads * Group;
  const bool has_gate = (params.has_gate != 0u);
#pragma unroll
  for (ushort e = 0; e < M; e += Run) {
    const auto index = running.get_multidimensional_index(e);
    const uint row = index[1];
    if (row >= part_active) {
      continue;
    }
    const uint fused = part_first + row;
    const uint token_row = fused / Group;
    const uint q_head = kv_head * Group + (fused % Group);
    const uint col = simd_group * 32u + index[0];
    const float denom = scratch.rescale[row];
    vec<bfloat, Run> value;
#pragma unroll
    for (ushort i = 0; i < Run; ++i) {
      value[i] = bfloat(denom > 0.0f ? running[e + i] / denom : 0.0f);
    }
    if (has_gate) {
      const ulong gate_idx =
          ulong(ln.gate_row_offset + token_row) * ulong(params.gate_row_stride) +
          ulong(q_head) * D + ulong(col);
#pragma unroll
      for (ushort i = 0; i < Run; ++i) {
        const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx + i]);
        value[i] = bfloat(float(value[i]) * float(g_sig));
      }
    }
    *reinterpret_cast<device vec<bfloat, Run> *>(
        output + (ulong(ln.out_row_offset + token_row) * query_heads + q_head) * D + col) = value;
  }
}

#define MUSE_VERIFY_ATTENTION_BATCH(Name, CacheElement, Int8Queries)           \
  [[kernel, max_total_threads_per_threadgroup(128)]] void Name(                \
      device bfloat *queries [[buffer(0)]],                                    \
      device float *workspace [[buffer(1)]],                                   \
      device bfloat *output [[buffer(2)]],                                     \
      device const bfloat *gate [[buffer(3)]],                                 \
      device CacheElement *key_pool [[buffer(4)]],                             \
      device CacheElement *value_pool [[buffer(5)]],                           \
      device const float *key_scales [[buffer(6)]],                            \
      device const float *value_scales [[buffer(7)]],                          \
      constant MuseVerifyBatchParams &params [[buffer(8)]],                    \
      device const int *bt0 [[buffer(9)]],                                     \
      device const int *bt1 [[buffer(10)]],                                    \
      device const int *bt2 [[buffer(11)]],                                    \
      device const int *bt3 [[buffer(12)]],                                    \
      device const int *bt4 [[buffer(13)]],                                    \
      device const int *bt5 [[buffer(14)]],                                    \
      device const int *bt6 [[buffer(15)]],                                    \
      device const int *bt7 [[buffer(16)]],                                    \
      device const uint2 *tr0 [[buffer(17)]],                                  \
      device const uint2 *tr1 [[buffer(18)]],                                  \
      device const uint2 *tr2 [[buffer(19)]],                                  \
      device const uint2 *tr3 [[buffer(20)]],                                  \
      device const uint2 *tr4 [[buffer(21)]],                                  \
      device const uint2 *tr5 [[buffer(22)]],                                  \
      device const uint2 *tr6 [[buffer(23)]],                                  \
      device const uint2 *tr7 [[buffer(24)]],                                  \
      uint global_gid [[threadgroup_position_in_grid]],                        \
      ushort lane [[thread_index_in_simdgroup]],                               \
      ushort simd_group [[simdgroup_index_in_threadgroup]]) {                  \
    threadgroup MuseChunkScratch scratch;                                      \
    muse_verify_attention_batch_impl<CacheElement, Int8Queries>(               \
        queries, workspace, output, gate, key_pool, value_pool, key_scales,    \
        value_scales, params, bt0, bt1, bt2, bt3, bt4, bt5, bt6, bt7, tr0,     \
        tr1, tr2, tr3, tr4, tr5, tr6, tr7, scratch, global_gid, lane,          \
        simd_group);                                                           \
  }

MUSE_VERIFY_ATTENTION_BATCH(muse_verify_attention_batch_bf16_g16_d128, bfloat, false)
MUSE_VERIFY_ATTENTION_BATCH(muse_verify_attention_batch_q8_g16_d128, int8_t, false)
MUSE_VERIFY_ATTENTION_BATCH(muse_verify_attention_batch_q8q_g16_d128, int8_t, true)

// Unified solo + batched multi-lane (1..=8 lanes) FP32 split-K reducer for
// `muse_verify_attention_batch_*_g16_d128` (`M = 32`, base-2 `exp2`, fused BF16 sigmoid gate).
[[kernel, max_total_threads_per_threadgroup(128)]] void
muse_verify_attention_batch_reduce_g16_d128(
    device const float *workspace [[buffer(0)]],
    device bfloat *output [[buffer(1)]],
    device const bfloat *gate [[buffer(2)]],
    constant MuseVerifyBatchParams &params [[buffer(3)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  constexpr uint Group = 16u;
  constexpr uint D = 128u;
  constexpr uint M = 32u;
  constexpr uint N = 32u;
  constexpr uint TileRows = 2u;
  const uint kv_head = group.x;
  const uint global_fused = group.y;
  if (kv_head >= params.kv_heads || global_fused >= params.total_fused_rows ||
      thread_index >= D) {
    return;
  }

  uint lane_idx = 0u;
  for (; lane_idx < params.num_lanes; ++lane_idx) {
    const uint start = params.lanes[lane_idx].fused_row_start;
    const uint count = params.lanes[lane_idx].rows * Group;
    if (global_fused >= start && global_fused < start + count) {
      break;
    }
  }
  if (lane_idx >= params.num_lanes) {
    return;
  }
  const MuseVerifyBatchLane ln = params.lanes[lane_idx];
  const uint fused_row = global_fused - ln.fused_row_start;
  const uint total_fused = ln.rows * Group;
  const uint parts = (total_fused + M - 1u) / M;
  const uint part = fused_row / M;
  const uint local_row = fused_row % M;
  const uint part_first = part * M;
  const uint part_active = min(M, total_fused - part_first);
  const uint part_first_row = part * TileRows;
  const uint part_last_row = part_first_row + (part_active / Group) - 1u;
  const bool in_tree = (ln.has_tree != 0u);
  const uint anchor = ln.committed_tokens;
  const uint window_pos = in_tree ? anchor : (anchor + part_first_row);
  const uint visible_tokens =
      in_tree ? (anchor + ln.rows) : (anchor + part_last_row + 1u);
  const uint part_min_k =
      (params.sliding_window > 0u && window_pos + 1u > params.sliding_window)
          ? (window_pos + 1u - params.sliding_window)
          : 0u;
  const uint page_begin = part_min_k / N;
  const uint page_end = paged_prefill_pages(visible_tokens);
  const uint active_pages = page_end > page_begin ? (page_end - page_begin) : 0u;

  const uint token_row = fused_row / Group;
  const uint query_heads = params.kv_heads * Group;
  const uint q_head = kv_head * Group + (fused_row % Group);
  device bfloat *row_output =
      output + (ulong(ln.out_row_offset + token_row) * query_heads + q_head) * D;
  if (active_pages == 0u) {
    row_output[thread_index] = bfloat(0.0f);
    return;
  }
  const uint per_split = paged_prefill_pages_per_split(active_pages, ln.split_count);
  const uint written = (active_pages + per_split - 1u) / per_split;
  const ulong head_slot =
      (ulong(kv_head) * ulong(parts) + ulong(part)) * ulong(ln.split_count);

  device const float *partials = workspace + ln.partials_float_offset;
  device const float *statistics = workspace + ln.stats_float_offset;

  threadgroup float weights[PAGED_PREFILL_MAX_SPLITS];
  threadgroup float group_values[D / 32u];
  const uint lane = thread_index % 32u;
  const uint sg = thread_index / 32u;
  const ulong stat = ((head_slot + thread_index) * M + local_row) * 2u;
  const float sum_val = thread_index < written ? statistics[stat + 1u] : 0.0f;
  const float maximum =
      (thread_index < written && sum_val > 0.0f) ? statistics[stat] : MuseChunkNegHuge;
  const float group_maximum = simd_max(maximum);
  if (lane == 0u) {
    group_values[sg] = group_maximum;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float row_maximum = simd_max(lane < (D / 32u) ? group_values[lane] : MuseChunkNegHuge);
  if (thread_index < written) {
    weights[thread_index] =
        (sum_val > 0.0f && row_maximum > MuseChunkNegHugeThresh)
            ? fast::exp2(maximum - row_maximum)
            : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float numerator = 0.0f;
  float denominator = 0.0f;
  for (uint s = 0u; s < written; ++s) {
    const float w = weights[s];
    if (w > 0.0f) {
      const ulong slot = (head_slot + s) * M + local_row;
      numerator += w * partials[slot * D + thread_index];
      denominator += w * statistics[slot * 2u + 1u];
    }
  }
  bfloat out_val = bfloat(denominator > 0.0f ? numerator / denominator : 0.0f);
  if (params.has_gate != 0u) {
    const ulong gate_idx =
        ulong(ln.gate_row_offset + token_row) * ulong(params.gate_row_stride) +
        ulong(q_head) * D + ulong(thread_index);
    const bfloat g_sig = paged_prefill_sigmoid_bf16(gate[gate_idx]);
    out_val = bfloat(float(out_val) * float(g_sig));
  }
  row_output[thread_index] = out_val;
}

#include "paged_prefill_attention_inkling2.h"
