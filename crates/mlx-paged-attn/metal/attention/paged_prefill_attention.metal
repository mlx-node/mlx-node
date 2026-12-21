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
    device const float *value_scales, constant PagedPrefillParams &params,
    uint kv_head, uint token_start, uint visible_tokens, uint visible_blocks,
    uint first_active_block, uint committed_tokens, uint active_rows,
    uint thread_index) {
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
  uint limit = 0u;
  uint row_lower = 0u;
  if constexpr (Masked) {
    const uint query_row = fused_row / Group;
    const uint causal_end = committed_tokens + min(query_row, active_rows - 1) + 1;
    limit = min(visible_tokens, causal_end);
    row_lower = (params.sliding_window > 0u && causal_end > params.sliding_window)
                    ? (causal_end - params.sliding_window)
                    : 0u;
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
      const bool seen = (token + j >= row_lower) && (token + j < limit);
      score[j] = seen ? score[j] : -INFINITY;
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
      const bool seen = (token + j >= row_lower) && (token + j < limit);
      probability[j] = seen ? fast::exp(score[j] - next_max) : 0.0f;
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
        (token + 0 >= row_lower && token + 0 < limit) ? probability[0] * low_scales.x : 0.0f,
        (token + 1 >= row_lower && token + 1 < limit) ? probability[1] * low_scales.y : 0.0f,
        (token + 2 >= row_lower && token + 2 < limit) ? probability[2] * low_scales.z : 0.0f,
        (token + 3 >= row_lower && token + 3 < limit) ? probability[3] * low_scales.w : 0.0f);
    high = float4(
        (token + 4 >= row_lower && token + 4 < limit) ? probability[4] * high_scales.x : 0.0f,
        (token + 5 >= row_lower && token + 5 < limit) ? probability[5] * high_scales.y : 0.0f,
        (token + 6 >= row_lower && token + 6 < limit) ? probability[6] * high_scales.z : 0.0f,
        (token + 7 >= row_lower && token + 7 < limit) ? probability[7] * high_scales.w : 0.0f);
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
  const uint visible_tokens = committed_tokens + active_rows;
  const uint visible_blocks =
      KeysTokenMajor ? 0u : (visible_tokens + block_size - 1) / block_size;
  const uint tile_min_k =
      (params.sliding_window > 0u && committed_tokens + 1u > params.sliding_window)
          ? (committed_tokens + 1u - params.sliding_window)
          : 0u;
  const uint first_active_block = KeysTokenMajor ? 0u : (tile_min_k / block_size);
  uint first_page = 0u;
  uint last_page_excl = 0u;
  paged_prefill_active_page_range(committed_tokens, visible_tokens,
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
  const uint whole_end = committed_tokens / N;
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
      threadgroup uint4 *staged = reinterpret_cast<threadgroup uint4 *>(keys);
      // Stage the page's keys token-major: a block's (chunk, token) vectors are
      // contiguous in the pool, vector v = chunk * block_size + token.
      for (uint j = 0; j < blocks_per_page; ++j) {
        const uint logical = page * blocks_per_page + j;
        if (logical >= first_active_block && logical < visible_blocks) {
          device const uint4 *source = reinterpret_cast<device const uint4 *>(
              key_pool + (ulong(uint(table[logical])) * kv_heads + kv_head) * D * block_size);
          for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
            staged[(j * block_size + v % block_size) * Chunks + v / block_size] = source[v];
        } else {
          for (uint v = thread_index; v < vectors; v += PAGED_PREFILL_THREADS)
            staged[(j * block_size + v % block_size) * Chunks + v / block_size] = uint4(0);
        }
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
          params, kv_head, token_start, visible_tokens,
          visible_blocks, first_active_block, committed_tokens, active_rows,
          thread_index);
    } else {
      paged_prefill_page_softmax<Group, Rows, HeadDim, Quantized, Score,
                                 KeysTokenMajor, true>(
          page_score_tile, score_scale, probabilities, row_max, row_sum, previous_scale,
          rescale, table,
          KeysTokenMajor ? (key_scales + ktm_first) : key_scales,
          KeysTokenMajor ? (value_scales + ktm_first) : value_scales,
          params, kv_head, token_start, visible_tokens,
          visible_blocks, first_active_block, committed_tokens, active_rows,
          thread_index);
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
      tile.first_slot + split, scores, probabilities, keys, row_max, row_sum,
      previous_scale, rescale, thread_index);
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
  paged_prefill_active_page_range(tile.first_position,
                                  tile.first_position + tile.active_rows,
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
        key_scales, value_scales, params, output, gate, gate_params, scores,   \
        probabilities, keys, row_max, row_sum, previous_scale, &rescale,       \
        group, thread_index);                                                  \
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
        key_scales, value_scales, params, output, gate, gate_params, scores,   \
        probabilities, static_cast<threadgroup int8_t *>(nullptr), row_max,    \
        row_sum, previous_scale, &rescale, group, thread_index);               \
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

template <bool IsInt8Ktm>
inline void qwen35_qkv_prep_impl(
    device const bfloat *q_raw,
    device const bfloat *k_raw,
    device const bfloat *v_raw,
    device const bfloat *wq,
    device const bfloat *wk,
    device const int64_t *slot_mapping,
    device bfloat *q_staged,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *k_pool,
    device conditional_t<IsInt8Ktm, int8_t, bfloat> *v_pool,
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
    if constexpr (IsInt8Ktm) {
      float scale = 0.0f;
      const int8_t q_code = qwen35_qkv_prep_quantize_int8_d256(
          float(k_rot), simd_lane, simd_group, tg_reduce, scale);
      k_pool[scale_index * ulong(D) + ulong(d)] = q_code;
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
    if constexpr (IsInt8Ktm) {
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
  qwen35_qkv_prep_impl<true>(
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
  qwen35_qkv_prep_impl<false>(
      q_raw, k_raw, v_raw, wq, wk, slot_mapping, q_staged, k_pool, v_pool,
      k_scale, v_scale, params, tg_reduce, &tg_inv_rms, normed, group_id, d,
      simd_lane, simd_group);
}

#include "paged_prefill_attention_inkling2.h"
