// The target rows of a sampled DFlash2 cycle. The structure follows Splash
// runtime/metal/kernels/decode/sampling.metal (decode_sample_mass_sharded,
// decode_sample_vocabulary_search, decode_sample_vocabulary_draw) and
// runtime/ops/Sampling.cpp (Apache-2.0, see THIRD_PARTY_NOTICES): a sharded
// scan sums each row's softmax denominator; for top_k in 1..=256 one group
// per row finds the top-k tokens without sorting the vocabulary and one
// thread walks them; for top_k == 0 (unbounded vocabulary) an optional
// ascending pivot search finds the top_p/min_p cut, eight groups per row sum
// 256 token ranges, and one group per row resolves candidates and walks the
// drawn range. The law is mlx-node's (compiled_sampler_logits in
// mlx_misc_ops.cpp): log-probabilities at temperature 1, optionally the top_k
// of them in (value descending, id ascending) order, of those the nucleus
// whose ascending cumulative mass is above 1 - top_p (a tie at that edge
// keeps its larger ids), of those the ones at least min_p of the heaviest,
// then softmax at the temperature. Every reduction runs in a fixed order.
#include <metal_stdlib>
#include "abi.h"
using namespace metal;

#define ROWS_THREADS DFLASH2_ROWS_THREADS
#define ROWS_SIMDGROUPS (DFLASH2_ROWS_THREADS / 32u)
#define ROWS_PIVOTS 15u
#define ROWS_KEY_PIVOTS 4u
#define ROWS_NO_KEY 0u
#define ROWS_LOWEST_KEY 0x007fffffu
#define ROWS_ABOVE_ALL_KEY 0xffffffffu
#define ROWS_NO_TOKEN DFLASH2_ROWS_NO_TOKEN

static constexpr constant uint kArThreefryRotations[2][4] = {
    {13u, 15u, 26u, 6u},
    {17u, 29u, 16u, 24u}};

// Exact MLX Threefry2x32 (`mlx/backend/metal/kernels/random.metal`), deriving
// one independent uniform float in [0, 1) per row from the `[2]` uint32 key.
inline uint2 ar_threefry2x32(uint2 key, uint2 count) {
  const uint ks[3] = {key.x, key.y, key.x ^ key.y ^ 0x1BD11BDAu};
  uint2 v = uint2(count.x + ks[0], count.y + ks[1]);
  for (uint i = 0u; i < 5u; ++i) {
    for (uint j = 0u; j < 4u; ++j) {
      const uint r = kArThreefryRotations[i & 1u][j];
      v.x += v.y;
      v.y = (v.y << r) | (v.y >> (32u - r));
      v.y ^= v.x;
    }
    v.x += ks[(i + 1u) % 3u];
    v.y += ks[(i + 2u) % 3u] + i + 1u;
  }
  return v;
}

inline float ar_row_uniform(device const uint *rng_key, uint row_index) {
  const uint2 key = uint2(rng_key[0], rng_key[1]);
  const uint2 bits = ar_threefry2x32(key, uint2(row_index, 0u));
  // Exact 24-bit uniform in [0, 1) (2^-24 spacing, strictly < 1.0f).
  return float(bits.x >> 8u) * (1.0f / 16777216.0f);
}

template <typename LogitT>
inline float round_logit(float x) {
  return x;
}

template <>
inline float round_logit<bfloat>(float x) {
  // Pure integer IEEE-754 round-to-nearest-even to the top 16 bits (bf16).
  // Avoids emitting LLVM IR `fptrunc float -> bfloat` in chained float/bfloat
  // arithmetic, which Apple's Metal/AGX backend on macOS 27 / M5 miscompiles
  // as an fp16 (`half`) conversion reinterpreted as bf16 (e.g. 1.5f ->
  // 0x3e00 -> 0.125f).
  const uint bits = as_type<uint>(x);
  if ((bits & 0x7fffffffu) >= 0x7f800000u) {
    return x;
  }
  const uint rounding = 0x7fffu + ((bits >> 16u) & 1u);
  return as_type<float>((bits + rounding) & 0xffff0000u);
}

// Single source of truth for reading a row's logit with optional suppressed
// token masking and optional fused presence-penalty bitmap / pending token.
// When `suppressed_token == ROWS_NO_TOKEN` and `presence_penalty == 0.0f`,
// neither auxiliary buffer is dereferenced.
template <typename LogitT>
inline float load_effective_logit(
    device const LogitT *values,
    uint token,
    device const uint *presence_bitmap,
    device const uint *pending_token,
    constant Dflash2RowsMetalParams &params) {
  if (token == params.suppressed_token) {
    return -INFINITY;
  }
  float v = float(values[token]);
  if (params.presence_penalty != 0.0f) {
    bool present = false;
    if ((params.flags & DFLASH2_ROWS_HAS_PRESENCE_BITMAP) != 0u) {
      const uint word_idx = token >> 5u;
      present = (word_idx < params.presence_words) &&
                (((presence_bitmap[word_idx] >> (token & 31u)) & 1u) != 0u);
    }
    if (!present && (params.flags & DFLASH2_ROWS_HAS_PENDING_TOKEN) != 0u) {
      present = (pending_token[0] == token);
    }
    if (present) {
      // Match `apply_presence_penalty` (`mlx_array_sub_scalar`): cast penalty
      // to LogitT, subtract in LogitT precision, then widen to float.
      v = round_logit<LogitT>(v - round_logit<LogitT>(params.presence_penalty));
    }
  }
  return v;
}

template <typename LogitT>
struct DirectLogitReader {
  device const LogitT *values;

  inline float load(uint token) const {
    return float(values[token]);
  }
};

template <typename LogitT>
struct PresenceLogitReader {
  device const LogitT *values;
  device const uint *presence_bitmap;
  device const uint *pending_token;
  constant Dflash2RowsMetalParams *params;

  inline float load(uint token) const {
    return load_effective_logit(
        values, token, presence_bitmap, pending_token, *params);
  }
};

// NaN has no order and -inf no probability.
inline bool selectable(float value) {
  const uint bits = as_type<uint>(value);
  return (bits & 0x7fffffffu) <= 0x7f800000u && bits != 0xff800000u;
}

// The order of the values as an unsigned key: a larger value has a larger
// key, and -0 and +0 share one. Every selectable value's key is above
// ROWS_LOWEST_KEY, the key of -inf.
inline uint logit_key(float value) {
  uint bits = as_type<uint>(value);
  bits = (bits << 1) ? bits : 0u;
  return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}
inline float key_logit(uint key) {
  return as_type<float>((key & 0x80000000u) ? key & 0x7fffffffu : ~key);
}

template <class Shares>
inline Dflash2RowsMass merge_masses(Shares shares, uint count) {
  Dflash2RowsMass total{-FLT_MAX, 0.0f, 0};
  for (uint index = 0; index < count; ++index)
    total.maximum = max(total.maximum, shares[index].maximum);
  for (uint index = 0; index < count; ++index) {
    const Dflash2RowsMass share = shares[index];
    if (share.sum > 0.0f)
      total.sum += share.sum * exp(share.maximum - total.maximum);
    total.admitted += share.admitted;
  }
  return total;
}

// One shard of each row: an online softmax per thread, combined over the
// group in a fixed order.
template <typename ReaderT>
inline void run_rows_mass(
    ReaderT reader,
    device Dflash2RowsMass *masses,
    uint vocabulary,
    uint group,
    uint shard,
    uint thread_index,
    uint lane,
    uint simd_group,
    threadgroup Dflash2RowsMass *group_masses) {
  float maximum = -FLT_MAX;
  float sum = 0.0f;
  uint admitted = 0;
  for (uint token = shard * DFLASH2_ROWS_SHARD_THREADS + thread_index;
       token < vocabulary;
       token += DFLASH2_ROWS_SHARDS * DFLASH2_ROWS_SHARD_THREADS) {
    const float value = reader.load(token);
    if (!selectable(value))
      continue;
    if (value > maximum) {
      sum = sum * exp(maximum - value) + 1.0f;
      maximum = value;
    } else {
      sum += exp(value - maximum);
    }
    ++admitted;
  }
  const float simd_maximum = simd_max(maximum);
  const float scaled = sum > 0.0f ? sum * exp(maximum - simd_maximum) : 0.0f;
  const float simd_total = simd_sum(scaled);
  const uint simd_admitted = simd_sum(admitted);
  if (lane == 0)
    group_masses[simd_group] = {simd_maximum, simd_total, simd_admitted};
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index == 0)
    masses[group] = merge_masses(group_masses, DFLASH2_ROWS_SHARD_THREADS / 32u);
}

template <typename LogitT>
kernel void dflash2_rows_mass_impl(
    device const LogitT *logits [[buffer(0)]],
    device Dflash2RowsMass *masses [[buffer(1)]],
    constant Dflash2RowsParams &params [[buffer(2)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Dflash2RowsMass group_masses[DFLASH2_ROWS_SHARD_THREADS / 32u];
  const uint row = group / DFLASH2_ROWS_SHARDS;
  const uint shard = group % DFLASH2_ROWS_SHARDS;
  run_rows_mass(
      DirectLogitReader<LogitT>{logits + ulong(row) * params.vocabulary},
      masses, params.vocabulary, group, shard, thread_index, lane, simd_group,
      group_masses);
}

template [[host_name("dflash2_rows_mass")]] [[kernel]]
decltype(dflash2_rows_mass_impl<float>) dflash2_rows_mass_impl<float>;
template [[host_name("dflash2_rows_mass_bf16")]] [[kernel]]
decltype(dflash2_rows_mass_impl<bfloat>) dflash2_rows_mass_impl<bfloat>;

template <typename LogitT>
kernel void dflash2_rows_ar_mass_impl(
    device const LogitT *logits [[buffer(0)]],
    device Dflash2RowsMass *masses [[buffer(1)]],
    constant Dflash2RowsMetalParams &params [[buffer(2)]],
    device const uint *presence_bitmap [[buffer(3)]],
    device const uint *pending_token [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Dflash2RowsMass group_masses[DFLASH2_ROWS_SHARD_THREADS / 32u];
  const uint row = group / DFLASH2_ROWS_SHARDS;
  const uint shard = group % DFLASH2_ROWS_SHARDS;
  run_rows_mass(
      PresenceLogitReader<LogitT>{
          logits + ulong(row) * params.vocabulary,
          presence_bitmap,
          pending_token,
          &params},
      masses, params.vocabulary, group, shard, thread_index, lane, simd_group,
      group_masses);
}

template [[host_name("dflash2_rows_ar_mass")]] [[kernel]]
decltype(dflash2_rows_ar_mass_impl<float>) dflash2_rows_ar_mass_impl<float>;
template [[host_name("dflash2_rows_ar_mass_bf16")]] [[kernel]]
decltype(dflash2_rows_ar_mass_impl<bfloat>) dflash2_rows_ar_mass_impl<bfloat>;

// A position in the order of the values: the tokens at or before it have a
// larger key, or the same key and an id at most last. {ROWS_NO_KEY, 0} lies
// after every token.
struct OrderBoundary {
  uint key;
  uint last;
};

template <typename ReaderT>
struct Row {
  ReaderT reader;
  uint vocabulary;
  float lse;

  inline float load(uint token) const {
    return reader.load(token);
  }

  bool at_or_before(uint key, uint token, OrderBoundary boundary) const {
    return key > boundary.key ||
           (key == boundary.key && token <= boundary.last);
  }
};

// The value order, and the order of the tokens tied at one value: a smaller
// id first, every other token ROWS_NO_KEY.
struct LogitOrder {
  bool by_logit() const { return true; }
  template <typename ReaderT>
  uint key(Row<ReaderT>, float value, uint) const { return logit_key(value); }
};
struct TieOrder {
  uint tied_key;
  bool by_logit() const { return false; }
  template <typename ReaderT>
  uint key(Row<ReaderT> row, float value, uint token) const {
    return logit_key(value) == tied_key ? row.vocabulary - token
                                        : ROWS_NO_KEY;
  }
};

// A key range [lo, hi) and the counts of the tokens with at least each end's
// key: lo's reaches the target, hi's does not.
struct Bracket {
  uint lo;
  uint hi;
  uint lo_count;
  uint hi_count;
};

struct Scratch {
  uint counts[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  uint totals[ROWS_PIVOTS];
  atomic_uint gathered;
  uint keys[ROWS_THREADS];
  uint ids[ROWS_THREADS];
  uint last;
  uint kept[DFLASH2_ROWS_MAX_TOP_K];
  float weights[DFLASH2_ROWS_MAX_TOP_K];
  float draws[DFLASH2_ROWS_MAX_TOP_K];
};

// Pivots inside [lo, hi). The tie order splits its keys evenly. In value
// order the last ROWS_KEY_PIVOTS do, so a pass keeps at most a fifth of the
// bracket's keys and a search ends within fourteen passes; the others follow
// the values' scale: geometric distances below the bracket's top while it is
// open at the bottom, even steps in value once it is not.
template <class Order>
inline void place_pivots(Order order, Bracket bracket, thread uint *pivots) {
  const ulong width = bracket.hi - bracket.lo;
  if (!order.by_logit()) {
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot)
      pivots[pivot] = bracket.lo + uint(width * (pivot + 1) / (ROWS_PIVOTS + 1));
    return;
  }
  const uint scaled = ROWS_PIVOTS - ROWS_KEY_PIVOTS;
  const float top = key_logit(bracket.hi - 1);
  const float bottom = key_logit(bracket.lo);
  const bool open = bracket.lo == ROWS_LOWEST_KEY;
  for (uint pivot = 0; pivot < scaled; ++pivot) {
    const float value =
        open ? top - 0.5f * exp2(float(scaled - 1 - pivot))
             : bottom + (top - bottom) * float(pivot + 1) / float(scaled + 1);
    pivots[pivot] = clamp(logit_key(value), bracket.lo, bracket.hi - 1);
  }
  for (uint pivot = 0; pivot < ROWS_KEY_PIVOTS; ++pivot)
    pivots[scaled + pivot] =
        bracket.lo + uint(width * (pivot + 1) / (ROWS_KEY_PIVOTS + 1));
}

// The count of the selectable tokens whose keys are at least each pivot's,
// summed per thread in token order and then over the group in a fixed order.
template <typename ReaderT, class Order>
inline void measure_pivots(Row<ReaderT> row, Order order, thread const uint *pivots,
                           threadgroup Scratch &scratch, uint thread_index,
                           uint lane, uint simd_group) {
  uint counts[ROWS_PIVOTS];
  uint lowest = pivots[0];
  for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
    counts[pivot] = 0;
    lowest = min(lowest, pivots[pivot]);
  }
  for (uint token = thread_index; token < row.vocabulary; token += ROWS_THREADS) {
    const float raw = row.load(token);
    if (!selectable(raw))
      continue;
    const uint key = order.key(row, raw - row.lse, token);
    if (key < lowest)
      continue;
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot)
      counts[pivot] += key >= pivots[pivot] ? 1u : 0u;
  }
  for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
    const uint count = simd_sum(counts[pivot]);
    if (lane == 0)
      scratch.counts[simd_group][pivot] = count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < ROWS_PIVOTS) {
    uint count = 0;
    for (uint simd = 0; simd < ROWS_SIMDGROUPS; ++simd)
      count += scratch.counts[simd][thread_index];
    scratch.totals[thread_index] = count;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Narrows the bracket until a group can gather every token from lo up, or
// it holds a single key.
template <typename ReaderT, class Order>
inline Bracket narrow(Row<ReaderT> row, Order order, Bracket bracket, uint target,
                      threadgroup Scratch &scratch, uint thread_index,
                      uint lane, uint simd_group) {
  while (bracket.lo_count > ROWS_THREADS && bracket.hi - bracket.lo > 1) {
    uint pivots[ROWS_PIVOTS];
    place_pivots(order, bracket, pivots);
    measure_pivots(row, order, pivots, scratch, thread_index, lane, simd_group);
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      const uint count = scratch.totals[pivot];
      if (count >= target) {
        if (pivots[pivot] >= bracket.lo) {
          bracket.lo = pivots[pivot];
          bracket.lo_count = count;
        }
      } else if (pivots[pivot] > bracket.lo && pivots[pivot] < bracket.hi) {
        bracket.hi = pivots[pivot];
        bracket.hi_count = count;
      }
    }
    // Every thread reads the totals before the next pass rewrites them.
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return bracket;
}

// Gathers the selectable tokens at or before the floor whose order keys are
// at least lo, at most one per thread, and leaves them in the scratch in
// order (key descending, id ascending). Returns their count.
template <typename ReaderT, class Order>
inline uint gather(Row<ReaderT> row, Order order, uint lo, OrderBoundary floor,
                   threadgroup Scratch &scratch, uint thread_index) {
  if (thread_index == 0)
    atomic_store_explicit(&scratch.gathered, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint token = thread_index; token < row.vocabulary; token += ROWS_THREADS) {
    const float raw = row.load(token);
    if (!selectable(raw))
      continue;
    const float value = raw - row.lse;
    const uint key = order.key(row, value, token);
    if (key < lo || !row.at_or_before(logit_key(value), token, floor))
      continue;
    const uint slot =
        atomic_fetch_add_explicit(&scratch.gathered, 1u, memory_order_relaxed);
    if (slot < ROWS_THREADS) {
      scratch.keys[slot] = key;
      scratch.ids[slot] = token;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint gathered =
      min(atomic_load_explicit(&scratch.gathered, memory_order_relaxed),
          ROWS_THREADS);
  uint key = 0;
  uint id = 0;
  uint rank = 0;
  if (thread_index < gathered) {
    key = scratch.keys[thread_index];
    id = scratch.ids[thread_index];
    for (uint other = 0; other < gathered; ++other) {
      const uint other_key = scratch.keys[other];
      rank += other_key > key ||
                      (other_key == key &&
                       scratch.ids[other] < id)
                  ? 1u
                  : 0u;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < gathered) {
    scratch.keys[rank] = key;
    scratch.ids[rank] = id;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return gathered;
}

// The first draft candidate of `token` with mass, as the host lookup reads it.
inline float candidate_probability(device const int *ids,
                                   device const float *probabilities,
                                   uint count, int token) {
  for (uint index = 0; index < count; ++index)
    if (ids[index] == token && probabilities[index] > 0.0f)
      return probabilities[index];
  return 0.0f;
}

// One thread walks the row's `count` top-k tokens, in order in the scratch:
// the nucleus, the min_p cut, the distribution, the draft token's target and
// draft probabilities, and the row's draw: from the residual (target less
// draft, never below zero) after a draft token, the target's heaviest token
// when the residual has no mass, and from the target itself on the row that
// follows the whole draft. A row that keeps no token records NaN and no token.
inline void decide_row(uint count, uint row_index,
                       device const int *draft_ids,
                       device const int *candidate_ids,
                       device const float *candidate_probabilities,
                       float uniform, device float *record,
                       constant Dflash2RowsParams &params,
                       threadgroup Scratch &scratch) {
  float cumulative = 0.0f;
  for (uint end = count; end > 0;) {
    uint begin = end - 1;
    while (begin > 0 && scratch.keys[begin - 1] == scratch.keys[end - 1])
      --begin;
    for (uint index = begin; index < end; ++index) {
      cumulative += exp(key_logit(scratch.keys[index]));
      scratch.kept[index] = (params.filters & DFLASH2_ROWS_TOP_P) == 0u ||
                                    cumulative > params.top_p_threshold
                                ? 1u
                                : 0u;
    }
    end = begin;
  }
  uint first = count;
  for (uint index = count; index > 0; --index)
    first = scratch.kept[index - 1] ? index - 1 : first;
  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && first < count) {
    const float limit = key_logit(scratch.keys[first]) + log(params.min_p);
    for (uint index = first + 1; index < count; ++index)
      if (key_logit(scratch.keys[index]) < limit)
        scratch.kept[index] = 0;
  }
  float peak = -INFINITY;
  uint kept = 0;
  for (uint index = 0; index < count; ++index)
    if (scratch.kept[index]) {
      peak = max(peak, key_logit(scratch.keys[index]) * params.inverse_temperature);
      ++kept;
    }
  if (kept == 0) {
    record[0] = as_type<float>(0x7fc00000u);
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  float total = 0.0f;
  for (uint index = 0; index < count; ++index) {
    const float weight =
        scratch.kept[index]
            ? exp(key_logit(scratch.keys[index]) * params.inverse_temperature - peak)
            : 0.0f;
    scratch.weights[index] = weight;
    total += weight;
  }
  for (uint index = 0; index < count; ++index)
    scratch.weights[index] /= total;

  const bool drafted = row_index < params.drafted_rows &&
                       ((params.filters & DFLASH2_ROWS_BONUS_SENTINEL) == 0u ||
                        draft_ids[row_index] >= 0);
  device const int *candidates =
      candidate_ids + ulong(row_index) * params.candidates;
  device const float *probabilities =
      candidate_probabilities + ulong(row_index) * params.candidates;
  float target_probability = 0.0f;
  float draft_probability = 0.0f;
  if (drafted) {
    const int draft = draft_ids[row_index];
    for (uint index = 0; index < count; ++index)
      if (int(scratch.ids[index]) == draft) {
        target_probability = scratch.weights[index];
        break;
      }
    draft_probability =
        candidate_probability(candidates, probabilities, params.candidates, draft);
  }
  float mass = 0.0f;
  for (uint index = 0; index < count; ++index) {
    float weight = scratch.weights[index];
    if (drafted)
      weight = max(weight - candidate_probability(candidates, probabilities,
                                                  params.candidates,
                                                  int(scratch.ids[index])),
                   0.0f);
    scratch.draws[index] = weight;
    mass += weight;
  }
  uint token = ROWS_NO_TOKEN;
  if (mass > 0.0f && mass < INFINITY) {
    // Rounding may leave the target unreached: the last token with weight.
    const float target = uniform * mass;
    float walked = 0.0f;
    for (uint index = 0; index < count; ++index) {
      if (!(scratch.draws[index] > 0.0f))
        continue;
      token = scratch.ids[index];
      walked += scratch.draws[index];
      if (walked > target)
        break;
    }
  } else {
    uint best = first;
    for (uint index = first + 1; index < count; ++index)
      if (scratch.weights[index] > scratch.weights[best] ||
          (scratch.weights[index] == scratch.weights[best] &&
           scratch.ids[index] < scratch.ids[best]))
        best = index;
    token = scratch.ids[best];
  }
  record[0] = target_probability;
  record[1] = draft_probability;
  record[2] = token == ROWS_NO_TOKEN ? -1.0f : float(token);
  record[3] = float(kept);
}

// One group per row.
template <typename LogitT>
kernel void dflash2_rows_select_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const int *draft_ids [[buffer(2)]],
    device const int *candidate_ids [[buffer(3)]],
    device const float *candidate_probabilities [[buffer(4)]],
    device const float *uniforms [[buffer(5)]],
    device float *records [[buffer(6)]],
    constant Dflash2RowsParams &params [[buffer(7)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Scratch scratch;
  const Dflash2RowsMass merged = merge_masses(
      masses + ulong(row_index) * DFLASH2_ROWS_SHARDS, DFLASH2_ROWS_SHARDS);
  const Row<DirectLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary},
      params.vocabulary,
      merged.maximum + log(merged.sum)};
  const OrderBoundary all{ROWS_NO_KEY, 0};
  uint count = 0;
  if (merged.admitted > 0 && merged.admitted <= params.top_k) {
    count = gather(row, LogitOrder{}, ROWS_LOWEST_KEY, all, scratch, thread_index);
  } else if (merged.admitted > 0) {
    Bracket bracket{ROWS_LOWEST_KEY, logit_key(merged.maximum - row.lse) + 1,
                    merged.admitted, 0};
    bracket = narrow(row, LogitOrder{}, bracket, params.top_k, scratch,
                     thread_index, lane, simd_group);
    if (bracket.lo_count <= ROWS_THREADS) {
      count = min(gather(row, LogitOrder{}, bracket.lo, all, scratch, thread_index),
                  params.top_k);
    } else {
      // More tokens tie at the last kept value than a group gathers: the
      // row keeps the first of them by id.
      const uint need = params.top_k - bracket.hi_count;
      const TieOrder tie{bracket.lo};
      Bracket tied{1, row.vocabulary + 1, bracket.lo_count - bracket.hi_count, 0};
      tied = narrow(row, tie, tied, need, scratch, thread_index, lane, simd_group);
      gather(row, tie, tied.lo, all, scratch, thread_index);
      if (thread_index == 0)
        scratch.last = scratch.ids[need - 1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const OrderBoundary end{bracket.lo, scratch.last};
      count = min(gather(row, LogitOrder{}, bracket.lo, end, scratch, thread_index),
                  params.top_k);
    }
  }
  if (thread_index != 0)
    return;
  device float *record = records + ulong(row_index) * DFLASH2_ROWS_RECORD;
  if (count == 0) {
    record[0] = as_type<float>(0x7fc00000u);
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  decide_row(count, row_index, draft_ids, candidate_ids, candidate_probabilities,
             uniforms[row_index], record, params, scratch);
}

template [[host_name("dflash2_rows_select")]] [[kernel]]
decltype(dflash2_rows_select_impl<float>) dflash2_rows_select_impl<float>;
template [[host_name("dflash2_rows_select_bf16")]] [[kernel]]
decltype(dflash2_rows_select_impl<bfloat>) dflash2_rows_select_impl<bfloat>;

// Direct AR top-k (1..=256) selection: one 1024-thread group per row, GPU
// Threefry2x32 uniform draw from `[2]` uint32 key, optional fused presence
// bitmap / pending token / suppressed token, direct `[rows]` uint32 output
// (clamping ROWS_NO_TOKEN -> 0u to match `mlx_compiled_sample_full`).
template <typename LogitT>
kernel void dflash2_rows_ar_select_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const uint *rng_key [[buffer(2)]],
    device const uint *presence_bitmap [[buffer(3)]],
    device const uint *pending_token [[buffer(4)]],
    device uint *drawn_tokens [[buffer(5)]],
    constant Dflash2RowsMetalParams &params [[buffer(6)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Scratch scratch;
  const Dflash2RowsMass merged = merge_masses(
      masses + ulong(row_index) * DFLASH2_ROWS_SHARDS, DFLASH2_ROWS_SHARDS);
  const float lse = merged.maximum + log(merged.sum);
  const Row<PresenceLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary,
       presence_bitmap,
       pending_token,
       &params},
      params.vocabulary,
      lse};
  const OrderBoundary all{ROWS_NO_KEY, 0};
  uint count = 0;
  if (merged.admitted > 0 && isfinite(lse)) {
    if (merged.admitted <= params.top_k) {
      count = gather(row, LogitOrder{}, ROWS_LOWEST_KEY, all, scratch, thread_index);
    } else {
      Bracket bracket{ROWS_LOWEST_KEY, logit_key(merged.maximum - row.lse) + 1,
                      merged.admitted, 0};
      bracket = narrow(row, LogitOrder{}, bracket, params.top_k, scratch,
                       thread_index, lane, simd_group);
      if (bracket.lo_count <= ROWS_THREADS) {
        count = min(gather(row, LogitOrder{}, bracket.lo, all, scratch, thread_index),
                    params.top_k);
      } else {
        const uint need = params.top_k - bracket.hi_count;
        const TieOrder tie{bracket.lo};
        Bracket tied{1, row.vocabulary + 1, bracket.lo_count - bracket.hi_count, 0};
        tied = narrow(row, tie, tied, need, scratch, thread_index, lane, simd_group);
        gather(row, tie, tied.lo, all, scratch, thread_index);
        if (thread_index == 0)
          scratch.last = scratch.ids[need - 1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const OrderBoundary end{bracket.lo, scratch.last};
        count = min(gather(row, LogitOrder{}, bracket.lo, end, scratch, thread_index),
                    params.top_k);
      }
    }
  }
  if (thread_index != 0)
    return;
  if (count == 0) {
    drawn_tokens[row_index] = 0u;
    return;
  }
  float cumulative = 0.0f;
  for (uint end = count; end > 0;) {
    uint begin = end - 1;
    while (begin > 0 && scratch.keys[begin - 1] == scratch.keys[end - 1])
      --begin;
    for (uint index = begin; index < end; ++index) {
      cumulative += exp(key_logit(scratch.keys[index]));
      scratch.kept[index] = (params.filters & DFLASH2_ROWS_TOP_P) == 0u ||
                                    cumulative > params.top_p_threshold
                                ? 1u
                                : 0u;
    }
    end = begin;
  }
  uint first = count;
  for (uint index = count; index > 0; --index)
    first = scratch.kept[index - 1] ? index - 1 : first;
  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && first < count) {
    const float limit = key_logit(scratch.keys[first]) + log(params.min_p);
    for (uint index = first + 1; index < count; ++index)
      if (key_logit(scratch.keys[index]) < limit)
        scratch.kept[index] = 0;
  }
  float peak = -INFINITY;
  uint kept = 0;
  for (uint index = 0; index < count; ++index)
    if (scratch.kept[index]) {
      peak = max(peak, key_logit(scratch.keys[index]) * params.inverse_temperature);
      ++kept;
    }
  if (kept == 0) {
    drawn_tokens[row_index] = 0u;
    return;
  }
  float total = 0.0f;
  for (uint index = 0; index < count; ++index) {
    const float weight =
        scratch.kept[index]
            ? exp(key_logit(scratch.keys[index]) * params.inverse_temperature - peak)
            : 0.0f;
    scratch.weights[index] = weight;
    total += weight;
  }
  uint token = ROWS_NO_TOKEN;
  if (total > 0.0f && total < INFINITY) {
    const float uniform = ar_row_uniform(rng_key, row_index);
    const float target = uniform * total;
    float walked = 0.0f;
    for (uint index = 0; index < count; ++index) {
      if (!(scratch.weights[index] > 0.0f))
        continue;
      token = scratch.ids[index];
      walked += scratch.weights[index];
      if (walked > target)
        break;
    }
  } else {
    uint best = first;
    for (uint index = first + 1; index < count; ++index)
      if (scratch.kept[index] &&
          (scratch.keys[index] > scratch.keys[best] ||
           (scratch.keys[index] == scratch.keys[best] &&
            scratch.ids[index] < scratch.ids[best])))
        best = index;
    token = scratch.ids[best];
  }
  drawn_tokens[row_index] = token == ROWS_NO_TOKEN ? 0u : token;
}

template [[host_name("dflash2_rows_ar_select")]] [[kernel]]
decltype(dflash2_rows_ar_select_impl<float>) dflash2_rows_ar_select_impl<float>;
template [[host_name("dflash2_rows_ar_select_bf16")]] [[kernel]]
decltype(dflash2_rows_ar_select_impl<bfloat>) dflash2_rows_ar_select_impl<bfloat>;

// ---------------------------------------------------------------------------
// Full-vocabulary (top_k == 0) path: up to V = 1 << 24 without sorting the
// vocabulary. Follows Splash runtime/metal/kernels/decode/sampling.metal
// (decode_sample_vocabulary_search, decode_sample_vocabulary_draw, Apache-2.0)
// under mlx-node's filter law: ascending (key asc, id asc) cumulative top_p
// cut (ties keep larger ids), then min_p against the heaviest kept logprob,
// then softmax at temperature and residual / target draw over 256 ranges.
// ---------------------------------------------------------------------------

inline uint full_range_tokens(uint vocabulary) {
  return ((vocabulary + DFLASH2_ROWS_FULL_RANGES * 32u - 1u) /
          (DFLASH2_ROWS_FULL_RANGES * 32u)) *
         32u;
}

inline bool keeps_rule(uint key, uint token, Dflash2RowsRule rule) {
  return key > rule.key ||
         (key == rule.key && token >= rule.first_id && token <= rule.last_id);
}

struct FullRowMeta {
  float maximum;
  float lse;
  float peak;
  uint filtered;
  Dflash2RowsRule rule;
};

template <typename ParamsT>
inline FullRowMeta load_full_row_meta(device const Dflash2RowsMass *masses,
                                      device const Dflash2RowsRule *rules,
                                      uint row_index,
                                      constant ParamsT &params) {
  const Dflash2RowsMass merged = merge_masses(
      masses + ulong(row_index) * DFLASH2_ROWS_SHARDS, DFLASH2_ROWS_SHARDS);
  if (merged.admitted == 0u) {
    return {merged.maximum, 0.0f, 0.0f, 1u, {ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u}};
  }
  const bool has_rules = (params.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
  const bool has_min_p = (params.filters & DFLASH2_ROWS_MIN_P) != 0u;
  if (!has_rules && !has_min_p) {
    const float peak = merged.maximum * params.inverse_temperature;
    return {merged.maximum, 0.0f, peak, 0u, {ROWS_NO_KEY, 0u, 0xffffffffu, 0u}};
  }
  const float lse = merged.maximum + log(merged.sum);
  if (!isfinite(lse)) {
    return {merged.maximum, lse, 0.0f, 1u, {ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u}};
  }
  const float max_lp = merged.maximum - lse;
  const float peak = max_lp * params.inverse_temperature;
  Dflash2RowsRule rule;
  if (has_rules) {
    rule = rules[row_index];
  } else {
    // min_p only with min_p <= 1.0f: keep lp >= max_lp + log(min_p).
    const float limit = max_lp + log(params.min_p);
    rule = {logit_key(limit), 0u, 0xffffffffu, 0u};
  }
  return {merged.maximum, lse, peak, 1u, rule};
}

template <typename ReaderT>
struct FullRow {
  ReaderT reader;
  uint vocabulary;
  FullRowMeta meta;
  float inverse_temperature;

  inline float load(uint token) const {
    return reader.load(token);
  }

  bool is_kept(float raw, uint token, thread float &weight) const {
#pragma clang fp contract(off)
    if (!selectable(raw)) {
      weight = 0.0f;
      return false;
    }
    if (meta.filtered == 0u) {
      // Match mlx_compiled_sampling_distribution's no-filter path
      // (`scaled = logits * inv_T; softmax(scaled)`) without FMA contraction
      // so the exponent argument is bit-identical and avoids amplifying
      // `(raw - max)` subtraction error at small temperatures. Fall back to
      // `(raw - max) * inv_T` only if `maximum * inv_T` overflows f32.
      const float scaled = raw * inverse_temperature;
      const float delta = isfinite(meta.peak)
                              ? scaled - meta.peak
                              : (raw - meta.maximum) * inverse_temperature;
      weight = exp(delta);
      return true;
    }
    const float lp = raw - meta.lse;
    const uint key = logit_key(lp);
    if (!keeps_rule(key, token, meta.rule)) {
      weight = 0.0f;
      return false;
    }
    const float scaled = lp * inverse_temperature;
    weight = exp(scaled - meta.peak);
    return true;
  }
};

// Ascending key bracket [lo, hi) for top_p search: below_mass(lo) <= threshold
// and (hi == max_key + 1 or below_mass(hi) > threshold).
struct AscBracket {
  uint lo;
  uint hi;
  uint lo_count;
  uint hi_count;
  float lo_mass;
};

struct FullSearchScratch {
  uint counts[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  float masses[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  uint total_counts[ROWS_PIVOTS];
  float total_masses[ROWS_PIVOTS];
  atomic_uint gathered;
  uint keys[ROWS_THREADS];
  uint ids[ROWS_THREADS];
  Dflash2RowsRule rule;
};

// Pivots inside [lo, hi) for ascending top_p search: 10 value-scaled pivots,
// 1 pivot at (hi - 1) so flat and top-1-dominant rows finish in 1 pass, and
// ROWS_KEY_PIVOTS evenly spaced key pivots so width shrinks by >= 5x per pass.
inline void place_pivots_asc(AscBracket bracket, thread uint *pivots) {
  const ulong width = bracket.hi - bracket.lo;
  const uint scaled = ROWS_PIVOTS - ROWS_KEY_PIVOTS - 1u;
  const float top = key_logit(bracket.hi - 1u);
  const float bottom = key_logit(bracket.lo);
  const bool open = bracket.lo == ROWS_LOWEST_KEY;
  for (uint pivot = 0; pivot < scaled; ++pivot) {
    const float value =
        open ? top - 0.5f * exp2(float(scaled - 1u - pivot))
             : bottom + (top - bottom) * float(pivot + 1u) / float(scaled + 1u);
    pivots[pivot] = clamp(logit_key(value), bracket.lo, bracket.hi - 1u);
  }
  pivots[scaled] = bracket.hi - 1u;
  for (uint pivot = 0; pivot < ROWS_KEY_PIVOTS; ++pivot)
    pivots[scaled + 1u + pivot] =
        bracket.lo + uint(width * (pivot + 1u) / (ROWS_KEY_PIVOTS + 1u));
}

// Count and temperature-1 probability mass of selectable tokens with key < pivot
// for each pivot in [bracket.lo, bracket.hi), adding onto bracket.lo_count /
// bracket.lo_mass in a fixed reduction order.
template <typename ReaderT>
inline void measure_pivots_below(Row<ReaderT> row, AscBracket bracket,
                                 thread const uint *pivots,
                                 threadgroup FullSearchScratch &scratch,
                                 uint thread_index, uint lane,
                                 uint simd_group) {
  uint counts[ROWS_PIVOTS];
  float masses[ROWS_PIVOTS];
  uint highest = pivots[0];
  for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
    counts[pivot] = 0u;
    masses[pivot] = 0.0f;
    highest = max(highest, pivots[pivot]);
  }
  for (uint token = thread_index; token < row.vocabulary; token += ROWS_THREADS) {
    const float raw = row.load(token);
    if (!selectable(raw))
      continue;
    const float lp = raw - row.lse;
    const uint key = logit_key(lp);
    if (key < bracket.lo || key >= highest)
      continue;
    const float weight = exp(lp);
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      const bool below = key < pivots[pivot];
      counts[pivot] += below ? 1u : 0u;
      masses[pivot] += below ? weight : 0.0f;
    }
  }
  for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
    const uint count = simd_sum(counts[pivot]);
    const float mass = simd_sum(masses[pivot]);
    if (lane == 0) {
      scratch.counts[simd_group][pivot] = count;
      scratch.masses[simd_group][pivot] = mass;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < ROWS_PIVOTS) {
    uint delta_count = 0u;
    float delta_mass = 0.0f;
    for (uint simd = 0; simd < ROWS_SIMDGROUPS; ++simd) {
      delta_count += scratch.counts[simd][thread_index];
      delta_mass += scratch.masses[simd][thread_index];
    }
    scratch.total_counts[thread_index] = bracket.lo_count + delta_count;
    scratch.total_masses[thread_index] = bracket.lo_mass + delta_mass;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename ReaderT>
inline AscBracket narrow_asc(Row<ReaderT> row, AscBracket bracket, float threshold,
                             threadgroup FullSearchScratch &scratch,
                             uint thread_index, uint lane, uint simd_group) {
  while (bracket.hi_count - bracket.lo_count > ROWS_THREADS &&
         bracket.hi - bracket.lo > 1u) {
    uint pivots[ROWS_PIVOTS];
    place_pivots_asc(bracket, pivots);
    measure_pivots_below(row, bracket, pivots, scratch, thread_index, lane,
                         simd_group);
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      const uint p = pivots[pivot];
      if (p <= bracket.lo || p >= bracket.hi)
        continue;
      const uint count = scratch.total_counts[pivot];
      const float mass = scratch.total_masses[pivot];
      if (mass <= threshold) {
        bracket.lo = p;
        bracket.lo_count = count;
        bracket.lo_mass = mass;
      } else {
        bracket.hi = p;
        bracket.hi_count = count;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  return bracket;
}

// Finds the 0-indexed `drop`-th smallest token id among the `ties` selectable
// tokens with `logit_key(raw - row.lse) == cut_key` (0 < drop < ties).
template <typename ReaderT>
inline uint find_kth_tied_id(Row<ReaderT> row, uint cut_key, uint ties, uint drop,
                             threadgroup FullSearchScratch &scratch,
                             uint thread_index, uint lane, uint simd_group) {
  uint id_lo = 0u;
  uint id_hi = row.vocabulary;
  uint lo_count = 0u;
  uint hi_count = ties;
  while (hi_count - lo_count > ROWS_THREADS && id_hi - id_lo > 1u) {
    uint pivots[ROWS_PIVOTS];
    const ulong width = id_hi - id_lo;
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot)
      pivots[pivot] = id_lo + uint(width * (pivot + 1u) / (ROWS_PIVOTS + 1u));
    uint counts[ROWS_PIVOTS];
    uint highest = pivots[0];
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      counts[pivot] = 0u;
      highest = max(highest, pivots[pivot]);
    }
    for (uint token = id_lo + thread_index; token < highest;
         token += ROWS_THREADS) {
      const float raw = row.load(token);
      if (!selectable(raw) || logit_key(raw - row.lse) != cut_key)
        continue;
      for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot)
        counts[pivot] += token < pivots[pivot] ? 1u : 0u;
    }
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      const uint count = simd_sum(counts[pivot]);
      if (lane == 0)
        scratch.counts[simd_group][pivot] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_index < ROWS_PIVOTS) {
      uint delta = 0u;
      for (uint simd = 0; simd < ROWS_SIMDGROUPS; ++simd)
        delta += scratch.counts[simd][thread_index];
      scratch.total_counts[thread_index] = lo_count + delta;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pivot = 0; pivot < ROWS_PIVOTS; ++pivot) {
      const uint p = pivots[pivot];
      if (p <= id_lo || p >= id_hi)
        continue;
      const uint count = scratch.total_counts[pivot];
      if (count <= drop) {
        id_lo = p;
        lo_count = count;
      } else {
        id_hi = p;
        hi_count = count;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (thread_index == 0)
    atomic_store_explicit(&scratch.gathered, 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint token = id_lo + thread_index; token < id_hi; token += ROWS_THREADS) {
    const float raw = row.load(token);
    if (!selectable(raw) || logit_key(raw - row.lse) != cut_key)
      continue;
    const uint slot =
        atomic_fetch_add_explicit(&scratch.gathered, 1u, memory_order_relaxed);
    if (slot < ROWS_THREADS)
      scratch.ids[slot] = token;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint gathered =
      min(atomic_load_explicit(&scratch.gathered, memory_order_relaxed),
          ROWS_THREADS);
  uint id = 0u;
  uint rank = 0u;
  if (thread_index < gathered) {
    id = scratch.ids[thread_index];
    for (uint other = 0; other < gathered; ++other)
      rank += scratch.ids[other] < id ? 1u : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (thread_index < gathered)
    scratch.ids[rank] = id;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint target_idx =
      gathered > 0u ? min(drop - lo_count, gathered - 1u) : 0u;
  const uint cut_id = gathered > 0u ? scratch.ids[target_idx] : id_hi;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return cut_id;
}

// One group per row: computes the exact kept-token Dflash2RowsRule for
// top_k == 0 when top_p < 1.0 or min_p > 1.0.
template <typename ReaderT, typename ParamsT>
inline void run_rows_full_search(
    ReaderT reader,
    device const Dflash2RowsMass *masses,
    device Dflash2RowsRule *rules,
    constant ParamsT &params,
    uint row_index,
    uint thread_index,
    uint lane,
    uint simd_group,
    threadgroup FullSearchScratch &scratch) {
  const Dflash2RowsMass merged = merge_masses(
      masses + ulong(row_index) * DFLASH2_ROWS_SHARDS, DFLASH2_ROWS_SHARDS);
  const float lse = merged.maximum + log(merged.sum);
  if (merged.admitted == 0u || !isfinite(lse)) {
    if (thread_index == 0)
      rules[row_index] = {ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
    return;
  }
  const Row<ReaderT> row{reader, params.vocabulary, lse};
  const float max_lp = merged.maximum - lse;
  const uint max_key = logit_key(max_lp);
  Dflash2RowsRule cut{ROWS_NO_KEY, 0u, 0xffffffffu, 0u};

  if ((params.filters & DFLASH2_ROWS_TOP_P) != 0u) {
    const float threshold = params.top_p_threshold;
    AscBracket bracket{ROWS_LOWEST_KEY, max_key + 1u, 0u, merged.admitted, 0.0f};
    bracket = narrow_asc(row, bracket, threshold, scratch, thread_index, lane,
                         simd_group);
    const uint span = bracket.hi_count - bracket.lo_count;
    if (span <= ROWS_THREADS) {
      if (thread_index == 0)
        atomic_store_explicit(&scratch.gathered, 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint token = thread_index; token < row.vocabulary;
           token += ROWS_THREADS) {
        const float raw = row.load(token);
        if (!selectable(raw))
          continue;
        const uint key = logit_key(raw - row.lse);
        if (key < bracket.lo || key >= bracket.hi)
          continue;
        const uint slot = atomic_fetch_add_explicit(&scratch.gathered, 1u,
                                                    memory_order_relaxed);
        if (slot < ROWS_THREADS) {
          scratch.keys[slot] = key;
          scratch.ids[slot] = token;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint gathered =
          min(atomic_load_explicit(&scratch.gathered, memory_order_relaxed),
              ROWS_THREADS);
      uint key = 0u;
      uint id = 0u;
      uint rank = 0u;
      if (thread_index < gathered) {
        key = scratch.keys[thread_index];
        id = scratch.ids[thread_index];
        for (uint other = 0; other < gathered; ++other) {
          const uint other_key = scratch.keys[other];
          rank += other_key < key ||
                          (other_key == key && scratch.ids[other] < id)
                      ? 1u
                      : 0u;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (thread_index < gathered) {
        scratch.keys[rank] = key;
        scratch.ids[rank] = id;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (thread_index == 0) {
        Dflash2RowsRule resolved =
            bracket.hi < max_key + 1u
                ? Dflash2RowsRule{bracket.hi, 0u, 0xffffffffu, 0u}
                : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
        float cumulative = bracket.lo_mass;
        for (uint index = 0; index < gathered; ++index) {
          cumulative += exp(key_logit(scratch.keys[index]));
          if (cumulative > threshold) {
            resolved = {scratch.keys[index], scratch.ids[index], 0xffffffffu, 0u};
            break;
          }
        }
        scratch.rule = resolved;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      cut = scratch.rule;
    } else {
      // More than ROWS_THREADS tokens tie at bracket.lo: drop the smallest ids
      // whose ascending cumulative mass stays at or below threshold.
      const uint cut_key = bracket.lo;
      const uint ties = span;
      const float weight = exp(key_logit(cut_key));
      if (!(weight > 0.0f) ||
          bracket.lo_mass + float(ties) * weight <= threshold) {
        cut = bracket.hi < max_key + 1u
                  ? Dflash2RowsRule{bracket.hi, 0u, 0xffffffffu, 0u}
                  : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
      } else {
        uint drop = uint(clamp(floor((threshold - bracket.lo_mass) / weight),
                               0.0f, float(ties - 1u)));
        while (drop + 1u < ties &&
               bracket.lo_mass + float(drop + 1u) * weight <= threshold)
          ++drop;
        while (drop > 0u &&
               bracket.lo_mass + float(drop) * weight > threshold)
          --drop;
        if (drop == 0u) {
          cut = {cut_key, 0u, 0xffffffffu, 0u};
        } else {
          const uint cut_id = find_kth_tied_id(
              row, cut_key, ties, drop, scratch, thread_index, lane, simd_group);
          cut = {cut_key, cut_id, 0xffffffffu, 0u};
        }
      }
    }
  }

  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u &&
      cut.key != ROWS_ABOVE_ALL_KEY) {
    const uint min_p_key = logit_key(max_lp + log(params.min_p));
    if (min_p_key <= max_key) {
      if (min_p_key > cut.key)
        cut = {min_p_key, 0u, 0xffffffffu, 0u};
    } else {
      // Rounded threshold strictly exceeds max_lp: compiled_min_p_fn removes
      // all tokens except sorted position 0 (the heaviest surviving token,
      // smallest id on tie).
      uint best = ROWS_NO_TOKEN;
      for (uint token = thread_index; token < row.vocabulary;
           token += ROWS_THREADS) {
        const float raw = row.load(token);
        if (!selectable(raw))
          continue;
        const uint key = logit_key(raw - row.lse);
        if (key == max_key && keeps_rule(key, token, cut)) {
          best = token;
          break;
        }
      }
      const uint simd_best = simd_min(best);
      if (lane == 0)
        scratch.counts[simd_group][0] = simd_best;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (thread_index == 0) {
        uint min_id = ROWS_NO_TOKEN;
        for (uint simd = 0; simd < ROWS_SIMDGROUPS; ++simd)
          min_id = min(min_id, scratch.counts[simd][0]);
        cut = min_id != ROWS_NO_TOKEN
                  ? Dflash2RowsRule{max_key, min_id, min_id, 0u}
                  : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
      }
    }
  }

  if (thread_index == 0)
    rules[row_index] = cut;
}

template <typename LogitT>
kernel void dflash2_rows_full_search_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device Dflash2RowsRule *rules [[buffer(2)]],
    constant Dflash2RowsParams &params [[buffer(3)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullSearchScratch scratch;
  run_rows_full_search(
      DirectLogitReader<LogitT>{logits + ulong(row_index) * params.vocabulary},
      masses, rules, params, row_index, thread_index, lane, simd_group,
      scratch);
}

template [[host_name("dflash2_rows_full_search")]] [[kernel]]
decltype(dflash2_rows_full_search_impl<float>) dflash2_rows_full_search_impl<float>;
template [[host_name("dflash2_rows_full_search_bf16")]] [[kernel]]
decltype(dflash2_rows_full_search_impl<bfloat>) dflash2_rows_full_search_impl<bfloat>;

template <typename LogitT>
kernel void dflash2_rows_ar_full_search_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device Dflash2RowsRule *rules [[buffer(2)]],
    constant Dflash2RowsMetalParams &params [[buffer(3)]],
    device const uint *presence_bitmap [[buffer(4)]],
    device const uint *pending_token [[buffer(5)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullSearchScratch scratch;
  run_rows_full_search(
      PresenceLogitReader<LogitT>{
          logits + ulong(row_index) * params.vocabulary,
          presence_bitmap,
          pending_token,
          &params},
      masses, rules, params, row_index, thread_index, lane, simd_group,
      scratch);
}

template [[host_name("dflash2_rows_ar_full_search")]] [[kernel]]
decltype(dflash2_rows_ar_full_search_impl<float>)
    dflash2_rows_ar_full_search_impl<float>;
template [[host_name("dflash2_rows_ar_full_search_bf16")]] [[kernel]]
decltype(dflash2_rows_ar_full_search_impl<bfloat>)
    dflash2_rows_ar_full_search_impl<bfloat>;

// DFLASH2_ROWS_FULL_GROUPS groups per row (256 simdgroups = 256 ranges per
// row): each simdgroup reduces one contiguous token range in fixed order.
template <typename ReaderT, typename ParamsT>
inline void run_rows_full_ranges(
    ReaderT reader,
    device const Dflash2RowsMass *masses,
    device const Dflash2RowsRule *rules,
    device Dflash2RowsRange *ranges,
    constant ParamsT &params,
    uint row_index,
    uint slice,
    uint thread_index,
    uint lane,
    uint simd_group,
    threadgroup FullRowMeta &shared_meta) {
  if (thread_index == 0)
    shared_meta = load_full_row_meta(masses, rules, row_index, params);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const FullRow<ReaderT> row{
      reader, params.vocabulary, shared_meta, params.inverse_temperature};
  const uint range_tokens = full_range_tokens(params.vocabulary);
  const uint own = slice * ROWS_SIMDGROUPS + simd_group;
  const uint begin = min(own * range_tokens, params.vocabulary);
  const uint finish = min(begin + range_tokens, params.vocabulary);

  float sum = 0.0f;
  float comp = 0.0f;
  uint last = 0u;
  uint kept = 0u;
  uint positive = 0u;
  float best_weight = -1.0f;
  uint best_id = ROWS_NO_TOKEN;
  for (uint first = begin; first < finish; first += 32u) {
    const uint token = first + lane;
    if (token >= finish)
      break;
    float weight = 0.0f;
    if (row.is_kept(row.load(token), token, weight)) {
      ++kept;
      if (weight > 0.0f) {
        const float y = weight - comp;
        const float t = sum + y;
        comp = (t - sum) - y;
        sum = t;
        ++positive;
        last = token + 1u;
      }
      if (weight > best_weight) {
        best_weight = weight;
        best_id = token;
      }
    }
  }
  const float simd_weight = simd_sum(sum);
  const uint simd_last = simd_max(last);
  const uint simd_kept = simd_sum(kept);
  const uint simd_positive = simd_sum(positive);
  const float simd_best_weight = simd_max(best_weight);
  const uint simd_best_id =
      simd_min(best_weight == simd_best_weight ? best_id : ROWS_NO_TOKEN);
  if (lane == 0) {
    ranges[ulong(row_index) * DFLASH2_ROWS_FULL_RANGES + own] = {
        simd_weight, simd_last,        simd_kept,
        simd_positive, simd_best_weight, simd_best_id};
  }
}

template <typename LogitT>
kernel void dflash2_rows_full_ranges_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const Dflash2RowsRule *rules [[buffer(2)]],
    device Dflash2RowsRange *ranges [[buffer(3)]],
    constant Dflash2RowsParams &params [[buffer(4)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullRowMeta shared_meta;
  const uint row_index = group / DFLASH2_ROWS_FULL_GROUPS;
  const uint slice = group % DFLASH2_ROWS_FULL_GROUPS;
  run_rows_full_ranges(
      DirectLogitReader<LogitT>{logits + ulong(row_index) * params.vocabulary},
      masses, rules, ranges, params, row_index, slice, thread_index, lane,
      simd_group, shared_meta);
}

template [[host_name("dflash2_rows_full_ranges")]] [[kernel]]
decltype(dflash2_rows_full_ranges_impl<float>) dflash2_rows_full_ranges_impl<float>;
template [[host_name("dflash2_rows_full_ranges_bf16")]] [[kernel]]
decltype(dflash2_rows_full_ranges_impl<bfloat>) dflash2_rows_full_ranges_impl<bfloat>;

template <typename LogitT>
kernel void dflash2_rows_ar_full_ranges_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const Dflash2RowsRule *rules [[buffer(2)]],
    device Dflash2RowsRange *ranges [[buffer(3)]],
    constant Dflash2RowsMetalParams &params [[buffer(4)]],
    device const uint *presence_bitmap [[buffer(5)]],
    device const uint *pending_token [[buffer(6)]],
    uint group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullRowMeta shared_meta;
  const uint row_index = group / DFLASH2_ROWS_FULL_GROUPS;
  const uint slice = group % DFLASH2_ROWS_FULL_GROUPS;
  run_rows_full_ranges(
      PresenceLogitReader<LogitT>{
          logits + ulong(row_index) * params.vocabulary,
          presence_bitmap,
          pending_token,
          &params},
      masses, rules, ranges, params, row_index, slice, thread_index, lane,
      simd_group, shared_meta);
}

template [[host_name("dflash2_rows_ar_full_ranges")]] [[kernel]]
decltype(dflash2_rows_ar_full_ranges_impl<float>)
    dflash2_rows_ar_full_ranges_impl<float>;
template [[host_name("dflash2_rows_ar_full_ranges_bf16")]] [[kernel]]
decltype(dflash2_rows_ar_full_ranges_impl<bfloat>)
    dflash2_rows_ar_full_ranges_impl<bfloat>;

struct FullFinalizeScratch {
  FullRowMeta meta;
  float range_weights[DFLASH2_ROWS_FULL_RANGES];
  uint range_last[DFLASH2_ROWS_FULL_RANGES];
  uint range_kept[DFLASH2_ROWS_FULL_RANGES];
  uint range_positive[DFLASH2_ROWS_FULL_RANGES];
  float range_best_weight[DFLASH2_ROWS_FULL_RANGES];
  uint range_best_id[DFLASH2_ROWS_FULL_RANGES];
  uint excluded[DFLASH2_ROWS_MAX_CANDIDATES];
  uint unique_candidates;
  uint kept_count;
  uint drawn_range;
  float drawn_target;
  uint drawn_token;
  float target_probability;
  float draft_probability;
  bool selected;
  bool excluding;
  bool empty;
};

// One 256-thread group per row: combines the 256 range totals, computes the
// draft token's target & draft probabilities and deduplicated candidate
// residuals, picks the winning token or range, and walks the single winning
// range with simdgroup 0.
template <typename LogitT>
kernel void dflash2_rows_full_finalize_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const Dflash2RowsRule *rules [[buffer(2)]],
    device const Dflash2RowsRange *ranges [[buffer(3)]],
    device const int *draft_ids [[buffer(4)]],
    device const int *candidate_ids [[buffer(5)]],
    device const float *candidate_probabilities [[buffer(6)]],
    device const float *uniforms [[buffer(7)]],
    device float *records [[buffer(8)]],
    constant Dflash2RowsParams &params [[buffer(9)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullFinalizeScratch scratch;
  if (thread_index == 0)
    scratch.meta = load_full_row_meta(masses, rules, row_index, params);
  const Dflash2RowsRange measured =
      ranges[ulong(row_index) * DFLASH2_ROWS_FULL_RANGES + thread_index];
  scratch.range_weights[thread_index] = measured.weight;
  scratch.range_last[thread_index] = measured.last;
  scratch.range_kept[thread_index] = measured.kept;
  scratch.range_positive[thread_index] = measured.positive;
  scratch.range_best_weight[thread_index] = measured.best_weight;
  scratch.range_best_id[thread_index] = measured.best_id;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const FullRow<DirectLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary},
      params.vocabulary,
      scratch.meta,
      params.inverse_temperature};
  const uint range_tokens = full_range_tokens(params.vocabulary);

  if (thread_index == 0) {
    float total = 0.0f;
    float total_comp = 0.0f;
    uint kept_count = 0u;
    float best_weight = -1.0f;
    uint best_id = ROWS_NO_TOKEN;
    for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
      const float y = scratch.range_weights[r] - total_comp;
      const float t = total + y;
      total_comp = (t - total) - y;
      total = t;
      kept_count += scratch.range_kept[r];
      const float bw = scratch.range_best_weight[r];
      const uint bid = scratch.range_best_id[r];
      if (bid != ROWS_NO_TOKEN &&
          (bw > best_weight || (bw == best_weight && bid < best_id))) {
        best_weight = bw;
        best_id = bid;
      }
    }
    scratch.kept_count = kept_count;
    scratch.selected = false;
    scratch.excluding = false;
    scratch.unique_candidates = 0u;
    scratch.target_probability = 0.0f;
    scratch.draft_probability = 0.0f;
    scratch.drawn_token = ROWS_NO_TOKEN;
    scratch.drawn_range = 0u;
    scratch.drawn_target = 0.0f;

    if (kept_count == 0u || !(total > 0.0f) || !(total < INFINITY)) {
      scratch.selected = true;
      scratch.empty = true;
    } else {
      scratch.empty = false;
      const bool drafted = row_index < params.drafted_rows &&
                           ((params.filters & DFLASH2_ROWS_BONUS_SENTINEL) == 0u ||
                            draft_ids[row_index] >= 0);
      const float uniform = uniforms[row_index];
      float target_weight = uniform * total;
      bool need_range_walk = true;

      if (drafted) {
        device const int *candidates =
            candidate_ids + ulong(row_index) * params.candidates;
        device const float *probabilities =
            candidate_probabilities + ulong(row_index) * params.candidates;
        const int draft = draft_ids[row_index];
        if (draft >= 0 && uint(draft) < params.vocabulary) {
          float w = 0.0f;
          row.is_kept(row.load(uint(draft)), uint(draft), w);
          scratch.target_probability = w / total;
        }
        scratch.draft_probability = candidate_probability(
            candidates, probabilities, params.candidates, draft);

        // Deduplicate candidates using the same first-positive-slot rule as
        // candidate_probability so each token's weight is subtracted at most
        // once from its range.
        uint unique_count = 0u;
        float cand_res[DFLASH2_ROWS_MAX_CANDIDATES];
        float inside_mass = 0.0f;
        for (uint i = 0; i < params.candidates; ++i) {
          const int id = candidates[i];
          const float q = probabilities[i];
          if (id < 0 || uint(id) >= params.vocabulary || !(q > 0.0f))
            continue;
          bool dup = false;
          for (uint prev = 0; prev < unique_count; ++prev) {
            if (scratch.excluded[prev] == uint(id)) {
              dup = true;
              break;
            }
          }
          if (dup)
            continue;
          const uint token = uint(id);
          float w = 0.0f;
          row.is_kept(row.load(token), token, w);
          if (w > 0.0f) {
            const uint r = token / range_tokens;
            scratch.range_weights[r] = max(scratch.range_weights[r] - w, 0.0f);
            if (scratch.range_positive[r] > 0u) {
              --scratch.range_positive[r];
              if (scratch.range_positive[r] == 0u)
                scratch.range_weights[r] = 0.0f;
            }
          }
          scratch.excluded[unique_count] = token;
          const float res = max(w / total - q, 0.0f);
          cand_res[unique_count] = res;
          inside_mass += res;
          ++unique_count;
        }
        scratch.unique_candidates = unique_count;
        scratch.excluding = unique_count > 0u;

        float outside_weight = 0.0f;
        for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r)
          outside_weight += scratch.range_weights[r];
        const float outside_mass = outside_weight / total;
        const float residual_mass = inside_mass + outside_mass;

        if (!(residual_mass > 0.0f) || !(residual_mass < INFINITY)) {
          // Residual has no mass: fall back to the target's heaviest token.
          scratch.selected = true;
          scratch.drawn_token = best_id;
          need_range_walk = false;
        } else {
          const float point = uniform * residual_mass;
          float walked = 0.0f;
          uint last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
          for (uint i = 0; i < unique_count; ++i) {
            if (!(cand_res[i] > 0.0f))
              continue;
            last_cand = i;
            walked += cand_res[i];
            if (walked > point) {
              scratch.selected = true;
              scratch.drawn_token = scratch.excluded[i];
              need_range_walk = false;
              break;
            }
          }
          if (need_range_walk) {
            if (!(outside_weight > 0.0f)) {
              scratch.selected = true;
              scratch.drawn_token =
                  last_cand < DFLASH2_ROWS_MAX_CANDIDATES
                      ? scratch.excluded[last_cand]
                      : best_id;
              need_range_walk = false;
            } else {
              target_weight = max(point - walked, 0.0f) * total;
            }
          }
        }
      }

      if (need_range_walk) {
        float cumulative = 0.0f;
        uint range_drawn = DFLASH2_ROWS_FULL_RANGES;
        float range_target = 0.0f;
        for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
          const float rw = scratch.range_weights[r];
          if (!(rw > 0.0f))
            continue;
          range_drawn = r;
          range_target = target_weight - cumulative;
          cumulative += rw;
          if (cumulative > target_weight)
            break;
        }
        if (range_drawn < DFLASH2_ROWS_FULL_RANGES) {
          scratch.drawn_range = range_drawn;
          scratch.drawn_target = range_target;
          scratch.drawn_token =
              !scratch.excluding && scratch.range_last[range_drawn] > 0u
                  ? scratch.range_last[range_drawn] - 1u
                  : best_id;
        } else {
          scratch.selected = true;
          scratch.drawn_token = best_id;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0 && !scratch.selected) {
    const uint walked = scratch.drawn_range;
    const uint walk_begin = min(walked * range_tokens, row.vocabulary);
    const uint walk_finish = min(walk_begin + range_tokens, row.vocabulary);
    const float target = scratch.drawn_target;
    const bool excluding = scratch.excluding;
    const uint unique_count = scratch.unique_candidates;
    float cumulative = 0.0f;
    uint last = 0u;
    bool hit_found = false;
    for (uint first = walk_begin; first < walk_finish && !hit_found;
         first += 32u) {
      const uint token = first + lane;
      bool excluded = false;
      if (excluding && token < walk_finish) {
        for (uint i = 0; i < unique_count; ++i)
          excluded = excluded || scratch.excluded[i] == token;
      }
      float weight = 0.0f;
      if (token < walk_finish && !excluded)
        row.is_kept(row.load(token), token, weight);
      last = max(last, simd_max(weight > 0.0f ? token + 1u : 0u));
      const float prefix = simd_prefix_inclusive_sum(weight);
      const uint hit =
          simd_min(weight > 0.0f && cumulative + prefix > target ? lane : 32u);
      if (hit < 32u) {
        if (lane == 0)
          scratch.drawn_token = first + hit;
        hit_found = true;
      }
      cumulative += simd_broadcast(prefix, 31);
    }
    if (!hit_found && lane == 0 && last > 0u)
      scratch.drawn_token = last - 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index != 0)
    return;
  device float *record = records + ulong(row_index) * DFLASH2_ROWS_RECORD;
  if (scratch.empty) {
    record[0] = as_type<float>(0x7fc00000u);
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  record[0] = scratch.target_probability;
  record[1] = scratch.draft_probability;
  record[2] =
      scratch.drawn_token == ROWS_NO_TOKEN ? -1.0f : float(scratch.drawn_token);
  record[3] = float(scratch.kept_count);
}

template [[host_name("dflash2_rows_full_finalize")]] [[kernel]]
decltype(dflash2_rows_full_finalize_impl<float>) dflash2_rows_full_finalize_impl<float>;
template [[host_name("dflash2_rows_full_finalize_bf16")]] [[kernel]]
decltype(dflash2_rows_full_finalize_impl<bfloat>) dflash2_rows_full_finalize_impl<bfloat>;

struct ArFullFinalizeScratch {
  FullRowMeta meta;
  float range_weights[DFLASH2_ROWS_FULL_RANGES];
  uint range_last[DFLASH2_ROWS_FULL_RANGES];
  uint range_kept[DFLASH2_ROWS_FULL_RANGES];
  float range_best_weight[DFLASH2_ROWS_FULL_RANGES];
  uint range_best_id[DFLASH2_ROWS_FULL_RANGES];
  uint drawn_range;
  float drawn_target;
  uint drawn_token;
  bool selected;
  bool empty;
};

// Direct AR full-vocabulary (top_k == 0) finalize: one 256-thread group per
// row, GPU Threefry2x32 uniform draw from `[2]` uint32 key, optional fused
// presence bitmap / pending token / suppressed token, direct `[rows]` uint32
// output (clamping ROWS_NO_TOKEN -> 0u to match `mlx_compiled_sample_full`).
template <typename LogitT>
kernel void dflash2_rows_ar_full_finalize_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const Dflash2RowsRule *rules [[buffer(2)]],
    device const Dflash2RowsRange *ranges [[buffer(3)]],
    device const uint *rng_key [[buffer(4)]],
    device const uint *presence_bitmap [[buffer(5)]],
    device const uint *pending_token [[buffer(6)]],
    device uint *drawn_tokens [[buffer(7)]],
    constant Dflash2RowsMetalParams &params [[buffer(8)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup ArFullFinalizeScratch scratch;
  if (thread_index == 0)
    scratch.meta = load_full_row_meta(masses, rules, row_index, params);
  const Dflash2RowsRange measured =
      ranges[ulong(row_index) * DFLASH2_ROWS_FULL_RANGES + thread_index];
  scratch.range_weights[thread_index] = measured.weight;
  scratch.range_last[thread_index] = measured.last;
  scratch.range_kept[thread_index] = measured.kept;
  scratch.range_best_weight[thread_index] = measured.best_weight;
  scratch.range_best_id[thread_index] = measured.best_id;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const FullRow<PresenceLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary,
       presence_bitmap,
       pending_token,
       &params},
      params.vocabulary,
      scratch.meta,
      params.inverse_temperature};
  const uint range_tokens = full_range_tokens(params.vocabulary);

  if (thread_index == 0) {
    float total = 0.0f;
    float total_comp = 0.0f;
    uint kept_count = 0u;
    float best_weight = -1.0f;
    uint best_id = ROWS_NO_TOKEN;
    for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
      const float y = scratch.range_weights[r] - total_comp;
      const float t = total + y;
      total_comp = (t - total) - y;
      total = t;
      kept_count += scratch.range_kept[r];
      const float bw = scratch.range_best_weight[r];
      const uint bid = scratch.range_best_id[r];
      if (bid != ROWS_NO_TOKEN &&
          (bw > best_weight || (bw == best_weight && bid < best_id))) {
        best_weight = bw;
        best_id = bid;
      }
    }
    scratch.selected = false;
    scratch.drawn_token = ROWS_NO_TOKEN;
    scratch.drawn_range = 0u;
    scratch.drawn_target = 0.0f;

    if (kept_count == 0u || !(total > 0.0f) || !(total < INFINITY)) {
      scratch.selected = true;
      scratch.empty = true;
    } else {
      scratch.empty = false;
      const float uniform = ar_row_uniform(rng_key, row_index);
      const float target_weight = uniform * total;
      float cumulative = 0.0f;
      uint range_drawn = DFLASH2_ROWS_FULL_RANGES;
      float range_target = 0.0f;
      for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
        const float rw = scratch.range_weights[r];
        if (!(rw > 0.0f))
          continue;
        range_drawn = r;
        range_target = target_weight - cumulative;
        cumulative += rw;
        if (cumulative > target_weight)
          break;
      }
      if (range_drawn < DFLASH2_ROWS_FULL_RANGES) {
        scratch.drawn_range = range_drawn;
        scratch.drawn_target = range_target;
        scratch.drawn_token =
            scratch.range_last[range_drawn] > 0u
                ? scratch.range_last[range_drawn] - 1u
                : best_id;
      } else {
        scratch.selected = true;
        scratch.drawn_token = best_id;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0 && !scratch.selected) {
    const uint walked = scratch.drawn_range;
    const uint walk_begin = min(walked * range_tokens, row.vocabulary);
    const uint walk_finish = min(walk_begin + range_tokens, row.vocabulary);
    const float target = scratch.drawn_target;
    float cumulative = 0.0f;
    uint last = 0u;
    bool hit_found = false;
    for (uint first = walk_begin; first < walk_finish && !hit_found;
         first += 32u) {
      const uint token = first + lane;
      float weight = 0.0f;
      if (token < walk_finish)
        row.is_kept(row.load(token), token, weight);
      last = max(last, simd_max(weight > 0.0f ? token + 1u : 0u));
      const float prefix = simd_prefix_inclusive_sum(weight);
      const uint hit =
          simd_min(weight > 0.0f && cumulative + prefix > target ? lane : 32u);
      if (hit < 32u) {
        if (lane == 0)
          scratch.drawn_token = first + hit;
        hit_found = true;
      }
      cumulative += simd_broadcast(prefix, 31);
    }
    if (!hit_found && lane == 0 && last > 0u)
      scratch.drawn_token = last - 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index != 0)
    return;
  drawn_tokens[row_index] =
      (scratch.empty || scratch.drawn_token == ROWS_NO_TOKEN)
          ? 0u
          : scratch.drawn_token;
}

template [[host_name("dflash2_rows_ar_full_finalize")]] [[kernel]]
decltype(dflash2_rows_ar_full_finalize_impl<float>)
    dflash2_rows_ar_full_finalize_impl<float>;
template [[host_name("dflash2_rows_ar_full_finalize_bf16")]] [[kernel]]
decltype(dflash2_rows_ar_full_finalize_impl<bfloat>)
    dflash2_rows_ar_full_finalize_impl<bfloat>;

// 1-thread GPU bit-set for the GPU-resident presence-penalty bitmap.
kernel void presence_bitmap_set_bit(
    device uint *bitmap [[buffer(0)]],
    constant uint &token_id [[buffer(1)]],
    constant uint &bitmap_words [[buffer(2)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid == 0u) {
    const uint word = token_id >> 5u;
    if (word < bitmap_words) {
      bitmap[word] |= (1u << (token_id & 31u));
    }
  }
}

// ---------------------------------------------------------------------------
// Exact multi-child VerifyTree rejection sampling without replacement
// (Splash v1.7.0 runtime/metal/kernels/decode/sampling.metal:751-825):
// each tree row tests up to DFLASH2_ROWS_TREE_CHILDREN ordered draft draws
// against the target distribution (top_k in 1..=256 via
// `dflash2_rows_tree_select`, or top_k == 0 full vocabulary via
// `dflash2_rows_tree_finalize`) and outputs one `[rows]` int32 token id per
// tree node (`-1` when the row has no selectable logit).
// ---------------------------------------------------------------------------

inline bool tree_reject_candidates(
    thread float *p, thread float *q, thread float &outside,
    device const int *candidates, uint cand_count, device const int *row_draws,
    device const float *row_child_uniforms, thread uint &selected_token) {
  for (uint child = 0; child < DFLASH2_ROWS_TREE_CHILDREN; ++child) {
    const int drawn_i = row_draws[child];
    if (drawn_i < 0 || uint(drawn_i) >= cand_count)
      break;
    const uint drawn = uint(drawn_i);
    if (!(q[drawn] > 0.0f))
      continue;
    if (row_child_uniforms[child] * q[drawn] < p[drawn]) {
      selected_token = uint(candidates[drawn]);
      return true;
    }
    float residual = outside;
    for (uint i = 0; i < cand_count; ++i)
      residual += max(p[i] - q[i], 0.0f);
    if (!(residual > 0.0f) || !isfinite(residual))
      break;
    const float inv_res = 1.0f / residual;
    if (!isfinite(inv_res))
      break;
    for (uint i = 0; i < cand_count; ++i)
      p[i] = max(p[i] - q[i], 0.0f) * inv_res;
    outside *= inv_res;
    q[drawn] = 0.0f;
    float rest = 0.0f;
    for (uint i = 0; i < cand_count; ++i)
      rest += q[i];
    if (!(rest > 0.0f) || !isfinite(rest))
      break;
    const float inv_rest = 1.0f / rest;
    if (!isfinite(inv_rest))
      break;
    for (uint i = 0; i < cand_count; ++i)
      q[i] *= inv_rest;
  }
  return false;
}

// Shared top-K -> top-p -> min-p -> temperature softmax -> multi-child
// rejection sampling without replacement core shared by both the dense
// `dflash2_rows_tree_select_impl` kernel and the zero-DRAM sparse
// `dflash2_rows_tree_select_sparse` kernel.
template <typename KeysBuf, typename IdsBuf, typename KeptBuf, typename WeightsBuf>
inline void tree_select_from_sorted_topk(
    uint count,
    uint row_index,
    device const int *candidate_ids,
    device const float *candidate_probabilities,
    device const int *child_draws,
    device const float *child_uniforms,
    device const float *residual_uniforms,
    device int *drawn_tokens,
    constant Dflash2RowsParams &params,
    KeysBuf keys,
    IdsBuf ids,
    KeptBuf kept_flags,
    WeightsBuf weights) {
  if (count == 0u) {
    drawn_tokens[row_index] = -1;
    return;
  }

  float cumulative = 0.0f;
  for (uint end = count; end > 0u;) {
    uint begin = end - 1u;
    while (begin > 0u && keys[begin - 1u] == keys[end - 1u])
      --begin;
    for (uint index = begin; index < end; ++index) {
      cumulative += exp(key_logit(keys[index]));
      kept_flags[index] = (params.filters & DFLASH2_ROWS_TOP_P) == 0u ||
                                  cumulative > params.top_p_threshold
                              ? 1u
                              : 0u;
    }
    end = begin;
  }
  uint first = count;
  for (uint index = count; index > 0u; --index)
    first = kept_flags[index - 1u] ? index - 1u : first;
  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && first < count) {
    const float limit = key_logit(keys[first]) + log(params.min_p);
    for (uint index = first + 1u; index < count; ++index)
      if (key_logit(keys[index]) < limit)
        kept_flags[index] = 0u;
  }
  float peak = -INFINITY;
  uint kept = 0u;
  for (uint index = 0u; index < count; ++index)
    if (kept_flags[index]) {
      peak = max(peak, key_logit(keys[index]) * params.inverse_temperature);
      ++kept;
    }
  if (kept == 0u) {
    drawn_tokens[row_index] = -1;
    return;
  }
  float total = 0.0f;
  for (uint index = 0u; index < count; ++index) {
    const float weight =
        kept_flags[index]
            ? exp(key_logit(keys[index]) * params.inverse_temperature - peak)
            : 0.0f;
    weights[index] = weight;
    total += weight;
  }
  if (!(total > 0.0f) || !(total < INFINITY)) {
    drawn_tokens[row_index] = -1;
    return;
  }
  uint best = first;
  for (uint index = 0u; index < count; ++index) {
    weights[index] /= total;
    if (kept_flags[index] &&
        (weights[index] > weights[best] ||
         (weights[index] == weights[best] && ids[index] < ids[best]))) {
      best = index;
    }
  }
  const uint best_id = ids[best];
  const float uniform = residual_uniforms[row_index];
  const uint cand_count = min(params.candidates, DFLASH2_ROWS_MAX_CANDIDATES);
  device const int *row_draws =
      child_draws + ulong(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

  if (cand_count > 0u && row_draws[0] >= 0 && uint(row_draws[0]) < cand_count) {
    device const int *candidates =
        candidate_ids + ulong(row_index) * params.candidates;
    device const float *probabilities =
        candidate_probabilities + ulong(row_index) * params.candidates;
    device const float *row_child_uniforms =
        child_uniforms + ulong(row_index) * DFLASH2_ROWS_TREE_CHILDREN;
    float p[DFLASH2_ROWS_MAX_CANDIDATES];
    float q[DFLASH2_ROWS_MAX_CANDIDATES];
    uint seen_ids[DFLASH2_ROWS_MAX_CANDIDATES];
    uint seen_count = 0u;
    for (uint i = 0u; i < cand_count; ++i) {
      p[i] = 0.0f;
      q[i] = 0.0f;
      const int id = candidates[i];
      const float qi = probabilities[i];
      if (id < 0 || uint(id) >= params.vocabulary || !(qi > 0.0f) || !isfinite(qi))
        continue;
      bool dup = false;
      for (uint prev = 0u; prev < seen_count; ++prev) {
        if (seen_ids[prev] == uint(id)) {
          dup = true;
          break;
        }
      }
      if (dup)
        continue;
      seen_ids[seen_count++] = uint(id);
      q[i] = qi;
      for (uint k = 0u; k < count; ++k) {
        if (kept_flags[k] == 1u && int(ids[k]) == id) {
          p[i] = weights[k];
          kept_flags[k] = 2u;
          break;
        }
      }
    }
    float outside_orig = 0.0f;
    for (uint k = 0u; k < count; ++k) {
      if (kept_flags[k] == 1u)
        outside_orig += weights[k];
    }
    float outside = outside_orig;
    uint selected_token = ROWS_NO_TOKEN;
    if (tree_reject_candidates(p, q, outside, candidates, cand_count, row_draws,
                               row_child_uniforms, selected_token)) {
      drawn_tokens[row_index] = int(selected_token);
      return;
    }
    float inside = 0.0f;
    for (uint i = 0u; i < cand_count; ++i)
      inside += p[i];
    const float point = uniform * (inside + outside);
    float walked = 0.0f;
    uint last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
    for (uint i = 0u; i < cand_count; ++i) {
      if (!(p[i] > 0.0f))
        continue;
      last_cand = i;
      walked += p[i];
      if (walked > point) {
        drawn_tokens[row_index] = candidates[i];
        return;
      }
    }
    if (!(outside > 0.0f) || !(outside_orig > 0.0f)) {
      drawn_tokens[row_index] =
          last_cand < DFLASH2_ROWS_MAX_CANDIDATES ? candidates[last_cand]
                                                  : int(best_id);
      return;
    }
    const float out_target = max(point - walked, 0.0f) / outside * outside_orig;
    float out_walked = 0.0f;
    uint out_token = ROWS_NO_TOKEN;
    for (uint k = 0u; k < count; ++k) {
      if (kept_flags[k] != 1u || !(weights[k] > 0.0f))
        continue;
      out_token = ids[k];
      out_walked += weights[k];
      if (out_walked > out_target)
        break;
    }
    drawn_tokens[row_index] =
        out_token == ROWS_NO_TOKEN ? int(best_id) : int(out_token);
    return;
  }

  float weight_sum = 0.0f;
  for (uint k = 0u; k < count; ++k)
    if (kept_flags[k])
      weight_sum += weights[k];
  const float target = uniform * weight_sum;
  float walked = 0.0f;
  uint token = best_id;
  for (uint k = 0u; k < count; ++k) {
    if (!kept_flags[k] || !(weights[k] > 0.0f))
      continue;
    token = ids[k];
    walked += weights[k];
    if (walked > target)
      break;
  }
  drawn_tokens[row_index] = int(token);
}

// One 1024-thread group per tree row for top_k in 1..=256.
template <typename LogitT>
kernel void dflash2_rows_tree_select_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const int *candidate_ids [[buffer(2)]],
    device const float *candidate_probabilities [[buffer(3)]],
    device const int *child_draws [[buffer(4)]],
    device const float *child_uniforms [[buffer(5)]],
    device const float *residual_uniforms [[buffer(6)]],
    device int *drawn_tokens [[buffer(7)]],
    constant Dflash2RowsParams &params [[buffer(8)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup Scratch scratch;
  const Dflash2RowsMass merged = merge_masses(
      masses + ulong(row_index) * DFLASH2_ROWS_SHARDS, DFLASH2_ROWS_SHARDS);
  const Row<DirectLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary},
      params.vocabulary,
      merged.maximum + log(merged.sum)};
  const OrderBoundary all{ROWS_NO_KEY, 0};
  uint count = 0;
  if (merged.admitted > 0 && merged.admitted <= params.top_k) {
    count = gather(row, LogitOrder{}, ROWS_LOWEST_KEY, all, scratch, thread_index);
  } else if (merged.admitted > 0) {
    Bracket bracket{ROWS_LOWEST_KEY, logit_key(merged.maximum - row.lse) + 1,
                    merged.admitted, 0};
    bracket = narrow(row, LogitOrder{}, bracket, params.top_k, scratch,
                     thread_index, lane, simd_group);
    if (bracket.lo_count <= ROWS_THREADS) {
      count = min(gather(row, LogitOrder{}, bracket.lo, all, scratch, thread_index),
                  params.top_k);
    } else {
      const uint need = params.top_k - bracket.hi_count;
      const TieOrder tie{bracket.lo};
      Bracket tied{1, row.vocabulary + 1, bracket.lo_count - bracket.hi_count, 0};
      tied = narrow(row, tie, tied, need, scratch, thread_index, lane, simd_group);
      gather(row, tie, tied.lo, all, scratch, thread_index);
      if (thread_index == 0)
        scratch.last = scratch.ids[need - 1];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const OrderBoundary end{bracket.lo, scratch.last};
      count = min(gather(row, LogitOrder{}, bracket.lo, end, scratch, thread_index),
                  params.top_k);
    }
  }
  if (thread_index != 0)
    return;
  tree_select_from_sorted_topk(
      count, row_index, candidate_ids, candidate_probabilities, child_draws,
      child_uniforms, residual_uniforms, drawn_tokens, params,
      scratch.keys, scratch.ids, scratch.kept, scratch.weights);
}

template [[host_name("dflash2_rows_tree_select")]] [[kernel]]
decltype(dflash2_rows_tree_select_impl<float>) dflash2_rows_tree_select_impl<float>;
template [[host_name("dflash2_rows_tree_select_bf16")]] [[kernel]]
decltype(dflash2_rows_tree_select_impl<bfloat>) dflash2_rows_tree_select_impl<bfloat>;

struct SparseTreeScratch {
  uint keys[DFLASH2_ROWS_MAX_TOP_K];
  uint ids[DFLASH2_ROWS_MAX_TOP_K];
  uint kept[DFLASH2_ROWS_MAX_TOP_K];
  float weights[DFLASH2_ROWS_MAX_TOP_K];
};

// Zero-DRAM sparse multi-child VerifyTree rejection sampling operating
// exclusively on pre-selected `(top_ids [rows, top_k] i32, top_vals [rows,
// top_k] f32)` and full-vocab `masses [rows]` (`Dflash2RowsMass`) produced by
// `q4k_matrix_nax_topk64` (1 simdgroup = 32 threads per row).
kernel void dflash2_rows_tree_select_sparse(
    device const int *top_ids [[buffer(0)]],
    device const float *top_vals [[buffer(1)]],
    device const Dflash2RowsMass *masses [[buffer(2)]],
    device const int *candidate_ids [[buffer(3)]],
    device const float *candidate_probabilities [[buffer(4)]],
    device const int *child_draws [[buffer(5)]],
    device const float *child_uniforms [[buffer(6)]],
    device const float *residual_uniforms [[buffer(7)]],
    device int *drawn_tokens [[buffer(8)]],
    constant Dflash2RowsParams &params [[buffer(9)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]]) {
  threadgroup SparseTreeScratch scratch;
  if (thread_index != 0u)
    return;
  const Dflash2RowsMass merged = masses[row_index];
  if (merged.admitted == 0u || !(merged.sum > 0.0f)) {
    drawn_tokens[row_index] = -1;
    return;
  }
  const float lse = merged.maximum + log(merged.sum);
  if (!isfinite(lse)) {
    drawn_tokens[row_index] = -1;
    return;
  }
  const uint limit = min(min(merged.admitted, params.top_k),
                         DFLASH2_ROWS_MAX_TOP_K);
  device const int *row_ids = top_ids + ulong(row_index) * params.top_k;
  device const float *row_vals = top_vals + ulong(row_index) * params.top_k;
  uint count = 0u;
  for (uint i = 0u; i < limit; ++i) {
    const int id_i = row_ids[i];
    const float raw = row_vals[i];
    if (id_i < 0 || uint(id_i) >= params.vocabulary || !selectable(raw))
      continue;
    const uint key = logit_key(raw - lse);
    const uint id = uint(id_i);
    // Insertion sort into `(key DESC, id ASC)` so any tie created by `raw - lse`
    // rounding matches `dflash2_rows_tree_select`'s exact gather ordering.
    uint pos = count;
    while (pos > 0u) {
      const uint pk = scratch.keys[pos - 1u];
      const uint pi = scratch.ids[pos - 1u];
      if (key > pk || (key == pk && id < pi)) {
        scratch.keys[pos] = pk;
        scratch.ids[pos] = pi;
        --pos;
      } else {
        break;
      }
    }
    scratch.keys[pos] = key;
    scratch.ids[pos] = id;
    ++count;
  }
  tree_select_from_sorted_topk(
      count, row_index, candidate_ids, candidate_probabilities, child_draws,
      child_uniforms, residual_uniforms, drawn_tokens, params,
      scratch.keys, scratch.ids, scratch.kept, scratch.weights);
}

// One 256-thread group per tree row for top_k == 0 (full vocabulary): reuses
// `dflash2_rows_mass`, optional `dflash2_rows_full_search`, and
// `dflash2_rows_full_ranges`, performs exact 4-child rejection sampling without
// replacement, and walks the single winning range in simdgroup 0 if needed.
template <typename LogitT>
kernel void dflash2_rows_tree_finalize_impl(
    device const LogitT *logits [[buffer(0)]],
    device const Dflash2RowsMass *masses [[buffer(1)]],
    device const Dflash2RowsRule *rules [[buffer(2)]],
    device const Dflash2RowsRange *ranges [[buffer(3)]],
    device const int *candidate_ids [[buffer(4)]],
    device const float *candidate_probabilities [[buffer(5)]],
    device const int *child_draws [[buffer(6)]],
    device const float *child_uniforms [[buffer(7)]],
    device const float *residual_uniforms [[buffer(8)]],
    device int *drawn_tokens [[buffer(9)]],
    constant Dflash2RowsParams &params [[buffer(10)]],
    uint row_index [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]) {
  threadgroup FullFinalizeScratch scratch;
  if (thread_index == 0)
    scratch.meta = load_full_row_meta(masses, rules, row_index, params);
  const Dflash2RowsRange measured =
      ranges[ulong(row_index) * DFLASH2_ROWS_FULL_RANGES + thread_index];
  scratch.range_weights[thread_index] = measured.weight;
  scratch.range_last[thread_index] = measured.last;
  scratch.range_kept[thread_index] = measured.kept;
  scratch.range_positive[thread_index] = measured.positive;
  scratch.range_best_weight[thread_index] = measured.best_weight;
  scratch.range_best_id[thread_index] = measured.best_id;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const FullRow<DirectLogitReader<LogitT>> row{
      {logits + ulong(row_index) * params.vocabulary},
      params.vocabulary,
      scratch.meta,
      params.inverse_temperature};
  const uint range_tokens = full_range_tokens(params.vocabulary);

  if (thread_index == 0) {
    float total = 0.0f;
    float total_comp = 0.0f;
    uint kept_count = 0u;
    float best_weight = -1.0f;
    uint best_id = ROWS_NO_TOKEN;
    for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
      const float y = scratch.range_weights[r] - total_comp;
      const float t = total + y;
      total_comp = (t - total) - y;
      total = t;
      kept_count += scratch.range_kept[r];
      const float bw = scratch.range_best_weight[r];
      const uint bid = scratch.range_best_id[r];
      if (bid != ROWS_NO_TOKEN &&
          (bw > best_weight || (bw == best_weight && bid < best_id))) {
        best_weight = bw;
        best_id = bid;
      }
    }
    scratch.kept_count = kept_count;
    scratch.selected = false;
    scratch.excluding = false;
    scratch.unique_candidates = 0u;
    scratch.drawn_token = ROWS_NO_TOKEN;
    scratch.drawn_range = 0u;
    scratch.drawn_target = 0.0f;

    if (kept_count == 0u || !(total > 0.0f) || !(total < INFINITY)) {
      scratch.selected = true;
      scratch.empty = true;
    } else {
      scratch.empty = false;
      const float uniform = residual_uniforms[row_index];
      float target_weight = uniform * total;
      bool need_range_walk = true;
      const uint cand_count = min(params.candidates, DFLASH2_ROWS_MAX_CANDIDATES);
      device const int *row_draws =
          child_draws + ulong(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

      if (cand_count > 0u && row_draws[0] >= 0 && uint(row_draws[0]) < cand_count) {
        device const int *candidates =
            candidate_ids + ulong(row_index) * params.candidates;
        device const float *probabilities =
            candidate_probabilities + ulong(row_index) * params.candidates;
        device const float *row_child_uniforms =
            child_uniforms + ulong(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

        float p[DFLASH2_ROWS_MAX_CANDIDATES];
        float q[DFLASH2_ROWS_MAX_CANDIDATES];
        uint unique_count = 0u;
        for (uint i = 0; i < cand_count; ++i) {
          p[i] = 0.0f;
          q[i] = 0.0f;
          const int id = candidates[i];
          const float qi = probabilities[i];
          if (id < 0 || uint(id) >= params.vocabulary || !(qi > 0.0f) || !isfinite(qi))
            continue;
          bool dup = false;
          for (uint prev = 0; prev < unique_count; ++prev) {
            if (scratch.excluded[prev] == uint(id)) {
              dup = true;
              break;
            }
          }
          if (dup)
            continue;
          const uint token = uint(id);
          float w = 0.0f;
          row.is_kept(row.load(token), token, w);
          if (w > 0.0f) {
            const uint r = token / range_tokens;
            scratch.range_weights[r] = max(scratch.range_weights[r] - w, 0.0f);
            if (scratch.range_positive[r] > 0u) {
              --scratch.range_positive[r];
              if (scratch.range_positive[r] == 0u)
                scratch.range_weights[r] = 0.0f;
            }
          }
          scratch.excluded[unique_count++] = token;
          p[i] = w / total;
          q[i] = qi;
        }
        scratch.unique_candidates = unique_count;
        scratch.excluding = unique_count > 0u;

        float outside_weight = 0.0f;
        for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r)
          outside_weight += scratch.range_weights[r];
        float outside = outside_weight / total;

        uint selected_token = ROWS_NO_TOKEN;
        if (tree_reject_candidates(p, q, outside, candidates, cand_count,
                                   row_draws, row_child_uniforms,
                                   selected_token)) {
          scratch.selected = true;
          scratch.drawn_token = selected_token;
          need_range_walk = false;
        } else {
          float inside = 0.0f;
          for (uint i = 0; i < cand_count; ++i)
            inside += p[i];
          const float point = uniform * (inside + outside);
          float walked = 0.0f;
          uint last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
          for (uint i = 0; i < cand_count; ++i) {
            if (!(p[i] > 0.0f))
              continue;
            last_cand = i;
            walked += p[i];
            if (walked > point) {
              scratch.selected = true;
              scratch.drawn_token = uint(candidates[i]);
              need_range_walk = false;
              break;
            }
          }
          if (need_range_walk) {
            if (!(outside > 0.0f) || !(outside_weight > 0.0f)) {
              scratch.selected = true;
              scratch.drawn_token =
                  last_cand < DFLASH2_ROWS_MAX_CANDIDATES
                      ? uint(candidates[last_cand])
                      : best_id;
              need_range_walk = false;
            } else {
              target_weight =
                  max(point - walked, 0.0f) / outside * outside_weight;
            }
          }
        }
      }

      if (need_range_walk) {
        float cumulative = 0.0f;
        uint range_drawn = DFLASH2_ROWS_FULL_RANGES;
        float range_target = 0.0f;
        for (uint r = 0; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
          const float rw = scratch.range_weights[r];
          if (!(rw > 0.0f))
            continue;
          range_drawn = r;
          range_target = target_weight - cumulative;
          cumulative += rw;
          if (cumulative > target_weight)
            break;
        }
        if (range_drawn < DFLASH2_ROWS_FULL_RANGES) {
          scratch.drawn_range = range_drawn;
          scratch.drawn_target = range_target;
          scratch.drawn_token =
              !scratch.excluding && scratch.range_last[range_drawn] > 0u
                  ? scratch.range_last[range_drawn] - 1u
                  : best_id;
        } else {
          scratch.selected = true;
          scratch.drawn_token = best_id;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd_group == 0 && !scratch.selected) {
    const uint walked = scratch.drawn_range;
    const uint walk_begin = min(walked * range_tokens, row.vocabulary);
    const uint walk_finish = min(walk_begin + range_tokens, row.vocabulary);
    const float target = scratch.drawn_target;
    const bool excluding = scratch.excluding;
    const uint unique_count = scratch.unique_candidates;
    float cumulative = 0.0f;
    uint last = 0u;
    bool hit_found = false;
    for (uint first = walk_begin; first < walk_finish && !hit_found;
         first += 32u) {
      const uint token = first + lane;
      bool excluded = false;
      if (excluding && token < walk_finish) {
        for (uint i = 0; i < unique_count; ++i)
          excluded = excluded || scratch.excluded[i] == token;
      }
      float weight = 0.0f;
      if (token < walk_finish && !excluded)
        row.is_kept(row.load(token), token, weight);
      last = max(last, simd_max(weight > 0.0f ? token + 1u : 0u));
      const float prefix = simd_prefix_inclusive_sum(weight);
      const uint hit =
          simd_min(weight > 0.0f && cumulative + prefix > target ? lane : 32u);
      if (hit < 32u) {
        if (lane == 0)
          scratch.drawn_token = first + hit;
        hit_found = true;
      }
      cumulative += simd_broadcast(prefix, 31);
    }
    if (!hit_found && lane == 0 && last > 0u)
      scratch.drawn_token = last - 1u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (thread_index != 0)
    return;
  drawn_tokens[row_index] =
      (scratch.empty || scratch.drawn_token == ROWS_NO_TOKEN)
          ? -1
          : int(scratch.drawn_token);
}

template [[host_name("dflash2_rows_tree_finalize")]] [[kernel]]
decltype(dflash2_rows_tree_finalize_impl<float>) dflash2_rows_tree_finalize_impl<float>;
template [[host_name("dflash2_rows_tree_finalize_bf16")]] [[kernel]]
decltype(dflash2_rows_tree_finalize_impl<bfloat>) dflash2_rows_tree_finalize_impl<bfloat>;
