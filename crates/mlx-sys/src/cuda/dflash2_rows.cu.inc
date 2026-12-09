// CUDA port of crates/mlx-sys/src/metal/sampling/dflash2_rows.metal (all 7
// kernels, templated on IsBf16 = 0 for float32 and IsBf16 = 1 for bfloat16).
// Split into raw-string chunks each strictly < 14,500 bytes for MSVC C2026.

R"cuda(
#include <cuda_bf16.h>

using Dflash2RowsWord = unsigned int;

#define DFLASH2_ROWS_SHARDS 16u
#define DFLASH2_ROWS_SHARD_THREADS 256u
#define DFLASH2_ROWS_THREADS 1024u
#define DFLASH2_ROWS_FULL_GROUPS 8u
#define DFLASH2_ROWS_FULL_RANGES \
  (DFLASH2_ROWS_FULL_GROUPS * (DFLASH2_ROWS_THREADS / 32u))
#define DFLASH2_ROWS_FINALIZE_THREADS 256u
#define DFLASH2_ROWS_MAX_TOP_K 256u
#define DFLASH2_ROWS_MAX_CANDIDATES 64u
#define DFLASH2_ROWS_TREE_CHILDREN 4u
#define DFLASH2_ROWS_TOP_P 1u
#define DFLASH2_ROWS_MIN_P 2u
#define DFLASH2_ROWS_HAS_RULES 4u
#define DFLASH2_ROWS_BONUS_SENTINEL 8u
#define DFLASH2_ROWS_RECORD 4u

#define ROWS_THREADS DFLASH2_ROWS_THREADS
#define ROWS_SIMDGROUPS (DFLASH2_ROWS_THREADS / 32u)
#define ROWS_PIVOTS 15u
#define ROWS_KEY_PIVOTS 4u
#define ROWS_NO_KEY 0u
#define ROWS_LOWEST_KEY 0x007fffffu
#define ROWS_ABOVE_ALL_KEY 0xffffffffu
#define ROWS_NO_TOKEN 0xffffffffu

#define ROWS_FLT_MAX 3.40282346638528859812e+38f
#define ROWS_INF (__uint_as_float(0x7f800000u))
#define ROWS_NEG_INF (__uint_as_float(0xff800000u))
#define ROWS_NAN (__uint_as_float(0x7fc00000u))

struct Dflash2RowsParams {
  Dflash2RowsWord vocabulary;
  Dflash2RowsWord rows;
  Dflash2RowsWord drafted_rows;
  Dflash2RowsWord candidates;
  Dflash2RowsWord top_k;
  Dflash2RowsWord filters;
  float inverse_temperature;
  float top_p_threshold;
  float min_p;
};

struct Dflash2RowsMass {
  float maximum;
  float sum;
  Dflash2RowsWord admitted;
};

struct Dflash2RowsRule {
  Dflash2RowsWord key;
  Dflash2RowsWord first_id;
  Dflash2RowsWord last_id;
  Dflash2RowsWord pad;
};

struct Dflash2RowsRange {
  float weight;
  Dflash2RowsWord last;
  Dflash2RowsWord kept;
  Dflash2RowsWord positive;
  float best_weight;
  Dflash2RowsWord best_id;
};

template <int IsBf16>
struct LogitTraits;

template <>
struct LogitTraits<0> {
  using type = float;
  __device__ __forceinline__ static float load(
      const float* p, unsigned long long idx) {
    return p[idx];
  }
};

template <>
struct LogitTraits<1> {
  using type = __nv_bfloat16;
  __device__ __forceinline__ static float load(
      const __nv_bfloat16* p, unsigned long long idx) {
    return __bfloat162float(p[idx]);
  }
};

__device__ __forceinline__ unsigned int rows_min_u32(
    unsigned int a, unsigned int b) {
  return a < b ? a : b;
}

__device__ __forceinline__ unsigned int rows_max_u32(
    unsigned int a, unsigned int b) {
  return a > b ? a : b;
}

__device__ __forceinline__ unsigned int rows_clamp_u32(
    unsigned int v, unsigned int lo, unsigned int hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

__device__ __forceinline__ float rows_clamp_f32(float v, float lo, float hi) {
  return v < lo ? lo : (v > hi ? hi : v);
}

// NaN has no order and -inf no probability.
__device__ __forceinline__ bool selectable(float value) {
  const unsigned int bits = __float_as_uint(value);
  return (bits & 0x7fffffffu) <= 0x7f800000u && bits != 0xff800000u;
}

// Monotonic unsigned key matching float order (-0 and +0 share one key).
__device__ __forceinline__ unsigned int logit_key(float value) {
  unsigned int bits = __float_as_uint(value);
  bits = (bits << 1) ? bits : 0u;
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ float key_logit(unsigned int key) {
  return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
}

__device__ __forceinline__ float scaled_logit(
    float value, float inverse_temperature) {
  return __fmul_rn(value, inverse_temperature);
}

__device__ __forceinline__ void kahan_add(
    float& sum, float& comp, float value) {
  const float y = __fsub_rn(value, comp);
  const float t = __fadd_rn(sum, y);
  comp = __fsub_rn(__fsub_rn(t, sum), y);
  sum = t;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, offset));
  }
  return v;
}

__device__ __forceinline__ unsigned int warp_sum_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, offset);
  }
  return v;
}

__device__ __forceinline__ unsigned int warp_max_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other > v) v = other;
  }
  return v;
}

__device__ __forceinline__ unsigned int warp_min_u32(unsigned int v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    const unsigned int other = __shfl_xor_sync(0xffffffffu, v, offset);
    if (other < v) v = other;
  }
  return v;
}

__device__ __forceinline__ float warp_prefix_inclusive_sum_f32(
    float v, unsigned int lane) {
#pragma unroll
  for (int offset = 1; offset < 32; offset <<= 1) {
    const float up = __shfl_up_sync(0xffffffffu, v, offset);
    if (lane >= static_cast<unsigned int>(offset)) {
      v = __fadd_rn(v, up);
    }
  }
  return v;
}

template <class Shares>
__device__ __forceinline__ Dflash2RowsMass merge_masses(
    Shares shares, unsigned int count) {
  Dflash2RowsMass total{-ROWS_FLT_MAX, 0.0f, 0u};
  for (unsigned int index = 0; index < count; ++index)
    total.maximum = fmaxf(total.maximum, shares[index].maximum);
  for (unsigned int index = 0; index < count; ++index) {
    const Dflash2RowsMass share = shares[index];
    if (share.sum > 0.0f) {
      total.sum = __fadd_rn(
          total.sum,
          __fmul_rn(share.sum, expf(__fsub_rn(share.maximum, total.maximum))));
    }
    total.admitted += share.admitted;
  }
  return total;
}

template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_SHARD_THREADS) void dflash2_rows_mass(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    Dflash2RowsMass* __restrict__ masses,
    const Dflash2RowsParams params) {
  __shared__ Dflash2RowsMass group_masses[DFLASH2_ROWS_SHARD_THREADS / 32u];
  const unsigned int group = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  const unsigned int row = group / DFLASH2_ROWS_SHARDS;
  const unsigned int shard = group % DFLASH2_ROWS_SHARDS;
  const typename LogitTraits<IsBf16>::type* values =
      logits + static_cast<unsigned long long>(row) * params.vocabulary;
  float maximum = -ROWS_FLT_MAX;
  float sum = 0.0f;
  unsigned int admitted = 0u;
  for (unsigned int token = shard * DFLASH2_ROWS_SHARD_THREADS + thread_index;
       token < params.vocabulary;
       token += DFLASH2_ROWS_SHARDS * DFLASH2_ROWS_SHARD_THREADS) {
    const float value = LogitTraits<IsBf16>::load(values, token);
    if (!selectable(value))
      continue;
    if (value > maximum) {
      sum = __fadd_rn(__fmul_rn(sum, expf(__fsub_rn(maximum, value))), 1.0f);
      maximum = value;
    } else {
      sum = __fadd_rn(sum, expf(__fsub_rn(value, maximum)));
    }
    ++admitted;
  }
  const float simd_maximum = warp_max_f32(maximum);
  const float scaled =
      sum > 0.0f ? __fmul_rn(sum, expf(__fsub_rn(maximum, simd_maximum))) : 0.0f;
  const float simd_total = warp_sum_f32(scaled);
  const unsigned int simd_admitted = warp_sum_u32(admitted);
  if (lane == 0u)
    group_masses[simd_group] = Dflash2RowsMass{simd_maximum, simd_total, simd_admitted};
  __syncthreads();
  if (thread_index == 0u)
    masses[group] = merge_masses(group_masses, DFLASH2_ROWS_SHARD_THREADS / 32u);
}
)cuda"
R"cuda(
struct OrderBoundary {
  unsigned int key;
  unsigned int last;
};

template <int IsBf16>
struct Row {
  const typename LogitTraits<IsBf16>::type* logits;
  unsigned int vocabulary;
  float lse;

  __device__ __forceinline__ bool at_or_before(
      unsigned int key, unsigned int token, OrderBoundary boundary) const {
    return key > boundary.key ||
           (key == boundary.key && token <= boundary.last);
  }
};

struct LogitOrder {
  __device__ __forceinline__ bool by_logit() const { return true; }
  template <int IsBf16>
  __device__ __forceinline__ unsigned int key(
      Row<IsBf16>, float value, unsigned int) const {
    return logit_key(value);
  }
};

struct TieOrder {
  unsigned int tied_key;
  __device__ __forceinline__ bool by_logit() const { return false; }
  template <int IsBf16>
  __device__ __forceinline__ unsigned int key(
      Row<IsBf16> row, float value, unsigned int token) const {
    return logit_key(value) == tied_key ? (row.vocabulary - token) : ROWS_NO_KEY;
  }
};

struct Bracket {
  unsigned int lo;
  unsigned int hi;
  unsigned int lo_count;
  unsigned int hi_count;
};

struct Scratch {
  unsigned int counts[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  unsigned int totals[ROWS_PIVOTS];
  unsigned int gathered;
  unsigned int keys[ROWS_THREADS];
  unsigned int ids[ROWS_THREADS];
  unsigned int last;
  unsigned int kept[DFLASH2_ROWS_MAX_TOP_K];
  float weights[DFLASH2_ROWS_MAX_TOP_K];
  float draws[DFLASH2_ROWS_MAX_TOP_K];
  float tree_p[DFLASH2_ROWS_MAX_CANDIDATES];
  float tree_q[DFLASH2_ROWS_MAX_CANDIDATES];
  unsigned int tree_seen[DFLASH2_ROWS_MAX_CANDIDATES];
};

template <class Order>
__device__ __forceinline__ void place_pivots(
    Order order, Bracket bracket, unsigned int* pivots) {
  const unsigned long long width = bracket.hi - bracket.lo;
  if (!order.by_logit()) {
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      pivots[pivot] = bracket.lo +
          static_cast<unsigned int>(width * (pivot + 1u) / (ROWS_PIVOTS + 1u));
    }
    return;
  }
  const unsigned int scaled = ROWS_PIVOTS - ROWS_KEY_PIVOTS;
  const float top = key_logit(bracket.hi - 1u);
  const float bottom = key_logit(bracket.lo);
  const bool open = bracket.lo == ROWS_LOWEST_KEY;
  for (unsigned int pivot = 0u; pivot < scaled; ++pivot) {
    const float value = open
        ? __fsub_rn(top, __fmul_rn(0.5f, exp2f(static_cast<float>(scaled - 1u - pivot))))
        : __fadd_rn(
              bottom,
              __fdiv_rn(
                  __fmul_rn(__fsub_rn(top, bottom), static_cast<float>(pivot + 1u)),
                  static_cast<float>(scaled + 1u)));
    pivots[pivot] = rows_clamp_u32(logit_key(value), bracket.lo, bracket.hi - 1u);
  }
  for (unsigned int pivot = 0u; pivot < ROWS_KEY_PIVOTS; ++pivot) {
    pivots[scaled + pivot] = bracket.lo +
        static_cast<unsigned int>(width * (pivot + 1u) / (ROWS_KEY_PIVOTS + 1u));
  }
}

template <int IsBf16, class Order>
__device__ __forceinline__ void measure_pivots(
    Row<IsBf16> row, Order order, const unsigned int* pivots, Scratch& scratch,
    unsigned int thread_index, unsigned int lane, unsigned int simd_group) {
  unsigned int counts[ROWS_PIVOTS];
  unsigned int lowest = pivots[0];
  for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
    counts[pivot] = 0u;
    lowest = rows_min_u32(lowest, pivots[pivot]);
  }
  for (unsigned int token = thread_index; token < row.vocabulary;
       token += ROWS_THREADS) {
    const float raw = LogitTraits<IsBf16>::load(row.logits, token);
    if (!selectable(raw))
      continue;
    const unsigned int key = order.key(row, __fsub_rn(raw, row.lse), token);
    if (key < lowest)
      continue;
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot)
      counts[pivot] += key >= pivots[pivot] ? 1u : 0u;
  }
  for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
    const unsigned int count = warp_sum_u32(counts[pivot]);
    if (lane == 0u)
      scratch.counts[simd_group][pivot] = count;
  }
  __syncthreads();
  if (thread_index < ROWS_PIVOTS) {
    unsigned int count = 0u;
    for (unsigned int simd = 0u; simd < ROWS_SIMDGROUPS; ++simd)
      count += scratch.counts[simd][thread_index];
    scratch.totals[thread_index] = count;
  }
  __syncthreads();
}

template <int IsBf16, class Order>
__device__ __forceinline__ Bracket narrow(
    Row<IsBf16> row, Order order, Bracket bracket, unsigned int target,
    Scratch& scratch, unsigned int thread_index, unsigned int lane,
    unsigned int simd_group) {
  while (bracket.lo_count > ROWS_THREADS && bracket.hi - bracket.lo > 1u) {
    unsigned int pivots[ROWS_PIVOTS];
    place_pivots(order, bracket, pivots);
    measure_pivots(row, order, pivots, scratch, thread_index, lane, simd_group);
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      const unsigned int count = scratch.totals[pivot];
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
    __syncthreads();
  }
  return bracket;
}

template <int IsBf16, class Order>
__device__ __forceinline__ unsigned int gather(
    Row<IsBf16> row, Order order, unsigned int lo, OrderBoundary floor,
    Scratch& scratch, unsigned int thread_index) {
  if (thread_index == 0u)
    scratch.gathered = 0u;
  __syncthreads();
  for (unsigned int token = thread_index; token < row.vocabulary;
       token += ROWS_THREADS) {
    const float raw = LogitTraits<IsBf16>::load(row.logits, token);
    if (!selectable(raw))
      continue;
    const float value = __fsub_rn(raw, row.lse);
    const unsigned int key = order.key(row, value, token);
    if (key < lo || !row.at_or_before(logit_key(value), token, floor))
      continue;
    const unsigned int slot = atomicAdd(&scratch.gathered, 1u);
    if (slot < ROWS_THREADS) {
      scratch.keys[slot] = key;
      scratch.ids[slot] = token;
    }
  }
  __syncthreads();
  const unsigned int gathered = rows_min_u32(scratch.gathered, ROWS_THREADS);
  unsigned int key = 0u;
  unsigned int id = 0u;
  unsigned int rank = 0u;
  if (thread_index < gathered) {
    key = scratch.keys[thread_index];
    id = scratch.ids[thread_index];
    for (unsigned int other = 0u; other < gathered; ++other) {
      const unsigned int other_key = scratch.keys[other];
      rank += other_key > key ||
                      (other_key == key && scratch.ids[other] < id)
                  ? 1u
                  : 0u;
    }
  }
  __syncthreads();
  if (thread_index < gathered) {
    scratch.keys[rank] = key;
    scratch.ids[rank] = id;
  }
  __syncthreads();
  return gathered;
}
)cuda"
R"cuda(
__device__ __forceinline__ float candidate_probability(
    const int* ids, const float* probabilities, unsigned int count, int token) {
  for (unsigned int index = 0u; index < count; ++index)
    if (ids[index] == token && probabilities[index] > 0.0f)
      return probabilities[index];
  return 0.0f;
}

__device__ __forceinline__ void decide_row(
    unsigned int count, unsigned int row_index, const int* draft_ids,
    const int* candidate_ids, const float* candidate_probabilities,
    float uniform, float* record, const Dflash2RowsParams& params,
    Scratch& scratch) {
  float cumulative = 0.0f;
  for (unsigned int end = count; end > 0u;) {
    unsigned int begin = end - 1u;
    while (begin > 0u && scratch.keys[begin - 1u] == scratch.keys[end - 1u])
      --begin;
    for (unsigned int index = begin; index < end; ++index) {
      cumulative = __fadd_rn(cumulative, expf(key_logit(scratch.keys[index])));
      scratch.kept[index] = (params.filters & DFLASH2_ROWS_TOP_P) == 0u ||
                                    cumulative > params.top_p_threshold
                                ? 1u
                                : 0u;
    }
    end = begin;
  }
  unsigned int first = count;
  for (unsigned int index = count; index > 0u; --index)
    first = scratch.kept[index - 1u] ? (index - 1u) : first;
  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && first < count) {
    const float limit = __fadd_rn(key_logit(scratch.keys[first]), logf(params.min_p));
    for (unsigned int index = first + 1u; index < count; ++index)
      if (key_logit(scratch.keys[index]) < limit)
        scratch.kept[index] = 0u;
  }
  float peak = ROWS_NEG_INF;
  unsigned int kept = 0u;
  for (unsigned int index = 0u; index < count; ++index)
    if (scratch.kept[index]) {
      peak = fmaxf(
          peak, scaled_logit(key_logit(scratch.keys[index]), params.inverse_temperature));
      ++kept;
    }
  if (kept == 0u) {
    record[0] = ROWS_NAN;
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  float total = 0.0f;
  for (unsigned int index = 0u; index < count; ++index) {
    const float weight = scratch.kept[index]
        ? expf(__fsub_rn(
              scaled_logit(key_logit(scratch.keys[index]), params.inverse_temperature),
              peak))
        : 0.0f;
    scratch.weights[index] = weight;
    total = __fadd_rn(total, weight);
  }
  for (unsigned int index = 0u; index < count; ++index)
    scratch.weights[index] = __fdiv_rn(scratch.weights[index], total);

  const bool drafted = row_index < params.drafted_rows &&
      ((params.filters & DFLASH2_ROWS_BONUS_SENTINEL) == 0u ||
       draft_ids[row_index] >= 0);
  const int* candidates =
      drafted ? candidate_ids + static_cast<unsigned long long>(row_index) * params.candidates
              : nullptr;
  const float* probabilities = drafted
      ? candidate_probabilities + static_cast<unsigned long long>(row_index) * params.candidates
      : nullptr;
  float target_probability = 0.0f;
  float draft_probability = 0.0f;
  if (drafted) {
    const int draft = draft_ids[row_index];
    for (unsigned int index = 0u; index < count; ++index)
      if (static_cast<int>(scratch.ids[index]) == draft) {
        target_probability = scratch.weights[index];
        break;
      }
    draft_probability =
        candidate_probability(candidates, probabilities, params.candidates, draft);
  }
  float mass = 0.0f;
  for (unsigned int index = 0u; index < count; ++index) {
    float weight = scratch.weights[index];
    if (drafted) {
      weight = fmaxf(
          __fsub_rn(
              weight,
              candidate_probability(
                  candidates, probabilities, params.candidates,
                  static_cast<int>(scratch.ids[index]))),
          0.0f);
    }
    scratch.draws[index] = weight;
    mass = __fadd_rn(mass, weight);
  }
  unsigned int token = ROWS_NO_TOKEN;
  if (mass > 0.0f && mass < ROWS_INF) {
    const float target = __fmul_rn(uniform, mass);
    float walked = 0.0f;
    for (unsigned int index = 0u; index < count; ++index) {
      if (!(scratch.draws[index] > 0.0f))
        continue;
      token = scratch.ids[index];
      walked = __fadd_rn(walked, scratch.draws[index]);
      if (walked > target)
        break;
    }
  } else {
    unsigned int best = first;
    for (unsigned int index = first + 1u; index < count; ++index)
      if (scratch.weights[index] > scratch.weights[best] ||
          (scratch.weights[index] == scratch.weights[best] &&
           scratch.ids[index] < scratch.ids[best]))
        best = index;
    token = scratch.ids[best];
  }
  record[0] = target_probability;
  record[1] = draft_probability;
  record[2] = token == ROWS_NO_TOKEN ? -1.0f : static_cast<float>(token);
  record[3] = static_cast<float>(kept);
}

template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_THREADS, 1) void dflash2_rows_select(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    const int* __restrict__ draft_ids,
    const int* __restrict__ candidate_ids,
    const float* __restrict__ candidate_probabilities,
    const float* __restrict__ uniforms,
    float* __restrict__ records,
    const Dflash2RowsParams params) {
  __shared__ Scratch scratch;
  const unsigned int row_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  const Dflash2RowsMass merged = merge_masses(
      masses + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_SHARDS,
      DFLASH2_ROWS_SHARDS);
  const Row<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, __fadd_rn(merged.maximum, logf(merged.sum))};
  const OrderBoundary all{ROWS_NO_KEY, 0u};
  unsigned int count = 0u;
  if (merged.admitted > 0u && merged.admitted <= params.top_k) {
    count = gather(row, LogitOrder{}, ROWS_LOWEST_KEY, all, scratch, thread_index);
  } else if (merged.admitted > 0u) {
    Bracket bracket{
        ROWS_LOWEST_KEY, logit_key(__fsub_rn(merged.maximum, row.lse)) + 1u,
        merged.admitted, 0u};
    bracket = narrow(
        row, LogitOrder{}, bracket, params.top_k, scratch, thread_index, lane,
        simd_group);
    if (bracket.lo_count <= ROWS_THREADS) {
      count = rows_min_u32(
          gather(row, LogitOrder{}, bracket.lo, all, scratch, thread_index),
          params.top_k);
    } else {
      const unsigned int need = params.top_k - bracket.hi_count;
      const TieOrder tie{bracket.lo};
      Bracket tied{1u, row.vocabulary + 1u, bracket.lo_count - bracket.hi_count, 0u};
      tied = narrow(row, tie, tied, need, scratch, thread_index, lane, simd_group);
      gather(row, tie, tied.lo, all, scratch, thread_index);
      if (thread_index == 0u)
        scratch.last = scratch.ids[need - 1u];
      __syncthreads();
      const OrderBoundary end{bracket.lo, scratch.last};
      count = rows_min_u32(
          gather(row, LogitOrder{}, bracket.lo, end, scratch, thread_index),
          params.top_k);
    }
  }
  if (thread_index != 0u)
    return;
  float* record = records + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_RECORD;
  if (count == 0u) {
    record[0] = ROWS_NAN;
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  decide_row(
      count, row_index, draft_ids, candidate_ids, candidate_probabilities,
      uniforms[row_index], record, params, scratch);
}
)cuda"
R"cuda(
__device__ __forceinline__ unsigned int full_range_tokens(unsigned int vocabulary) {
  return ((vocabulary + DFLASH2_ROWS_FULL_RANGES * 32u - 1u) /
          (DFLASH2_ROWS_FULL_RANGES * 32u)) *
         32u;
}

__device__ __forceinline__ bool keeps_rule(
    unsigned int key, unsigned int token, Dflash2RowsRule rule) {
  return key > rule.key ||
         (key == rule.key && token >= rule.first_id && token <= rule.last_id);
}

struct FullRowMeta {
  float maximum;
  float lse;
  float peak;
  unsigned int filtered;
  Dflash2RowsRule rule;
};

__device__ __forceinline__ FullRowMeta load_full_row_meta(
    const Dflash2RowsMass* masses, const Dflash2RowsRule* rules,
    unsigned int row_index, const Dflash2RowsParams& params) {
  const Dflash2RowsMass merged = merge_masses(
      masses + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_SHARDS,
      DFLASH2_ROWS_SHARDS);
  if (merged.admitted == 0u) {
    return FullRowMeta{
        merged.maximum, 0.0f, 0.0f, 1u, Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u}};
  }
  const bool has_rules = (params.filters & DFLASH2_ROWS_HAS_RULES) != 0u;
  const bool has_min_p = (params.filters & DFLASH2_ROWS_MIN_P) != 0u;
  if (!has_rules && !has_min_p) {
    const float peak = scaled_logit(merged.maximum, params.inverse_temperature);
    return FullRowMeta{
        merged.maximum, 0.0f, peak, 0u, Dflash2RowsRule{ROWS_NO_KEY, 0u, 0xffffffffu, 0u}};
  }
  const float lse = __fadd_rn(merged.maximum, logf(merged.sum));
  if (!isfinite(lse)) {
    return FullRowMeta{
        merged.maximum, lse, 0.0f, 1u, Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u}};
  }
  const float max_lp = __fsub_rn(merged.maximum, lse);
  const float peak = scaled_logit(max_lp, params.inverse_temperature);
  Dflash2RowsRule rule;
  if (has_rules) {
    rule = rules[row_index];
  } else {
    const float limit = __fadd_rn(max_lp, logf(params.min_p));
    rule = Dflash2RowsRule{logit_key(limit), 0u, 0xffffffffu, 0u};
  }
  return FullRowMeta{merged.maximum, lse, peak, 1u, rule};
}

template <int IsBf16>
struct FullRow {
  const typename LogitTraits<IsBf16>::type* logits;
  unsigned int vocabulary;
  FullRowMeta meta;
  float inverse_temperature;

  __device__ __forceinline__ bool is_kept(
      float raw, unsigned int token, float& weight) const {
    if (!selectable(raw)) {
      weight = 0.0f;
      return false;
    }
    if (meta.filtered == 0u) {
      const float scaled = scaled_logit(raw, inverse_temperature);
      const float delta = isfinite(meta.peak)
          ? __fsub_rn(scaled, meta.peak)
          : __fmul_rn(__fsub_rn(raw, meta.maximum), inverse_temperature);
      weight = expf(delta);
      return true;
    }
    const float lp = __fsub_rn(raw, meta.lse);
    const unsigned int key = logit_key(lp);
    if (!keeps_rule(key, token, meta.rule)) {
      weight = 0.0f;
      return false;
    }
    const float scaled = scaled_logit(lp, inverse_temperature);
    weight = expf(__fsub_rn(scaled, meta.peak));
    return true;
  }
};

struct AscBracket {
  unsigned int lo;
  unsigned int hi;
  unsigned int lo_count;
  unsigned int hi_count;
  float lo_mass;
};

struct FullSearchScratch {
  unsigned int counts[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  float masses[ROWS_SIMDGROUPS][ROWS_PIVOTS];
  unsigned int total_counts[ROWS_PIVOTS];
  float total_masses[ROWS_PIVOTS];
  unsigned int gathered;
  unsigned int keys[ROWS_THREADS];
  unsigned int ids[ROWS_THREADS];
  Dflash2RowsRule rule;
};

__device__ __forceinline__ void place_pivots_asc(
    AscBracket bracket, unsigned int* pivots) {
  const unsigned long long width = bracket.hi - bracket.lo;
  const unsigned int scaled = ROWS_PIVOTS - ROWS_KEY_PIVOTS - 1u;
  const float top = key_logit(bracket.hi - 1u);
  const float bottom = key_logit(bracket.lo);
  const bool open = bracket.lo == ROWS_LOWEST_KEY;
  for (unsigned int pivot = 0u; pivot < scaled; ++pivot) {
    const float value = open
        ? __fsub_rn(top, __fmul_rn(0.5f, exp2f(static_cast<float>(scaled - 1u - pivot))))
        : __fadd_rn(
              bottom,
              __fdiv_rn(
                  __fmul_rn(__fsub_rn(top, bottom), static_cast<float>(pivot + 1u)),
                  static_cast<float>(scaled + 1u)));
    pivots[pivot] = rows_clamp_u32(logit_key(value), bracket.lo, bracket.hi - 1u);
  }
  pivots[scaled] = bracket.hi - 1u;
  for (unsigned int pivot = 0u; pivot < ROWS_KEY_PIVOTS; ++pivot) {
    pivots[scaled + 1u + pivot] = bracket.lo +
        static_cast<unsigned int>(width * (pivot + 1u) / (ROWS_KEY_PIVOTS + 1u));
  }
}

template <int IsBf16>
__device__ __forceinline__ void measure_pivots_below(
    Row<IsBf16> row, AscBracket bracket, const unsigned int* pivots,
    FullSearchScratch& scratch, unsigned int thread_index, unsigned int lane,
    unsigned int simd_group) {
  unsigned int counts[ROWS_PIVOTS];
  float masses[ROWS_PIVOTS];
  unsigned int highest = pivots[0];
  for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
    counts[pivot] = 0u;
    masses[pivot] = 0.0f;
    highest = rows_max_u32(highest, pivots[pivot]);
  }
  for (unsigned int token = thread_index; token < row.vocabulary;
       token += ROWS_THREADS) {
    const float raw = LogitTraits<IsBf16>::load(row.logits, token);
    if (!selectable(raw))
      continue;
    const float lp = __fsub_rn(raw, row.lse);
    const unsigned int key = logit_key(lp);
    if (key < bracket.lo || key >= highest)
      continue;
    const float weight = expf(lp);
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      const bool below = key < pivots[pivot];
      counts[pivot] += below ? 1u : 0u;
      masses[pivot] = __fadd_rn(masses[pivot], below ? weight : 0.0f);
    }
  }
  for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
    const unsigned int count = warp_sum_u32(counts[pivot]);
    const float mass = warp_sum_f32(masses[pivot]);
    if (lane == 0u) {
      scratch.counts[simd_group][pivot] = count;
      scratch.masses[simd_group][pivot] = mass;
    }
  }
  __syncthreads();
  if (thread_index < ROWS_PIVOTS) {
    unsigned int delta_count = 0u;
    float delta_mass = 0.0f;
    for (unsigned int simd = 0u; simd < ROWS_SIMDGROUPS; ++simd) {
      delta_count += scratch.counts[simd][thread_index];
      delta_mass = __fadd_rn(delta_mass, scratch.masses[simd][thread_index]);
    }
    scratch.total_counts[thread_index] = bracket.lo_count + delta_count;
    scratch.total_masses[thread_index] = __fadd_rn(bracket.lo_mass, delta_mass);
  }
  __syncthreads();
}

template <int IsBf16>
__device__ __forceinline__ AscBracket narrow_asc(
    Row<IsBf16> row, AscBracket bracket, float threshold,
    FullSearchScratch& scratch, unsigned int thread_index, unsigned int lane,
    unsigned int simd_group) {
  while (bracket.hi_count - bracket.lo_count > ROWS_THREADS &&
         bracket.hi - bracket.lo > 1u) {
    unsigned int pivots[ROWS_PIVOTS];
    place_pivots_asc(bracket, pivots);
    measure_pivots_below(
        row, bracket, pivots, scratch, thread_index, lane, simd_group);
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      const unsigned int p = pivots[pivot];
      if (p <= bracket.lo || p >= bracket.hi)
        continue;
      const unsigned int count = scratch.total_counts[pivot];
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
    __syncthreads();
  }
  return bracket;
}
)cuda"
R"cuda(
template <int IsBf16>
__device__ __forceinline__ unsigned int find_kth_tied_id(
    Row<IsBf16> row, unsigned int cut_key, unsigned int ties, unsigned int drop,
    FullSearchScratch& scratch, unsigned int thread_index, unsigned int lane,
    unsigned int simd_group) {
  unsigned int id_lo = 0u;
  unsigned int id_hi = row.vocabulary;
  unsigned int lo_count = 0u;
  unsigned int hi_count = ties;
  while (hi_count - lo_count > ROWS_THREADS && id_hi - id_lo > 1u) {
    unsigned int pivots[ROWS_PIVOTS];
    const unsigned long long width = id_hi - id_lo;
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      pivots[pivot] = id_lo +
          static_cast<unsigned int>(width * (pivot + 1u) / (ROWS_PIVOTS + 1u));
    }
    unsigned int counts[ROWS_PIVOTS];
    unsigned int highest = pivots[0];
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      counts[pivot] = 0u;
      highest = rows_max_u32(highest, pivots[pivot]);
    }
    for (unsigned int token = id_lo + thread_index; token < highest;
         token += ROWS_THREADS) {
      const float raw = LogitTraits<IsBf16>::load(row.logits, token);
      if (!selectable(raw) || logit_key(__fsub_rn(raw, row.lse)) != cut_key)
        continue;
      for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot)
        counts[pivot] += token < pivots[pivot] ? 1u : 0u;
    }
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      const unsigned int count = warp_sum_u32(counts[pivot]);
      if (lane == 0u)
        scratch.counts[simd_group][pivot] = count;
    }
    __syncthreads();
    if (thread_index < ROWS_PIVOTS) {
      unsigned int delta = 0u;
      for (unsigned int simd = 0u; simd < ROWS_SIMDGROUPS; ++simd)
        delta += scratch.counts[simd][thread_index];
      scratch.total_counts[thread_index] = lo_count + delta;
    }
    __syncthreads();
    for (unsigned int pivot = 0u; pivot < ROWS_PIVOTS; ++pivot) {
      const unsigned int p = pivots[pivot];
      if (p <= id_lo || p >= id_hi)
        continue;
      const unsigned int count = scratch.total_counts[pivot];
      if (count <= drop) {
        id_lo = p;
        lo_count = count;
      } else {
        id_hi = p;
        hi_count = count;
      }
    }
    __syncthreads();
  }
  if (thread_index == 0u)
    scratch.gathered = 0u;
  __syncthreads();
  for (unsigned int token = id_lo + thread_index; token < id_hi;
       token += ROWS_THREADS) {
    const float raw = LogitTraits<IsBf16>::load(row.logits, token);
    if (!selectable(raw) || logit_key(__fsub_rn(raw, row.lse)) != cut_key)
      continue;
    const unsigned int slot = atomicAdd(&scratch.gathered, 1u);
    if (slot < ROWS_THREADS)
      scratch.ids[slot] = token;
  }
  __syncthreads();
  const unsigned int gathered = rows_min_u32(scratch.gathered, ROWS_THREADS);
  unsigned int id = 0u;
  unsigned int rank = 0u;
  if (thread_index < gathered) {
    id = scratch.ids[thread_index];
    for (unsigned int other = 0u; other < gathered; ++other)
      rank += scratch.ids[other] < id ? 1u : 0u;
  }
  __syncthreads();
  if (thread_index < gathered)
    scratch.ids[rank] = id;
  __syncthreads();
  const unsigned int target_idx =
      gathered > 0u ? rows_min_u32(drop - lo_count, gathered - 1u) : 0u;
  const unsigned int cut_id = gathered > 0u ? scratch.ids[target_idx] : id_hi;
  __syncthreads();
  return cut_id;
}

template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_THREADS, 1) void dflash2_rows_full_search(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    Dflash2RowsRule* __restrict__ rules,
    const Dflash2RowsParams params) {
  __shared__ FullSearchScratch scratch;
  const unsigned int row_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  const Dflash2RowsMass merged = merge_masses(
      masses + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_SHARDS,
      DFLASH2_ROWS_SHARDS);
  const float lse = __fadd_rn(merged.maximum, logf(merged.sum));
  if (merged.admitted == 0u || !isfinite(lse)) {
    if (thread_index == 0u)
      rules[row_index] = Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
    return;
  }
  const Row<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, lse};
  const float max_lp = __fsub_rn(merged.maximum, lse);
  const unsigned int max_key = logit_key(max_lp);
  Dflash2RowsRule cut{ROWS_NO_KEY, 0u, 0xffffffffu, 0u};

  if ((params.filters & DFLASH2_ROWS_TOP_P) != 0u) {
    const float threshold = params.top_p_threshold;
    AscBracket bracket{ROWS_LOWEST_KEY, max_key + 1u, 0u, merged.admitted, 0.0f};
    bracket = narrow_asc(
        row, bracket, threshold, scratch, thread_index, lane, simd_group);
    const unsigned int span = bracket.hi_count - bracket.lo_count;
    if (span <= ROWS_THREADS) {
      if (thread_index == 0u)
        scratch.gathered = 0u;
      __syncthreads();
      for (unsigned int token = thread_index; token < row.vocabulary;
           token += ROWS_THREADS) {
        const float raw = LogitTraits<IsBf16>::load(row.logits, token);
        if (!selectable(raw))
          continue;
        const unsigned int key = logit_key(__fsub_rn(raw, row.lse));
        if (key < bracket.lo || key >= bracket.hi)
          continue;
        const unsigned int slot = atomicAdd(&scratch.gathered, 1u);
        if (slot < ROWS_THREADS) {
          scratch.keys[slot] = key;
          scratch.ids[slot] = token;
        }
      }
      __syncthreads();
      const unsigned int gathered = rows_min_u32(scratch.gathered, ROWS_THREADS);
      unsigned int key = 0u;
      unsigned int id = 0u;
      unsigned int rank = 0u;
      if (thread_index < gathered) {
        key = scratch.keys[thread_index];
        id = scratch.ids[thread_index];
        for (unsigned int other = 0u; other < gathered; ++other) {
          const unsigned int other_key = scratch.keys[other];
          rank += other_key < key ||
                          (other_key == key && scratch.ids[other] < id)
                      ? 1u
                      : 0u;
        }
      }
      __syncthreads();
      if (thread_index < gathered) {
        scratch.keys[rank] = key;
        scratch.ids[rank] = id;
      }
      __syncthreads();
      if (thread_index == 0u) {
        Dflash2RowsRule resolved = bracket.hi < max_key + 1u
            ? Dflash2RowsRule{bracket.hi, 0u, 0xffffffffu, 0u}
            : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
        float cumulative = bracket.lo_mass;
        for (unsigned int index = 0u; index < gathered; ++index) {
          cumulative = __fadd_rn(cumulative, expf(key_logit(scratch.keys[index])));
          if (cumulative > threshold) {
            resolved = Dflash2RowsRule{scratch.keys[index], scratch.ids[index], 0xffffffffu, 0u};
            break;
          }
        }
        scratch.rule = resolved;
      }
      __syncthreads();
      cut = scratch.rule;
    } else {
      const unsigned int cut_key = bracket.lo;
      const unsigned int ties = span;
      const float weight = expf(key_logit(cut_key));
      if (!(weight > 0.0f) ||
          __fadd_rn(bracket.lo_mass, __fmul_rn(static_cast<float>(ties), weight)) <= threshold) {
        cut = bracket.hi < max_key + 1u
            ? Dflash2RowsRule{bracket.hi, 0u, 0xffffffffu, 0u}
            : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
      } else {
        unsigned int drop = static_cast<unsigned int>(rows_clamp_f32(
            floorf(__fdiv_rn(__fsub_rn(threshold, bracket.lo_mass), weight)),
            0.0f, static_cast<float>(ties - 1u)));
        while (drop + 1u < ties &&
               __fadd_rn(bracket.lo_mass, __fmul_rn(static_cast<float>(drop + 1u), weight)) <=
                   threshold)
          ++drop;
        while (drop > 0u &&
               __fadd_rn(bracket.lo_mass, __fmul_rn(static_cast<float>(drop), weight)) > threshold)
          --drop;
        if (drop == 0u) {
          cut = Dflash2RowsRule{cut_key, 0u, 0xffffffffu, 0u};
        } else {
          const unsigned int cut_id = find_kth_tied_id(
              row, cut_key, ties, drop, scratch, thread_index, lane, simd_group);
          cut = Dflash2RowsRule{cut_key, cut_id, 0xffffffffu, 0u};
        }
      }
    }
  }

  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u &&
      cut.key != ROWS_ABOVE_ALL_KEY) {
    const unsigned int min_p_key = logit_key(__fadd_rn(max_lp, logf(params.min_p)));
    if (min_p_key <= max_key) {
      if (min_p_key > cut.key)
        cut = Dflash2RowsRule{min_p_key, 0u, 0xffffffffu, 0u};
    } else {
      unsigned int best = ROWS_NO_TOKEN;
      for (unsigned int token = thread_index; token < row.vocabulary;
           token += ROWS_THREADS) {
        const float raw = LogitTraits<IsBf16>::load(row.logits, token);
        if (!selectable(raw))
          continue;
        const unsigned int key = logit_key(__fsub_rn(raw, row.lse));
        if (key == max_key && keeps_rule(key, token, cut)) {
          best = token;
          break;
        }
      }
      const unsigned int simd_best = warp_min_u32(best);
      if (lane == 0u)
        scratch.counts[simd_group][0] = simd_best;
      __syncthreads();
      if (thread_index == 0u) {
        unsigned int min_id = ROWS_NO_TOKEN;
        for (unsigned int simd = 0u; simd < ROWS_SIMDGROUPS; ++simd)
          min_id = rows_min_u32(min_id, scratch.counts[simd][0]);
        cut = min_id != ROWS_NO_TOKEN
            ? Dflash2RowsRule{max_key, min_id, min_id, 0u}
            : Dflash2RowsRule{ROWS_ABOVE_ALL_KEY, 0u, 0u, 0u};
      }
    }
  }

  if (thread_index == 0u)
    rules[row_index] = cut;
}
)cuda"
R"cuda(
template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_THREADS, 1) void dflash2_rows_full_ranges(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    const Dflash2RowsRule* __restrict__ rules,
    Dflash2RowsRange* __restrict__ ranges,
    const Dflash2RowsParams params) {
  __shared__ FullRowMeta shared_meta;
  const unsigned int group = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  const unsigned int row_index = group / DFLASH2_ROWS_FULL_GROUPS;
  const unsigned int slice = group % DFLASH2_ROWS_FULL_GROUPS;
  if (thread_index == 0u)
    shared_meta = load_full_row_meta(masses, rules, row_index, params);
  __syncthreads();

  const FullRow<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, shared_meta, params.inverse_temperature};
  const unsigned int range_tokens = full_range_tokens(params.vocabulary);
  const unsigned int own = slice * ROWS_SIMDGROUPS + simd_group;
  const unsigned int begin = rows_min_u32(own * range_tokens, params.vocabulary);
  const unsigned int finish = rows_min_u32(begin + range_tokens, params.vocabulary);

  float sum = 0.0f;
  float comp = 0.0f;
  unsigned int last = 0u;
  unsigned int kept = 0u;
  unsigned int positive = 0u;
  float best_weight = -1.0f;
  unsigned int best_id = ROWS_NO_TOKEN;
  for (unsigned int first = begin; first < finish; first += 32u) {
    const unsigned int token = first + lane;
    if (token < finish) {
      float weight = 0.0f;
      if (row.is_kept(LogitTraits<IsBf16>::load(row.logits, token), token, weight)) {
        ++kept;
        if (weight > 0.0f) {
          kahan_add(sum, comp, weight);
          ++positive;
          last = token + 1u;
        }
        if (weight > best_weight) {
          best_weight = weight;
          best_id = token;
        }
      }
    }
  }
  const float simd_weight = warp_sum_f32(sum);
  const unsigned int simd_last = warp_max_u32(last);
  const unsigned int simd_kept = warp_sum_u32(kept);
  const unsigned int simd_positive = warp_sum_u32(positive);
  const float simd_best_weight = warp_max_f32(best_weight);
  const unsigned int simd_best_id =
      warp_min_u32(best_weight == simd_best_weight ? best_id : ROWS_NO_TOKEN);
  if (lane == 0u) {
    ranges[static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_FULL_RANGES + own] =
        Dflash2RowsRange{simd_weight,   simd_last,        simd_kept,
                         simd_positive, simd_best_weight, simd_best_id};
  }
}
)cuda"
R"cuda(
struct FullFinalizeScratch {
  FullRowMeta meta;
  float range_weights[DFLASH2_ROWS_FULL_RANGES];
  unsigned int range_last[DFLASH2_ROWS_FULL_RANGES];
  unsigned int range_kept[DFLASH2_ROWS_FULL_RANGES];
  unsigned int range_positive[DFLASH2_ROWS_FULL_RANGES];
  float range_best_weight[DFLASH2_ROWS_FULL_RANGES];
  unsigned int range_best_id[DFLASH2_ROWS_FULL_RANGES];
  unsigned int excluded[DFLASH2_ROWS_MAX_CANDIDATES];
  float cand_buf0[DFLASH2_ROWS_MAX_CANDIDATES];
  float cand_buf1[DFLASH2_ROWS_MAX_CANDIDATES];
  unsigned int unique_candidates;
  unsigned int kept_count;
  unsigned int drawn_range;
  float drawn_target;
  unsigned int drawn_token;
  float target_probability;
  float draft_probability;
  bool selected;
  bool excluding;
  bool empty;
};

template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_FINALIZE_THREADS) void dflash2_rows_full_finalize(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    const Dflash2RowsRule* __restrict__ rules,
    const Dflash2RowsRange* __restrict__ ranges,
    const int* __restrict__ draft_ids,
    const int* __restrict__ candidate_ids,
    const float* __restrict__ candidate_probabilities,
    const float* __restrict__ uniforms,
    float* __restrict__ records,
    const Dflash2RowsParams params) {
  __shared__ FullFinalizeScratch scratch;
  const unsigned int row_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  if (thread_index == 0u)
    scratch.meta = load_full_row_meta(masses, rules, row_index, params);
  const Dflash2RowsRange measured =
      ranges[static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_FULL_RANGES + thread_index];
  scratch.range_weights[thread_index] = measured.weight;
  scratch.range_last[thread_index] = measured.last;
  scratch.range_kept[thread_index] = measured.kept;
  scratch.range_positive[thread_index] = measured.positive;
  scratch.range_best_weight[thread_index] = measured.best_weight;
  scratch.range_best_id[thread_index] = measured.best_id;
  __syncthreads();

  const FullRow<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, scratch.meta, params.inverse_temperature};
  const unsigned int range_tokens = full_range_tokens(params.vocabulary);

  if (thread_index == 0u) {
    float total = 0.0f;
    float total_comp = 0.0f;
    unsigned int kept_count = 0u;
    float best_weight = -1.0f;
    unsigned int best_id = ROWS_NO_TOKEN;
    for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
      kahan_add(total, total_comp, scratch.range_weights[r]);
      kept_count += scratch.range_kept[r];
      const float bw = scratch.range_best_weight[r];
      const unsigned int bid = scratch.range_best_id[r];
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

    if (kept_count == 0u || !(total > 0.0f) || !(total < ROWS_INF)) {
      scratch.selected = true;
      scratch.empty = true;
    } else {
      scratch.empty = false;
      const bool drafted = row_index < params.drafted_rows &&
          ((params.filters & DFLASH2_ROWS_BONUS_SENTINEL) == 0u ||
           draft_ids[row_index] >= 0);
      const float uniform = uniforms[row_index];
      float target_weight = __fmul_rn(uniform, total);
      bool need_range_walk = true;

      if (drafted) {
        const int* candidates =
            candidate_ids + static_cast<unsigned long long>(row_index) * params.candidates;
        const float* probabilities =
            candidate_probabilities + static_cast<unsigned long long>(row_index) * params.candidates;
        const int draft = draft_ids[row_index];
        if (draft >= 0 && static_cast<unsigned int>(draft) < params.vocabulary) {
          float w = 0.0f;
          row.is_kept(
              LogitTraits<IsBf16>::load(row.logits, static_cast<unsigned int>(draft)),
              static_cast<unsigned int>(draft), w);
          scratch.target_probability = __fdiv_rn(w, total);
        }
        scratch.draft_probability = candidate_probability(
            candidates, probabilities, params.candidates, draft);

        unsigned int unique_count = 0u;
        float inside_mass = 0.0f;
        for (unsigned int i = 0u; i < params.candidates; ++i) {
          const int id = candidates[i];
          const float q = probabilities[i];
          if (id < 0 || static_cast<unsigned int>(id) >= params.vocabulary || !(q > 0.0f))
            continue;
          bool dup = false;
          for (unsigned int prev = 0u; prev < unique_count; ++prev) {
            if (scratch.excluded[prev] == static_cast<unsigned int>(id)) {
              dup = true;
              break;
            }
          }
          if (dup)
            continue;
          const unsigned int token = static_cast<unsigned int>(id);
          float w = 0.0f;
          row.is_kept(LogitTraits<IsBf16>::load(row.logits, token), token, w);
          if (w > 0.0f) {
            const unsigned int r = token / range_tokens;
            scratch.range_weights[r] = fmaxf(__fsub_rn(scratch.range_weights[r], w), 0.0f);
            if (scratch.range_positive[r] > 0u) {
              --scratch.range_positive[r];
              if (scratch.range_positive[r] == 0u)
                scratch.range_weights[r] = 0.0f;
            }
          }
          scratch.excluded[unique_count] = token;
          const float res = fmaxf(__fsub_rn(__fdiv_rn(w, total), q), 0.0f);
          scratch.cand_buf0[unique_count] = res;
          inside_mass = __fadd_rn(inside_mass, res);
          ++unique_count;
        }
        scratch.unique_candidates = unique_count;
        scratch.excluding = unique_count > 0u;

        float outside_weight = 0.0f;
        for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r)
          outside_weight = __fadd_rn(outside_weight, scratch.range_weights[r]);
        const float outside_mass = __fdiv_rn(outside_weight, total);
        const float residual_mass = __fadd_rn(inside_mass, outside_mass);

        if (!(residual_mass > 0.0f) || !(residual_mass < ROWS_INF)) {
          scratch.selected = true;
          scratch.drawn_token = best_id;
          need_range_walk = false;
        } else {
          const float point = __fmul_rn(uniform, residual_mass);
          float walked = 0.0f;
          unsigned int last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
          for (unsigned int i = 0u; i < unique_count; ++i) {
            if (!(scratch.cand_buf0[i] > 0.0f))
              continue;
            last_cand = i;
            walked = __fadd_rn(walked, scratch.cand_buf0[i]);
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
              scratch.drawn_token = last_cand < DFLASH2_ROWS_MAX_CANDIDATES
                  ? scratch.excluded[last_cand]
                  : best_id;
              need_range_walk = false;
            } else {
              target_weight = __fmul_rn(fmaxf(__fsub_rn(point, walked), 0.0f), total);
            }
          }
        }
      }

      if (need_range_walk) {
        float cumulative = 0.0f;
        unsigned int range_drawn = DFLASH2_ROWS_FULL_RANGES;
        float range_target = 0.0f;
        for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
          const float rw = scratch.range_weights[r];
          if (!(rw > 0.0f))
            continue;
          range_drawn = r;
          range_target = __fsub_rn(target_weight, cumulative);
          cumulative = __fadd_rn(cumulative, rw);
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
  __syncthreads();

  if (simd_group == 0u && !scratch.selected) {
    const unsigned int walked = scratch.drawn_range;
    const unsigned int walk_begin = rows_min_u32(walked * range_tokens, row.vocabulary);
    const unsigned int walk_finish = rows_min_u32(walk_begin + range_tokens, row.vocabulary);
    const float target = scratch.drawn_target;
    const bool excluding = scratch.excluding;
    const unsigned int unique_count = scratch.unique_candidates;
    float cumulative = 0.0f;
    unsigned int last = 0u;
    bool hit_found = false;
    for (unsigned int first = walk_begin; first < walk_finish && !hit_found;
         first += 32u) {
      const unsigned int token = first + lane;
      bool excluded = false;
      if (excluding && token < walk_finish) {
        for (unsigned int i = 0u; i < unique_count; ++i)
          excluded = excluded || scratch.excluded[i] == token;
      }
      float weight = 0.0f;
      if (token < walk_finish && !excluded)
        row.is_kept(LogitTraits<IsBf16>::load(row.logits, token), token, weight);
      last = rows_max_u32(last, warp_max_u32(weight > 0.0f ? token + 1u : 0u));
      const float prefix = warp_prefix_inclusive_sum_f32(weight, lane);
      const unsigned int hit = warp_min_u32(
          weight > 0.0f && __fadd_rn(cumulative, prefix) > target ? lane : 32u);
      if (hit < 32u) {
        if (lane == 0u)
          scratch.drawn_token = first + hit;
        hit_found = true;
      }
      cumulative = __fadd_rn(cumulative, __shfl_sync(0xffffffffu, prefix, 31));
    }
    if (!hit_found && lane == 0u && last > 0u)
      scratch.drawn_token = last - 1u;
  }
  __syncthreads();

  if (thread_index != 0u)
    return;
  float* record = records + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_RECORD;
  if (scratch.empty) {
    record[0] = ROWS_NAN;
    record[1] = 0.0f;
    record[2] = -1.0f;
    record[3] = 0.0f;
    return;
  }
  record[0] = scratch.target_probability;
  record[1] = scratch.draft_probability;
  record[2] = scratch.drawn_token == ROWS_NO_TOKEN
      ? -1.0f
      : static_cast<float>(scratch.drawn_token);
  record[3] = static_cast<float>(scratch.kept_count);
}
)cuda"
R"cuda(
__device__ __forceinline__ bool tree_reject_candidates(
    float* p, float* q, float& outside, const int* candidates,
    unsigned int cand_count, const int* row_draws,
    const float* row_child_uniforms, unsigned int& selected_token) {
  for (unsigned int child = 0u; child < DFLASH2_ROWS_TREE_CHILDREN; ++child) {
    const int drawn_i = row_draws[child];
    if (drawn_i < 0 || static_cast<unsigned int>(drawn_i) >= cand_count)
      break;
    const unsigned int drawn = static_cast<unsigned int>(drawn_i);
    if (!(q[drawn] > 0.0f))
      continue;
    if (__fmul_rn(row_child_uniforms[child], q[drawn]) < p[drawn]) {
      selected_token = static_cast<unsigned int>(candidates[drawn]);
      return true;
    }
    float residual = outside;
    for (unsigned int i = 0u; i < cand_count; ++i)
      residual = __fadd_rn(residual, fmaxf(__fsub_rn(p[i], q[i]), 0.0f));
    if (!(residual > 0.0f) || !isfinite(residual))
      break;
    const float inv_res = __fdiv_rn(1.0f, residual);
    if (!isfinite(inv_res))
      break;
    for (unsigned int i = 0u; i < cand_count; ++i)
      p[i] = __fmul_rn(fmaxf(__fsub_rn(p[i], q[i]), 0.0f), inv_res);
    outside = __fmul_rn(outside, inv_res);
    q[drawn] = 0.0f;
    float rest = 0.0f;
    for (unsigned int i = 0u; i < cand_count; ++i)
      rest = __fadd_rn(rest, q[i]);
    if (!(rest > 0.0f) || !isfinite(rest))
      break;
    const float inv_rest = __fdiv_rn(1.0f, rest);
    if (!isfinite(inv_rest))
      break;
    for (unsigned int i = 0u; i < cand_count; ++i)
      q[i] = __fmul_rn(q[i], inv_rest);
  }
  return false;
}

template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_THREADS, 1) void dflash2_rows_tree_select(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    const int* __restrict__ candidate_ids,
    const float* __restrict__ candidate_probabilities,
    const int* __restrict__ child_draws,
    const float* __restrict__ child_uniforms,
    const float* __restrict__ residual_uniforms,
    int* __restrict__ drawn_tokens,
    const Dflash2RowsParams params) {
  __shared__ Scratch scratch;
  const unsigned int row_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  const Dflash2RowsMass merged = merge_masses(
      masses + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_SHARDS,
      DFLASH2_ROWS_SHARDS);
  const Row<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, __fadd_rn(merged.maximum, logf(merged.sum))};
  const OrderBoundary all{ROWS_NO_KEY, 0u};
  unsigned int count = 0u;
  if (merged.admitted > 0u && merged.admitted <= params.top_k) {
    count = gather(row, LogitOrder{}, ROWS_LOWEST_KEY, all, scratch, thread_index);
  } else if (merged.admitted > 0u) {
    Bracket bracket{
        ROWS_LOWEST_KEY, logit_key(__fsub_rn(merged.maximum, row.lse)) + 1u,
        merged.admitted, 0u};
    bracket = narrow(
        row, LogitOrder{}, bracket, params.top_k, scratch, thread_index, lane,
        simd_group);
    if (bracket.lo_count <= ROWS_THREADS) {
      count = rows_min_u32(
          gather(row, LogitOrder{}, bracket.lo, all, scratch, thread_index),
          params.top_k);
    } else {
      const unsigned int need = params.top_k - bracket.hi_count;
      const TieOrder tie{bracket.lo};
      Bracket tied{1u, row.vocabulary + 1u, bracket.lo_count - bracket.hi_count, 0u};
      tied = narrow(row, tie, tied, need, scratch, thread_index, lane, simd_group);
      gather(row, tie, tied.lo, all, scratch, thread_index);
      if (thread_index == 0u)
        scratch.last = scratch.ids[need - 1u];
      __syncthreads();
      const OrderBoundary end{bracket.lo, scratch.last};
      count = rows_min_u32(
          gather(row, LogitOrder{}, bracket.lo, end, scratch, thread_index),
          params.top_k);
    }
  }
  if (thread_index != 0u)
    return;
  if (count == 0u) {
    drawn_tokens[row_index] = -1;
    return;
  }

  float cumulative = 0.0f;
  for (unsigned int end = count; end > 0u;) {
    unsigned int begin = end - 1u;
    while (begin > 0u && scratch.keys[begin - 1u] == scratch.keys[end - 1u])
      --begin;
    for (unsigned int index = begin; index < end; ++index) {
      cumulative = __fadd_rn(cumulative, expf(key_logit(scratch.keys[index])));
      scratch.kept[index] = (params.filters & DFLASH2_ROWS_TOP_P) == 0u ||
                                    cumulative > params.top_p_threshold
                                ? 1u
                                : 0u;
    }
    end = begin;
  }
  unsigned int first = count;
  for (unsigned int index = count; index > 0u; --index)
    first = scratch.kept[index - 1u] ? (index - 1u) : first;
  if ((params.filters & DFLASH2_ROWS_MIN_P) != 0u && first < count) {
    const float limit = __fadd_rn(key_logit(scratch.keys[first]), logf(params.min_p));
    for (unsigned int index = first + 1u; index < count; ++index)
      if (key_logit(scratch.keys[index]) < limit)
        scratch.kept[index] = 0u;
  }
  float peak = ROWS_NEG_INF;
  unsigned int kept = 0u;
  for (unsigned int index = 0u; index < count; ++index)
    if (scratch.kept[index]) {
      peak = fmaxf(
          peak, scaled_logit(key_logit(scratch.keys[index]), params.inverse_temperature));
      ++kept;
    }
  if (kept == 0u) {
    drawn_tokens[row_index] = -1;
    return;
  }
  float total = 0.0f;
  for (unsigned int index = 0u; index < count; ++index) {
    const float weight = scratch.kept[index]
        ? expf(__fsub_rn(
              scaled_logit(key_logit(scratch.keys[index]), params.inverse_temperature),
              peak))
        : 0.0f;
    scratch.weights[index] = weight;
    total = __fadd_rn(total, weight);
  }
  if (!(total > 0.0f) || !(total < ROWS_INF)) {
    drawn_tokens[row_index] = -1;
    return;
  }
  unsigned int best = first;
  for (unsigned int index = 0u; index < count; ++index) {
    scratch.weights[index] = __fdiv_rn(scratch.weights[index], total);
    if (scratch.kept[index] &&
        (scratch.weights[index] > scratch.weights[best] ||
         (scratch.weights[index] == scratch.weights[best] &&
          scratch.ids[index] < scratch.ids[best]))) {
      best = index;
    }
  }
  const unsigned int best_id = scratch.ids[best];
  const float uniform = residual_uniforms[row_index];
  const unsigned int cand_count = rows_min_u32(params.candidates, DFLASH2_ROWS_MAX_CANDIDATES);
  const int* row_draws =
      child_draws + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

  if (cand_count > 0u && row_draws[0] >= 0 &&
      static_cast<unsigned int>(row_draws[0]) < cand_count) {
    const int* candidates =
        candidate_ids + static_cast<unsigned long long>(row_index) * params.candidates;
    const float* probabilities =
        candidate_probabilities + static_cast<unsigned long long>(row_index) * params.candidates;
    const float* row_child_uniforms =
        child_uniforms + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_TREE_CHILDREN;
    float* p = scratch.tree_p;
    float* q = scratch.tree_q;
    unsigned int* seen_ids = scratch.tree_seen;
    unsigned int seen_count = 0u;
    for (unsigned int i = 0u; i < cand_count; ++i) {
      p[i] = 0.0f;
      q[i] = 0.0f;
      const int id = candidates[i];
      const float qi = probabilities[i];
      if (id < 0 || static_cast<unsigned int>(id) >= params.vocabulary ||
          !(qi > 0.0f) || !isfinite(qi))
        continue;
      bool dup = false;
      for (unsigned int prev = 0u; prev < seen_count; ++prev) {
        if (seen_ids[prev] == static_cast<unsigned int>(id)) {
          dup = true;
          break;
        }
      }
      if (dup)
        continue;
      seen_ids[seen_count++] = static_cast<unsigned int>(id);
      q[i] = qi;
      for (unsigned int k = 0u; k < count; ++k) {
        if (scratch.kept[k] == 1u && static_cast<int>(scratch.ids[k]) == id) {
          p[i] = scratch.weights[k];
          scratch.kept[k] = 2u;
          break;
        }
      }
    }
    float outside_orig = 0.0f;
    for (unsigned int k = 0u; k < count; ++k) {
      if (scratch.kept[k] == 1u)
        outside_orig = __fadd_rn(outside_orig, scratch.weights[k]);
    }
    float outside = outside_orig;
    unsigned int selected_token = ROWS_NO_TOKEN;
    if (tree_reject_candidates(
            p, q, outside, candidates, cand_count, row_draws,
            row_child_uniforms, selected_token)) {
      drawn_tokens[row_index] = static_cast<int>(selected_token);
      return;
    }
    float inside = 0.0f;
    for (unsigned int i = 0u; i < cand_count; ++i)
      inside = __fadd_rn(inside, p[i]);
    const float point = __fmul_rn(uniform, __fadd_rn(inside, outside));
    float walked = 0.0f;
    unsigned int last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
    for (unsigned int i = 0u; i < cand_count; ++i) {
      if (!(p[i] > 0.0f))
        continue;
      last_cand = i;
      walked = __fadd_rn(walked, p[i]);
      if (walked > point) {
        drawn_tokens[row_index] = candidates[i];
        return;
      }
    }
    if (!(outside > 0.0f) || !(outside_orig > 0.0f)) {
      drawn_tokens[row_index] = last_cand < DFLASH2_ROWS_MAX_CANDIDATES
          ? candidates[last_cand]
          : static_cast<int>(best_id);
      return;
    }
    const float out_target =
        __fmul_rn(__fdiv_rn(fmaxf(__fsub_rn(point, walked), 0.0f), outside), outside_orig);
    float out_walked = 0.0f;
    unsigned int out_token = ROWS_NO_TOKEN;
    for (unsigned int k = 0u; k < count; ++k) {
      if (scratch.kept[k] != 1u || !(scratch.weights[k] > 0.0f))
        continue;
      out_token = scratch.ids[k];
      out_walked = __fadd_rn(out_walked, scratch.weights[k]);
      if (out_walked > out_target)
        break;
    }
    drawn_tokens[row_index] =
        out_token == ROWS_NO_TOKEN ? static_cast<int>(best_id) : static_cast<int>(out_token);
    return;
  }

  float weight_sum = 0.0f;
  for (unsigned int k = 0u; k < count; ++k)
    if (scratch.kept[k])
      weight_sum = __fadd_rn(weight_sum, scratch.weights[k]);
  const float target = __fmul_rn(uniform, weight_sum);
  float walked = 0.0f;
  unsigned int token = best_id;
  for (unsigned int k = 0u; k < count; ++k) {
    if (!scratch.kept[k] || !(scratch.weights[k] > 0.0f))
      continue;
    token = scratch.ids[k];
    walked = __fadd_rn(walked, scratch.weights[k]);
    if (walked > target)
      break;
  }
  drawn_tokens[row_index] = static_cast<int>(token);
}
)cuda"
R"cuda(
template <int IsBf16>
__global__ __launch_bounds__(DFLASH2_ROWS_FINALIZE_THREADS) void dflash2_rows_tree_finalize(
    const typename LogitTraits<IsBf16>::type* __restrict__ logits,
    const Dflash2RowsMass* __restrict__ masses,
    const Dflash2RowsRule* __restrict__ rules,
    const Dflash2RowsRange* __restrict__ ranges,
    const int* __restrict__ candidate_ids,
    const float* __restrict__ candidate_probabilities,
    const int* __restrict__ child_draws,
    const float* __restrict__ child_uniforms,
    const float* __restrict__ residual_uniforms,
    int* __restrict__ drawn_tokens,
    const Dflash2RowsParams params) {
  __shared__ FullFinalizeScratch scratch;
  const unsigned int row_index = blockIdx.x;
  const unsigned int thread_index = threadIdx.x;
  const unsigned int lane = thread_index & 31u;
  const unsigned int simd_group = thread_index >> 5u;
  if (thread_index == 0u)
    scratch.meta = load_full_row_meta(masses, rules, row_index, params);
  const Dflash2RowsRange measured =
      ranges[static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_FULL_RANGES + thread_index];
  scratch.range_weights[thread_index] = measured.weight;
  scratch.range_last[thread_index] = measured.last;
  scratch.range_kept[thread_index] = measured.kept;
  scratch.range_positive[thread_index] = measured.positive;
  scratch.range_best_weight[thread_index] = measured.best_weight;
  scratch.range_best_id[thread_index] = measured.best_id;
  __syncthreads();

  const FullRow<IsBf16> row{
      logits + static_cast<unsigned long long>(row_index) * params.vocabulary,
      params.vocabulary, scratch.meta, params.inverse_temperature};
  const unsigned int range_tokens = full_range_tokens(params.vocabulary);

  if (thread_index == 0u) {
    float total = 0.0f;
    float total_comp = 0.0f;
    unsigned int kept_count = 0u;
    float best_weight = -1.0f;
    unsigned int best_id = ROWS_NO_TOKEN;
    for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
      kahan_add(total, total_comp, scratch.range_weights[r]);
      kept_count += scratch.range_kept[r];
      const float bw = scratch.range_best_weight[r];
      const unsigned int bid = scratch.range_best_id[r];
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

    if (kept_count == 0u || !(total > 0.0f) || !(total < ROWS_INF)) {
      scratch.selected = true;
      scratch.empty = true;
    } else {
      scratch.empty = false;
      const float uniform = residual_uniforms[row_index];
      float target_weight = __fmul_rn(uniform, total);
      bool need_range_walk = true;
      const unsigned int cand_count =
          rows_min_u32(params.candidates, DFLASH2_ROWS_MAX_CANDIDATES);
      const int* row_draws =
          child_draws + static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

      if (cand_count > 0u && row_draws[0] >= 0 &&
          static_cast<unsigned int>(row_draws[0]) < cand_count) {
        const int* candidates =
            candidate_ids + static_cast<unsigned long long>(row_index) * params.candidates;
        const float* probabilities = candidate_probabilities +
            static_cast<unsigned long long>(row_index) * params.candidates;
        const float* row_child_uniforms = child_uniforms +
            static_cast<unsigned long long>(row_index) * DFLASH2_ROWS_TREE_CHILDREN;

        float* p = scratch.cand_buf0;
        float* q = scratch.cand_buf1;
        unsigned int unique_count = 0u;
        for (unsigned int i = 0u; i < cand_count; ++i) {
          p[i] = 0.0f;
          q[i] = 0.0f;
          const int id = candidates[i];
          const float qi = probabilities[i];
          if (id < 0 || static_cast<unsigned int>(id) >= params.vocabulary ||
              !(qi > 0.0f) || !isfinite(qi))
            continue;
          bool dup = false;
          for (unsigned int prev = 0u; prev < unique_count; ++prev) {
            if (scratch.excluded[prev] == static_cast<unsigned int>(id)) {
              dup = true;
              break;
            }
          }
          if (dup)
            continue;
          const unsigned int token = static_cast<unsigned int>(id);
          float w = 0.0f;
          row.is_kept(LogitTraits<IsBf16>::load(row.logits, token), token, w);
          if (w > 0.0f) {
            const unsigned int r = token / range_tokens;
            scratch.range_weights[r] = fmaxf(__fsub_rn(scratch.range_weights[r], w), 0.0f);
            if (scratch.range_positive[r] > 0u) {
              --scratch.range_positive[r];
              if (scratch.range_positive[r] == 0u)
                scratch.range_weights[r] = 0.0f;
            }
          }
          scratch.excluded[unique_count++] = token;
          p[i] = __fdiv_rn(w, total);
          q[i] = qi;
        }
        scratch.unique_candidates = unique_count;
        scratch.excluding = unique_count > 0u;

        float outside_weight = 0.0f;
        for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r)
          outside_weight = __fadd_rn(outside_weight, scratch.range_weights[r]);
        float outside = __fdiv_rn(outside_weight, total);

        unsigned int selected_token = ROWS_NO_TOKEN;
        if (tree_reject_candidates(
                p, q, outside, candidates, cand_count, row_draws,
                row_child_uniforms, selected_token)) {
          scratch.selected = true;
          scratch.drawn_token = selected_token;
          need_range_walk = false;
        } else {
          float inside = 0.0f;
          for (unsigned int i = 0u; i < cand_count; ++i)
            inside = __fadd_rn(inside, p[i]);
          const float point = __fmul_rn(uniform, __fadd_rn(inside, outside));
          float walked = 0.0f;
          unsigned int last_cand = DFLASH2_ROWS_MAX_CANDIDATES;
          for (unsigned int i = 0u; i < cand_count; ++i) {
            if (!(p[i] > 0.0f))
              continue;
            last_cand = i;
            walked = __fadd_rn(walked, p[i]);
            if (walked > point) {
              scratch.selected = true;
              scratch.drawn_token = static_cast<unsigned int>(candidates[i]);
              need_range_walk = false;
              break;
            }
          }
          if (need_range_walk) {
            if (!(outside > 0.0f) || !(outside_weight > 0.0f)) {
              scratch.selected = true;
              scratch.drawn_token = last_cand < DFLASH2_ROWS_MAX_CANDIDATES
                  ? static_cast<unsigned int>(candidates[last_cand])
                  : best_id;
              need_range_walk = false;
            } else {
              target_weight = __fmul_rn(
                  __fdiv_rn(fmaxf(__fsub_rn(point, walked), 0.0f), outside),
                  outside_weight);
            }
          }
        }
      }

      if (need_range_walk) {
        float cumulative = 0.0f;
        unsigned int range_drawn = DFLASH2_ROWS_FULL_RANGES;
        float range_target = 0.0f;
        for (unsigned int r = 0u; r < DFLASH2_ROWS_FULL_RANGES; ++r) {
          const float rw = scratch.range_weights[r];
          if (!(rw > 0.0f))
            continue;
          range_drawn = r;
          range_target = __fsub_rn(target_weight, cumulative);
          cumulative = __fadd_rn(cumulative, rw);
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
  __syncthreads();

  if (simd_group == 0u && !scratch.selected) {
    const unsigned int walked = scratch.drawn_range;
    const unsigned int walk_begin = rows_min_u32(walked * range_tokens, row.vocabulary);
    const unsigned int walk_finish = rows_min_u32(walk_begin + range_tokens, row.vocabulary);
    const float target = scratch.drawn_target;
    const bool excluding = scratch.excluding;
    const unsigned int unique_count = scratch.unique_candidates;
    float cumulative = 0.0f;
    unsigned int last = 0u;
    bool hit_found = false;
    for (unsigned int first = walk_begin; first < walk_finish && !hit_found;
         first += 32u) {
      const unsigned int token = first + lane;
      bool excluded = false;
      if (excluding && token < walk_finish) {
        for (unsigned int i = 0u; i < unique_count; ++i)
          excluded = excluded || scratch.excluded[i] == token;
      }
      float weight = 0.0f;
      if (token < walk_finish && !excluded)
        row.is_kept(LogitTraits<IsBf16>::load(row.logits, token), token, weight);
      last = rows_max_u32(last, warp_max_u32(weight > 0.0f ? token + 1u : 0u));
      const float prefix = warp_prefix_inclusive_sum_f32(weight, lane);
      const unsigned int hit = warp_min_u32(
          weight > 0.0f && __fadd_rn(cumulative, prefix) > target ? lane : 32u);
      if (hit < 32u) {
        if (lane == 0u)
          scratch.drawn_token = first + hit;
        hit_found = true;
      }
      cumulative = __fadd_rn(cumulative, __shfl_sync(0xffffffffu, prefix, 31));
    }
    if (!hit_found && lane == 0u && last > 0u)
      scratch.drawn_token = last - 1u;
  }
  __syncthreads();

  if (thread_index != 0u)
    return;
  drawn_tokens[row_index] =
      (scratch.empty || scratch.drawn_token == ROWS_NO_TOKEN)
          ? -1
          : static_cast<int>(scratch.drawn_token);
}
)cuda"
