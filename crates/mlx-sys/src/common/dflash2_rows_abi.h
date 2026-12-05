#pragma once
#if defined(__METAL_VERSION__)
using Dflash2RowsWord = uint;
#elif defined(__CUDACC_RTC__) || defined(__CUDACC__)
using Dflash2RowsWord = unsigned int;
#else
#include <cstdint>
using Dflash2RowsWord = uint32_t;
#endif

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

// One dispatch over `rows` logits rows of `vocabulary` elements. The first
// `drafted_rows` rows follow a draft token and hold `candidates` draft
// candidates each. `top_k` is in 0..=DFLASH2_ROWS_MAX_TOP_K (`0` disables
// top-k and runs the full-vocabulary kernels).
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

// One shard's share of a row's softmax denominator at temperature 1.
struct Dflash2RowsMass {
  float maximum;
  float sum;
  Dflash2RowsWord admitted;
};

// Kept-token rule for one row when top_k == 0: a selectable token with
// temperature-1 logprob key `k` and id `t` is kept iff
// `k > key || (k == key && t >= first_id && t <= last_id)`.
struct Dflash2RowsRule {
  Dflash2RowsWord key;
  Dflash2RowsWord first_id;
  Dflash2RowsWord last_id;
  Dflash2RowsWord pad;
};

// One range's share of a top_k == 0 row's unnormalized target distribution.
struct Dflash2RowsRange {
  float weight;
  Dflash2RowsWord last;
  Dflash2RowsWord kept;
  Dflash2RowsWord positive;
  float best_weight;
  Dflash2RowsWord best_id;
};
