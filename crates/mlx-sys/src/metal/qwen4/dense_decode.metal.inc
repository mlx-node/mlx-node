R"metal(
// Keep MLX's affine8 qmv/qmv_fast lane ownership, K walk and F32
// accumulation. Only the storage dtypes differ: the original GGUF FP16
// sidecars and BF16 input are converted in registers instead of allocating
// three promoted arrays. The projection still rounds to BF16 once at output.
// ROWS activation rows share every weight read; each row keeps the single-row
// lane assignment, ascending K order and its own accumulator, so row j of an
// R-row call carries the bits of a one-row call on row j.
constexpr int VP = FAST ? 8 : 4;
constexpr int BLOCK = VP * 32;
int R = 1;
for (int a = 0; a + 1 < x_ndim; ++a) R *= x_shape[a];
const uint lane = thread_index_in_simdgroup;
const uint first = MIX
    ? threadgroup_position_in_grid.y * 2 + simdgroup_index_in_threadgroup
    : threadgroup_position_in_grid.y * (2 * RPS) + simdgroup_index_in_threadgroup * RPS;
if (first >= N) return;
const int row_base = int(threadgroup_position_in_grid.z) * TILE;
const int active = min(TILE, R - row_base);
if (active <= 0) return;

// Compile-time active row count `A` eliminates dynamic indexing into
// `result[A][RPS]`, `values[A][VP]`, and `sum[A]`, keeping all accumulators in
// registers (zero thread-local stack spills) while still compiling only two
// pipelines (`TILE = 1` and `TILE = 4`).
#define QWEN4_DENSE_DECODE_RUN(ACTIVE)                                                  \
  do {                                                                                  \
    constexpr int A = (ACTIVE);                                                         \
    if constexpr (MIX) {                                                                \
      float result[A][RPS] = {};                                                        \
      int base = 0;                                                                     \
      for (; base < (FAST ? K : K - BLOCK); base += BLOCK) {                            \
        float values[A][VP];                                                            \
        float sum[A];                                                                   \
        const int col = base + lane * VP;                                               \
        _Pragma("unroll")                                                               \
        for (int row = 0; row < A; ++row)                                               \
          sum[row] = load_vector<T,float,VP,8>(x + size_t(row_base + row) * K + col, values[row]); \
        _Pragma("unroll")                                                               \
        for (int r = 0; r < RPS; ++r) {                                                 \
          const size_t wrow = first + r * (N / 4);                                      \
          const auto codes = reinterpret_cast<const device uchar*>(w) + wrow * K + col; \
          const size_t side = wrow * (K / 32) + col / 32;                               \
          const float scale = float(scales[side]), bias = float(biases[side]);          \
          _Pragma("unroll")                                                             \
          for (int row = 0; row < A; ++row)                                             \
            result[row][r] += qdot<float,VP,8,false>(codes, values[row], scale, bias, sum[row]); \
        }                                                                               \
      }                                                                                 \
      if constexpr (!FAST) {                                                            \
        static_assert(K % VP == 0, "dense tail lanes must own complete packs");         \
        const int col = base + lane * VP;                                               \
        if (col < K) {                                                                  \
          float values[A][VP];                                                          \
          float sum[A];                                                                 \
          _Pragma("unroll")                                                             \
          for (int row = 0; row < A; ++row)                                             \
            sum[row] = load_vector<T,float,VP,8>(x + size_t(row_base + row) * K + col, values[row]); \
          _Pragma("unroll")                                                             \
          for (int r = 0; r < RPS; ++r) {                                               \
            const size_t wrow = first + r * (N / 4);                                    \
            const auto codes = reinterpret_cast<const device uchar*>(w) + wrow * K + col; \
            const size_t side = wrow * (K / 32) + col / 32;                             \
            const float scale = float(scales[side]), bias = float(biases[side]);        \
            _Pragma("unroll")                                                           \
            for (int row = 0; row < A; ++row)                                           \
              result[row][r] += qdot<float,VP,8,false>(codes, values[row], scale, bias, sum[row]); \
          }                                                                             \
        }                                                                               \
      }                                                                                 \
      _Pragma("unroll")                                                                 \
      for (int row = 0; row < A; ++row) {                                               \
        const int g_row = row_base + row;                                               \
        T total = T(0);                                                                 \
        if constexpr (MIX == 2) {                                                       \
          /* TrackFastMixer.upMixSource: independent stream products run in four        \
             lanes. Keep this kernel's one-column SIMD ownership and BF16 fold. */      \
          static_assert(RPS == 4, "four mixer streams");                                \
          float reduced[RPS];                                                           \
          _Pragma("unroll")                                                             \
          for (int r = 0; r < RPS; ++r) reduced[r] = simd_sum(result[row][r]);          \
          float product = 0;                                                            \
          if (lane < 4) {                                                               \
            const float low = metal::select(reduced[0], reduced[1], (lane & 1u) != 0);  \
            const float high = metal::select(reduced[2], reduced[3], (lane & 1u) != 0); \
            const T value = T(metal::select(low, high, (lane & 2u) != 0));              \
            product = float(T(sigmoid_table[as_type<ushort>(value)] * normed[size_t(g_row) * N + first + lane * (N / 4)])); \
          }                                                                             \
          _Pragma("unroll")                                                             \
          for (int r = 0; r < RPS; ++r) total = T(total + T(simd_shuffle(product, r))); \
        } else {                                                                        \
          _Pragma("unroll")                                                             \
          for (int r = 0; r < RPS; ++r) {                                               \
            const T value = T(simd_sum(result[row][r]));                                \
            const T product = T(sigmoid_table[as_type<ushort>(value)] * normed[size_t(g_row) * N + first + r * (N / 4)]); \
            total = T(total + product);                                                 \
          }                                                                             \
        }                                                                               \
        if (lane == 0) out[size_t(g_row) * (N / 4) + first] = T(total * T(0.25f));      \
      }                                                                                 \
    } else {                                                                            \
      float result[A][RPS] = {};                                                        \
      int base = 0;                                                                     \
      for (; base < (FAST ? K : K - BLOCK); base += BLOCK) {                            \
        float values[A][VP];                                                            \
        float sum[A];                                                                   \
        const int col = base + lane * VP;                                               \
        _Pragma("unroll")                                                               \
        for (int row = 0; row < A; ++row)                                               \
          sum[row] = load_vector<T,float,VP,8>(x + size_t(row_base + row) * K + col, values[row]); \
        _Pragma("unroll")                                                               \
        for (int r = 0; r < RPS; ++r) {                                                 \
          const size_t wrow = first + r;                                                \
          const auto codes = reinterpret_cast<const device uchar*>(w) + wrow * K + col; \
          const size_t side = wrow * (K / 32) + col / 32;                               \
          const float scale = float(scales[side]), bias = float(biases[side]);          \
          _Pragma("unroll")                                                             \
          for (int row = 0; row < A; ++row)                                             \
            result[row][r] += qdot<float,VP,8,false>(codes, values[row], scale, bias, sum[row]); \
        }                                                                               \
      }                                                                                 \
      if constexpr (!FAST) {                                                            \
        /* TrackFastMoE's FULLTAIL: admitted K values are multiples of 32, so           \
           every live tail lane owns a complete pack. Use the identical fixed-size      \
           arithmetic instead of runtime-indexed helpers that can spill registers. */   \
        static_assert(K % VP == 0, "dense tail lanes must own complete packs");         \
        const int col = base + lane * VP;                                               \
        if (col < K) {                                                                  \
          float values[A][VP];                                                          \
          float sum[A];                                                                 \
          _Pragma("unroll")                                                             \
          for (int row = 0; row < A; ++row)                                             \
            sum[row] = load_vector<T,float,VP,8>(x + size_t(row_base + row) * K + col, values[row]); \
          _Pragma("unroll")                                                             \
          for (int r = 0; r < RPS; ++r) {                                               \
            const size_t wrow = first + r;                                              \
            const auto codes = reinterpret_cast<const device uchar*>(w) + wrow * K + col; \
            const size_t side = wrow * (K / 32) + col / 32;                             \
            const float scale = float(scales[side]), bias = float(biases[side]);        \
            _Pragma("unroll")                                                           \
            for (int row = 0; row < A; ++row)                                           \
              result[row][r] += qdot<float,VP,8,false>(codes, values[row], scale, bias, sum[row]); \
          }                                                                             \
        }                                                                               \
      }                                                                                 \
      _Pragma("unroll")                                                                 \
      for (int row = 0; row < A; ++row) {                                               \
        const int g_row = row_base + row;                                               \
        _Pragma("unroll")                                                               \
        for (int r = 0; r < RPS; ++r) {                                                 \
          const float value = simd_sum(result[row][r]);                                 \
          if (lane == 0) out[size_t(g_row) * N + first + r] = T(value);                 \
        }                                                                               \
      }                                                                                 \
    }                                                                                   \
  } while (0)

if constexpr (TILE == 1) {
  QWEN4_DENSE_DECODE_RUN(1);
} else {
  switch (active) {
    case 4: QWEN4_DENSE_DECODE_RUN(4); break;
    case 3: QWEN4_DENSE_DECODE_RUN(3); break;
    case 2: QWEN4_DENSE_DECODE_RUN(2); break;
    default: QWEN4_DENSE_DECODE_RUN(1); break;
  }
}
#undef QWEN4_DENSE_DECODE_RUN
)metal"
