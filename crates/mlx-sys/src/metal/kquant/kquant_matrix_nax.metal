// Standalone Metal 4 (`-std=metal4.0 -O3`) instantiations of the Q4_K,
// uniform Q4_KU, A4G64, Q5_K, Q6_K, IQ3_S, and fused dual-quant Tiled64
// zero-staging MatmulLaneQuads decode, fused SwiGLU store-epilogue, fused
// stacked gate|up SwiGLU, fused argmax, and fused 2-stage top-64 kernels
// (116 plain entrypoints, zero MLX header dependencies).
#pragma clang fp reassociate(off)

#include "kquant_matrix_nax.h"

using namespace metal;

// clang-format off
#define DEFINE_Q4K_MATRIX_KERNEL(Name, Fmt, Height, Out)                       \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device Out* y [[buffer(4)]],                                             \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N [[buffer(8)]],                                    \
      const constant uint& splits [[buffer(9)]],                               \
      const constant uint& M [[buffer(10)]],                                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixShared<Height> shared;                        \
    kq_matrix::q4k_matrix_nax_impl<Fmt, Height, Out>(                          \
        w, scales, biases, x, y, partials, counters, K, N, splits, M, group,   \
        sg, lane, shared);                                                     \
  }

#define DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(Name, Fmt, Height)                     \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device bfloat* y [[buffer(4)]],                                          \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N [[buffer(8)]],                                    \
      const constant uint& splits [[buffer(9)]],                               \
      const constant uint& M [[buffer(10)]],                                   \
      const device bfloat* aux [[buffer(11)]],                                 \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixShared<Height> shared;                        \
    kq_matrix::q4k_matrix_nax_impl<Fmt, Height, bfloat, kq_matrix::kEpSwiglu>( \
        w, scales, biases, x, y, partials, counters, K, N, splits, M, group,   \
        sg, lane, shared, aux);                                                \
  }

// General q4k@t64 (6 kernels: Height 8, 16, 32 x {bf16, f32})
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m8_bf16,    kq_matrix::kFmtQ4K,   8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m16_bf16,   kq_matrix::kFmtQ4K,  16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m32_bf16,   kq_matrix::kFmtQ4K,  32, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m8_f32,     kq_matrix::kFmtQ4K,   8, float)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m16_f32,    kq_matrix::kFmtQ4K,  16, float)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_m32_f32,    kq_matrix::kFmtQ4K,  32, float)

// Uniform q4ku@t64 (6 kernels: Height 8, 16, 32 x {bf16, f32})
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m8_bf16,  kq_matrix::kFmtQ4KU,  8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_bf16, kq_matrix::kFmtQ4KU, 16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_bf16, kq_matrix::kFmtQ4KU, 32, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m8_f32,   kq_matrix::kFmtQ4KU,  8, float)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_f32,  kq_matrix::kFmtQ4KU, 16, float)
DEFINE_Q4K_MATRIX_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_f32,  kq_matrix::kFmtQ4KU, 32, float)

// General q4k@t64 UpWithGate SwiGLU epilogue (3 kernels: Height 8, 16, 32)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_m8_swiglu_bf16,    kq_matrix::kFmtQ4K,   8)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_m16_swiglu_bf16,   kq_matrix::kFmtQ4K,  16)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_m32_swiglu_bf16,   kq_matrix::kFmtQ4K,  32)

// Uniform q4ku@t64 UpWithGate SwiGLU epilogue (3 kernels: Height 8, 16, 32)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m8_swiglu_bf16,  kq_matrix::kFmtQ4KU,  8)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_swiglu_bf16, kq_matrix::kFmtQ4KU, 16)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_swiglu_bf16, kq_matrix::kFmtQ4KU, 32)

// Affine a4g64@t64 (3 kernels: Height 8, 16, 32 bf16)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m8_bf16,  kq_matrix::kFmtA4G64,  8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m16_bf16, kq_matrix::kFmtA4G64, 16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m32_bf16, kq_matrix::kFmtA4G64, 32, bfloat)

// Q5_K & Q6_K Tiled64 (6 kernels: Height 8, 16, 32 bf16)
DEFINE_Q4K_MATRIX_KERNEL(q5k_qmm_matrix_nax_t64_m8_bf16,    kq_matrix::kFmtQ5K,    8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q5k_qmm_matrix_nax_t64_m16_bf16,   kq_matrix::kFmtQ5K,   16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q5k_qmm_matrix_nax_t64_m32_bf16,   kq_matrix::kFmtQ5K,   32, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q6k_qmm_matrix_nax_t64_m8_bf16,    kq_matrix::kFmtQ6K,    8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q6k_qmm_matrix_nax_t64_m16_bf16,   kq_matrix::kFmtQ6K,   16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(q6k_qmm_matrix_nax_t64_m32_bf16,   kq_matrix::kFmtQ6K,   32, bfloat)

// IQ3_S Tiled64 (3 kernels: Height 8, 16, 32 bf16; constant kq_iq3s_grid)
DEFINE_Q4K_MATRIX_KERNEL(iq3s_qmm_matrix_nax_t64_m8_bf16,  kq_matrix::kFmtIQ3S,   8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(iq3s_qmm_matrix_nax_t64_m16_bf16, kq_matrix::kFmtIQ3S,  16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(iq3s_qmm_matrix_nax_t64_m32_bf16, kq_matrix::kFmtIQ3S,  32, bfloat)

// IQ3_S Tiled64 UpWithGate SwiGLU epilogue (3 kernels: Height 8, 16, 32)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(iq3s_qmm_matrix_nax_t64_m8_swiglu_bf16,  kq_matrix::kFmtIQ3S,  8)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(iq3s_qmm_matrix_nax_t64_m16_swiglu_bf16, kq_matrix::kFmtIQ3S, 16)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(iq3s_qmm_matrix_nax_t64_m32_swiglu_bf16, kq_matrix::kFmtIQ3S, 32)

#define DEFINE_Q4K_COL_KERNEL(Name, Fmt, Rows, Out)                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device Out* y [[buffer(4)]],                                             \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N [[buffer(8)]],                                    \
      const constant uint& splits [[buffer(9)]],                               \
      uint2 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_impl<Fmt, Rows, Out>(                                   \
        w, scales, biases, x, y, partials, counters, K, N, splits, group, sg,  \
        lane, shared);                                                         \
  }

#define DEFINE_Q4K_COL_SWIGLU_KERNEL(Name, Fmt, Rows)                          \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device bfloat* y [[buffer(4)]],                                          \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N [[buffer(8)]],                                    \
      const constant uint& splits [[buffer(9)]],                               \
      const device bfloat* aux [[buffer(10)]],                                 \
      uint2 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_impl<Fmt, Rows, bfloat, kq_matrix::kEpSwiglu>(          \
        w, scales, biases, x, y, partials, counters, K, N, splits, group, sg,  \
        lane, shared, aux);                                                    \
  }

#define DEFINE_A4G64_COL_KERNEL(Name, Rows, Out)                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device bfloat* scales [[buffer(1)]],                               \
      const device bfloat* biases [[buffer(2)]],                               \
      const device bfloat* x [[buffer(3)]],                                    \
      device Out* y [[buffer(4)]],                                             \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N [[buffer(8)]],                                    \
      const constant uint& splits [[buffer(9)]],                               \
      uint2 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::a4g64_col_impl<Rows, Out>(                                      \
        w, scales, biases, x, y, partials, counters, K, N, splits, group, sg,  \
        lane, shared);                                                         \
  }

// General q4k@t64 column decode (4 kernels: M = 1, 2 x {bf16, f32})
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_col_m1_bf16,   kq_matrix::kFmtQ4K,  1, bfloat)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_col_m2_bf16,   kq_matrix::kFmtQ4K,  2, bfloat)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_col_m1_f32,    kq_matrix::kFmtQ4K,  1, float)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_col_m2_f32,    kq_matrix::kFmtQ4K,  2, float)

// Uniform q4ku@t64 column decode (4 kernels: M = 1, 2 x {bf16, f32})
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_bf16, kq_matrix::kFmtQ4KU, 1, bfloat)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_bf16, kq_matrix::kFmtQ4KU, 2, bfloat)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_f32,  kq_matrix::kFmtQ4KU, 1, float)
DEFINE_Q4K_COL_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_f32,  kq_matrix::kFmtQ4KU, 2, float)

// General q4k@t64 column UpWithGate SwiGLU epilogue (2 kernels: M = 1, 2)
DEFINE_Q4K_COL_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_col_m1_swiglu_bf16,   kq_matrix::kFmtQ4K,  1)
DEFINE_Q4K_COL_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_col_m2_swiglu_bf16,   kq_matrix::kFmtQ4K,  2)

// Uniform q4ku@t64 column UpWithGate SwiGLU epilogue (2 kernels: M = 1, 2)
DEFINE_Q4K_COL_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_swiglu_bf16, kq_matrix::kFmtQ4KU, 1)
DEFINE_Q4K_COL_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_swiglu_bf16, kq_matrix::kFmtQ4KU, 2)

// Affine a4g64@t64 column decode (2 kernels: M = 1, 2 bf16)
DEFINE_A4G64_COL_KERNEL(a4g64_qmm_matrix_nax_t64_col_m1_bf16, 1, bfloat)
DEFINE_A4G64_COL_KERNEL(a4g64_qmm_matrix_nax_t64_col_m2_bf16, 2, bfloat)

// Q5_K, Q6_K, IQ3_S Tiled64 column decode (6 kernels: M = 1, 2 bf16)
DEFINE_Q4K_COL_KERNEL(q5k_qmm_matrix_nax_t64_col_m1_bf16,   kq_matrix::kFmtQ5K,  1, bfloat)
DEFINE_Q4K_COL_KERNEL(q5k_qmm_matrix_nax_t64_col_m2_bf16,   kq_matrix::kFmtQ5K,  2, bfloat)
DEFINE_Q4K_COL_KERNEL(q6k_qmm_matrix_nax_t64_col_m1_bf16,   kq_matrix::kFmtQ6K,  1, bfloat)
DEFINE_Q4K_COL_KERNEL(q6k_qmm_matrix_nax_t64_col_m2_bf16,   kq_matrix::kFmtQ6K,  2, bfloat)
DEFINE_Q4K_COL_KERNEL(iq3s_qmm_matrix_nax_t64_col_m1_bf16,  kq_matrix::kFmtIQ3S, 1, bfloat)
DEFINE_Q4K_COL_KERNEL(iq3s_qmm_matrix_nax_t64_col_m2_bf16,  kq_matrix::kFmtIQ3S, 2, bfloat)

// IQ3_S Tiled64 column UpWithGate SwiGLU epilogue (2 kernels: M = 1, 2)
DEFINE_Q4K_COL_SWIGLU_KERNEL(iq3s_qmm_matrix_nax_t64_col_m1_swiglu_bf16,  kq_matrix::kFmtIQ3S, 1)
DEFINE_Q4K_COL_SWIGLU_KERNEL(iq3s_qmm_matrix_nax_t64_col_m2_swiglu_bf16,  kq_matrix::kFmtIQ3S, 2)

#define DEFINE_DUAL_MATRIX_KERNEL(Name, FmtA, FmtB, Height)                    \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w_a [[buffer(0)]],                                \
      const device uint8_t* scales_a [[buffer(1)]],                            \
      const device void* biases_a [[buffer(2)]],                               \
      const device uint32_t* w_b [[buffer(3)]],                                \
      const device uint8_t* scales_b [[buffer(4)]],                            \
      const device void* biases_b [[buffer(5)]],                               \
      const device bfloat* x [[buffer(6)]],                                    \
      device bfloat* y [[buffer(7)]],                                          \
      device coherent(device) float* partials [[buffer(8)]],                   \
      device atomic_uint* counters [[buffer(9)]],                              \
      const constant uint& K [[buffer(10)]],                                   \
      const constant uint& N_a [[buffer(11)]],                                 \
      const constant uint& N_b [[buffer(12)]],                                 \
      const constant uint& splits [[buffer(13)]],                              \
      const constant uint& M [[buffer(14)]],                                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixShared<Height> shared;                        \
    kq_matrix::q4k_dual_matrix_nax_impl<FmtA, FmtB, Height>(                   \
        w_a, scales_a, biases_a, w_b, scales_b, biases_b, x, y, partials,      \
        counters, K, N_a, N_b, splits, M, group, sg, lane, shared);            \
  }

#define DEFINE_DUAL_COL_KERNEL(Name, FmtA, FmtB, Rows)                         \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w_a [[buffer(0)]],                                \
      const device uint8_t* scales_a [[buffer(1)]],                            \
      const device void* biases_a [[buffer(2)]],                               \
      const device uint32_t* w_b [[buffer(3)]],                                \
      const device uint8_t* scales_b [[buffer(4)]],                            \
      const device void* biases_b [[buffer(5)]],                               \
      const device bfloat* x [[buffer(6)]],                                    \
      device bfloat* y [[buffer(7)]],                                          \
      device coherent(device) float* partials [[buffer(8)]],                   \
      device atomic_uint* counters [[buffer(9)]],                              \
      const constant uint& K [[buffer(10)]],                                   \
      const constant uint& N_a [[buffer(11)]],                                 \
      const constant uint& N_b [[buffer(12)]],                                 \
      const constant uint& splits [[buffer(13)]],                              \
      uint2 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_dual_col_impl<FmtA, FmtB, Rows>(                            \
        w_a, scales_a, biases_a, w_b, scales_b, biases_b, x, y, partials,      \
        counters, K, N_a, N_b, splits, group, sg, lane, shared);               \
  }

#define DEFINE_DUAL_PAIR_KERNELS(Prefix, FmtA, FmtB)                           \
  DEFINE_DUAL_COL_KERNEL(Prefix##_qmm_dual_matrix_nax_t64_col_m1_bf16, FmtA, FmtB, 1)  \
  DEFINE_DUAL_COL_KERNEL(Prefix##_qmm_dual_matrix_nax_t64_col_m2_bf16, FmtA, FmtB, 2)  \
  DEFINE_DUAL_MATRIX_KERNEL(Prefix##_qmm_dual_matrix_nax_t64_m8_bf16,  FmtA, FmtB, 8)  \
  DEFINE_DUAL_MATRIX_KERNEL(Prefix##_qmm_dual_matrix_nax_t64_m16_bf16, FmtA, FmtB, 16) \
  DEFINE_DUAL_MATRIX_KERNEL(Prefix##_qmm_dual_matrix_nax_t64_m32_bf16, FmtA, FmtB, 32)

// Fused dual-quant 8-SG decode/small-batch kernels (20 kernels: 4 pairs x 5)
DEFINE_DUAL_PAIR_KERNELS(q5k_iq3s, kq_matrix::kFmtQ5K, kq_matrix::kFmtIQ3S)
DEFINE_DUAL_PAIR_KERNELS(q5k_q4k,  kq_matrix::kFmtQ5K, kq_matrix::kFmtQ4K)
DEFINE_DUAL_PAIR_KERNELS(q4k_iq3s, kq_matrix::kFmtQ4K, kq_matrix::kFmtIQ3S)
DEFINE_DUAL_PAIR_KERNELS(q6k_iq3s, kq_matrix::kFmtQ6K, kq_matrix::kFmtIQ3S)

#define DEFINE_MATRIX_SWIGLU_STACKED_256_KERNEL(Name, Fmt, Height)             \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device bfloat* y [[buffer(4)]],                                          \
      device coherent(device) float2* partials [[buffer(5)]],                  \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N_half [[buffer(8)]],                               \
      const constant uint& splits [[buffer(9)]],                               \
      const constant uint& M [[buffer(10)]],                                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixShared<Height> shared;                        \
    kq_matrix::q4k_matrix_nax_swiglu_stacked_impl<Fmt, Height>(                \
        w, scales, biases, x, y, partials, counters, K, N_half, splits, M,     \
        group, sg, lane, shared);                                              \
  }

#define DEFINE_MATRIX_SWIGLU_STACKED_512_KERNEL(Name, Fmt, Height, HasSplitK)  \
  [[kernel, max_total_threads_per_threadgroup(512)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device bfloat* y [[buffer(4)]],                                          \
      device coherent(device) float2* partials [[buffer(5)]],                  \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N_half [[buffer(8)]],                               \
      const constant uint& splits [[buffer(9)]],                               \
      const constant uint& M [[buffer(10)]],                                   \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixShared<Height> shared;                        \
    kq_matrix::q4k_matrix_nax_swiglu_stacked_512_impl<Fmt, Height, HasSplitK>( \
        w, scales, biases, x, y, partials, counters, K, N_half, splits, M,     \
        group, sg, lane, shared);                                              \
  }

#define DEFINE_COL_SWIGLU_STACKED_KERNEL(Name, Fmt, Rows)                      \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device bfloat* y [[buffer(4)]],                                          \
      device coherent(device) float* partials [[buffer(5)]],                   \
      device atomic_uint* counters [[buffer(6)]],                              \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& N_half [[buffer(8)]],                               \
      const constant uint& splits [[buffer(9)]],                               \
      uint2 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_swiglu_stacked_impl<Fmt, Rows>(                         \
        w, scales, biases, x, y, partials, counters, K, N_half, splits, group, \
        sg, lane, shared);                                                     \
  }

// Fused stacked gate|up SwiGLU kernels (19 kernels: Q4K/Q4KU/A4G64 x 5 +
// IQ3S x 4; M=8 uses 512T 32+32, M=16 uses 256T 16+16 for 4-bit and 512T
// 32+32 for IQ3_S, M=32 uses 512T 32+32 no-split for 4-bit).
#define DEFINE_SWIGLU_STACKED_4BIT_FAMILY(Prefix, Fmt)                         \
  DEFINE_COL_SWIGLU_STACKED_KERNEL(Prefix##_col_m1_swiglu_stacked_bf16, Fmt, 1) \
  DEFINE_COL_SWIGLU_STACKED_KERNEL(Prefix##_col_m2_swiglu_stacked_bf16, Fmt, 2) \
  DEFINE_MATRIX_SWIGLU_STACKED_512_KERNEL(Prefix##_m8_swiglu_stacked_bf16,  Fmt,  8, true)  \
  DEFINE_MATRIX_SWIGLU_STACKED_256_KERNEL(Prefix##_m16_swiglu_stacked_bf16, Fmt, 16)        \
  DEFINE_MATRIX_SWIGLU_STACKED_512_KERNEL(Prefix##_m32_swiglu_stacked_bf16, Fmt, 32, false)

DEFINE_SWIGLU_STACKED_4BIT_FAMILY(q4k_qmm_matrix_nax_t64,   kq_matrix::kFmtQ4K)
DEFINE_SWIGLU_STACKED_4BIT_FAMILY(q4k_qmm_matrix_nax_t64_u, kq_matrix::kFmtQ4KU)
DEFINE_SWIGLU_STACKED_4BIT_FAMILY(a4g64_qmm_matrix_nax_t64, kq_matrix::kFmtA4G64)

DEFINE_COL_SWIGLU_STACKED_KERNEL(iq3s_qmm_matrix_nax_t64_col_m1_swiglu_stacked_bf16, kq_matrix::kFmtIQ3S, 1)
DEFINE_COL_SWIGLU_STACKED_KERNEL(iq3s_qmm_matrix_nax_t64_col_m2_swiglu_stacked_bf16, kq_matrix::kFmtIQ3S, 2)
DEFINE_MATRIX_SWIGLU_STACKED_512_KERNEL(iq3s_qmm_matrix_nax_t64_m8_swiglu_stacked_bf16,  kq_matrix::kFmtIQ3S,  8, true)
DEFINE_MATRIX_SWIGLU_STACKED_512_KERNEL(iq3s_qmm_matrix_nax_t64_m16_swiglu_stacked_bf16, kq_matrix::kFmtIQ3S, 16, true)

// Uniform q4ku@t64 generic f32 / f16 fallback (2 kernels, any M >= 1)
[[kernel, max_total_threads_per_threadgroup(256)]] void q4k_qmm_t64_u_f32(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device float2* biases [[buffer(2)]],
    const device float* x [[buffer(3)]],
    device float* y [[buffer(4)]],
    const constant uint& K [[buffer(5)]],
    const constant uint& N [[buffer(6)]],
    const constant uint& M [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  (void)scales;
  threadgroup kq_matrix::GenericShared shared;
  kq_matrix::q4k_generic_u_impl<float>(
      w, biases, x, y, K, N, M, group, sg, lane, shared);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void q4k_qmm_t64_u_f16(
    const device uint32_t* w [[buffer(0)]],
    const device uint8_t* scales [[buffer(1)]],
    const device float2* biases [[buffer(2)]],
    const device half* x [[buffer(3)]],
    device half* y [[buffer(4)]],
    const constant uint& K [[buffer(5)]],
    const constant uint& N [[buffer(6)]],
    const constant uint& M [[buffer(7)]],
    uint3 group [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  (void)scales;
  threadgroup kq_matrix::GenericShared shared;
  kq_matrix::q4k_generic_u_impl<half>(
      w, biases, x, y, K, N, M, group, sg, lane, shared);
}

#define DEFINE_Q4K_MATRIX_ARGMAX_P1_KERNEL(Name, Fmt, Height)                  \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device float* partial_vals [[buffer(4)]],                                \
      device int32_t* partial_ids [[buffer(5)]],                               \
      const constant uint& K [[buffer(6)]],                                    \
      const constant uint& N [[buffer(7)]],                                    \
      const constant uint& M [[buffer(8)]],                                    \
      const constant float& softcap [[buffer(9)]],                             \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixArgmaxShared shared;                          \
    kq_matrix::q4k_matrix_nax_argmax_p1_impl<Fmt, Height>(                     \
        w, scales, biases, x, partial_vals, partial_ids, K, N, M, softcap,     \
        group, sg, lane, shared);                                              \
  }

// General q4k@t64 fused 2-stage argmax stage 1 (4 kernels: col m1, col m2,
// m16 p1, m32 p1; reuses q4k_qmm_matrix_nax_t64_u_argmax_p2)
#define DEFINE_Q4K_COL_ARGMAX_P1_KERNEL(Name, Fmt, Rows)                       \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device float* partial_vals [[buffer(4)]],                                \
      device int32_t* partial_ids [[buffer(5)]],                               \
      const constant uint& K [[buffer(6)]],                                    \
      const constant uint& N [[buffer(7)]],                                    \
      const constant uint& M [[buffer(8)]],                                    \
      const constant float& softcap [[buffer(9)]],                             \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_argmax_p1_impl<Fmt, Rows>(                              \
        w, scales, biases, x, partial_vals, partial_ids, K, N, M, softcap,     \
        group, sg, lane, shared);                                              \
  }

DEFINE_Q4K_COL_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_col_m1_argmax_p1,   kq_matrix::kFmtQ4K,  1)
DEFINE_Q4K_COL_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_col_m2_argmax_p1,   kq_matrix::kFmtQ4K,  2)
DEFINE_Q4K_MATRIX_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_m16_argmax_p1,   kq_matrix::kFmtQ4K, 16)
DEFINE_Q4K_MATRIX_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_m32_argmax_p1,   kq_matrix::kFmtQ4K, 32)

// Uniform q4ku@t64 fused 2-stage argmax (5 kernels: col m1, col m2, m16 p1,
// m32 p1, p2)
DEFINE_Q4K_COL_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_argmax_p1, kq_matrix::kFmtQ4KU,  1)
DEFINE_Q4K_COL_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_argmax_p1, kq_matrix::kFmtQ4KU,  2)
DEFINE_Q4K_MATRIX_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_argmax_p1, kq_matrix::kFmtQ4KU, 16)
DEFINE_Q4K_MATRIX_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_argmax_p1, kq_matrix::kFmtQ4KU, 32)

[[kernel, max_total_threads_per_threadgroup(256)]] void
q4k_qmm_matrix_nax_t64_u_argmax_p2(
    const device float* partial_vals [[buffer(0)]],
    const device int32_t* partial_ids [[buffer(1)]],
    device int32_t* out_ids [[buffer(2)]],
    const constant uint& num_tiles [[buffer(3)]],
    const constant uint& M [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup kq_matrix::ArgmaxP2Shared shared;
  kq_matrix::q4k_matrix_nax_u_argmax_p2_impl(
      partial_vals, partial_ids, out_ids, num_tiles, M, row, sg, lane, shared);
}

#define DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(Name, Fmt, Height)                  \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device float* partial_vals [[buffer(4)]],                                \
      device uint32_t* partial_ids [[buffer(5)]],                              \
      device kq_matrix::TopKMass* partial_masses [[buffer(6)]],                \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& valid_vocab [[buffer(8)]],                          \
      const constant uint& M [[buffer(9)]],                                    \
      const constant uint& k_out [[buffer(10)]],                               \
      const constant float& softcap [[buffer(11)]],                            \
      const constant uint& suppressed_token [[buffer(12)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::MatrixTopK64Shared<Height> shared;                  \
    kq_matrix::q4k_matrix_nax_topk64_p1_impl<Fmt, Height, 8>(                  \
        w, scales, biases, x, partial_vals, partial_ids, partial_masses, K,    \
        valid_vocab, M, k_out, softcap, suppressed_token, group, sg, lane,     \
        shared);                                                               \
  }

#define DEFINE_Q4K_COL_TOPK64_P1_KERNEL(Name, Fmt, Rows)                       \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device void* biases [[buffer(2)]],                                 \
      const device bfloat* x [[buffer(3)]],                                    \
      device float* partial_vals [[buffer(4)]],                                \
      device uint32_t* partial_ids [[buffer(5)]],                              \
      device kq_matrix::TopKMass* partial_masses [[buffer(6)]],                \
      const constant uint& K [[buffer(7)]],                                    \
      const constant uint& valid_vocab [[buffer(8)]],                          \
      const constant uint& M [[buffer(9)]],                                    \
      const constant uint& k_out [[buffer(10)]],                               \
      const constant float& softcap [[buffer(11)]],                            \
      const constant uint& suppressed_token [[buffer(12)]],                    \
      uint3 group [[threadgroup_position_in_grid]],                            \
      ushort sg [[simdgroup_index_in_threadgroup]],                            \
      ushort lane [[thread_index_in_simdgroup]]) {                             \
    threadgroup kq_matrix::ColTopK64Shared<Rows> shared;                       \
    kq_matrix::q4k_col_topk64_p1_impl<Fmt, Rows, 8>(                           \
        w, scales, biases, x, partial_vals, partial_ids, partial_masses, K,    \
        valid_vocab, M, k_out, softcap, suppressed_token, group, sg, lane,     \
        shared);                                                               \
  }

// Fused 2-stage zero-DRAM target sampled softcap + suppressed + top-K (K <= 64)
// + full-vocab mass (11 kernels: Q4K & Q4KU x {col_m1, col_m2, m8, m16, m32} p1
// + shared p2)
DEFINE_Q4K_COL_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_col_m1_topk64_p1,     kq_matrix::kFmtQ4K,   1)
DEFINE_Q4K_COL_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_col_m2_topk64_p1,     kq_matrix::kFmtQ4K,   2)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_m8_topk64_p1,      kq_matrix::kFmtQ4K,   8)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_m16_topk64_p1,     kq_matrix::kFmtQ4K,  16)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_m32_topk64_p1,     kq_matrix::kFmtQ4K,  32)

DEFINE_Q4K_COL_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_topk64_p1,   kq_matrix::kFmtQ4KU,  1)
DEFINE_Q4K_COL_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_topk64_p1,   kq_matrix::kFmtQ4KU,  2)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m8_topk64_p1,    kq_matrix::kFmtQ4KU,  8)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_topk64_p1,   kq_matrix::kFmtQ4KU, 16)
DEFINE_Q4K_MATRIX_TOPK64_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_topk64_p1,   kq_matrix::kFmtQ4KU, 32)

[[kernel, max_total_threads_per_threadgroup(256)]] void
q4k_qmm_matrix_nax_t64_topk64_p2(
    const device float* partial_vals [[buffer(0)]],
    const device uint32_t* partial_ids [[buffer(1)]],
    const device kq_matrix::TopKMass* partial_masses [[buffer(2)]],
    device int32_t* out_ids [[buffer(3)]],
    device float* out_vals [[buffer(4)]],
    device kq_matrix::TopKMass* out_masses [[buffer(5)]],
    const constant uint& num_groups [[buffer(6)]],
    const constant uint& M [[buffer(7)]],
    const constant uint& k_out [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup kq_matrix::TopK64P2Shared shared;
  kq_matrix::q4k_matrix_nax_topk64_p2_impl(
      partial_vals, partial_ids, partial_masses, out_ids, out_vals, out_masses,
      num_groups, M, k_out, row, sg, lane, shared);
}

// ABI marker kernel proving `q4k_qmm_matrix_nax_t64_*_topk64_p{1,2}` decode
// packed high-bit flags (`kTopK64FlagSkipMass` / `kTopK64FlagAscending`) from
// `k_out_flags` (low byte `k_out` in `1..=64`). Host dispatch requires this
// symbol whenever `flags != 0` so a stale `MLX_PAGED_ATTN_METALLIB` override
// cannot interpret packed high bits as an out-of-bounds `k_out`.
[[kernel]] void q4k_qmm_matrix_nax_t64_topk64_flags_abi_v1(
    device uint* marker [[buffer(0)]],
    uint tid [[thread_position_in_grid]]) {
  if (tid == 0u) {
    marker[0] = 1u;
  }
}
// clang-format on
