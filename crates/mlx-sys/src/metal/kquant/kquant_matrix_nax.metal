// Standalone Metal 4 (`-std=metal4.0 -O3`) instantiations of the Q4_K,
// uniform Q4_KU, and A4G64 Tiled64 zero-staging MatmulLaneQuads decode,
// fused SwiGLU store-epilogue, and fused argmax kernels (31 plain entrypoints,
// zero MLX header dependencies).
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

// Uniform q4ku@t64 UpWithGate SwiGLU epilogue (3 kernels: Height 8, 16, 32)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m8_swiglu_bf16,  kq_matrix::kFmtQ4KU,  8)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_swiglu_bf16, kq_matrix::kFmtQ4KU, 16)
DEFINE_Q4K_MATRIX_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_swiglu_bf16, kq_matrix::kFmtQ4KU, 32)

// Affine a4g64@t64 (3 kernels: Height 8, 16, 32 bf16)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m8_bf16,  kq_matrix::kFmtA4G64,  8, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m16_bf16, kq_matrix::kFmtA4G64, 16, bfloat)
DEFINE_Q4K_MATRIX_KERNEL(a4g64_qmm_matrix_nax_t64_m32_bf16, kq_matrix::kFmtA4G64, 32, bfloat)

#define DEFINE_Q4K_COL_U_KERNEL(Name, Rows, Out)                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device float2* biases [[buffer(2)]],                               \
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
    (void)scales;                                                              \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_u_impl<Rows, Out>(                                      \
        w, biases, x, y, partials, counters, K, N, splits, group, sg, lane,    \
        shared);                                                               \
  }

#define DEFINE_Q4K_COL_U_SWIGLU_KERNEL(Name, Rows)                             \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device float2* biases [[buffer(2)]],                               \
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
    (void)scales;                                                              \
    threadgroup kq_matrix::ColShared<Rows> shared;                             \
    kq_matrix::q4k_col_u_impl<Rows, bfloat, kq_matrix::kEpSwiglu>(             \
        w, biases, x, y, partials, counters, K, N, splits, group, sg, lane,    \
        shared, aux);                                                          \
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

// Uniform q4ku@t64 column decode (4 kernels: M = 1, 2 x {bf16, f32})
DEFINE_Q4K_COL_U_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_bf16, 1, bfloat)
DEFINE_Q4K_COL_U_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_bf16, 2, bfloat)
DEFINE_Q4K_COL_U_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_f32,  1, float)
DEFINE_Q4K_COL_U_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_f32,  2, float)

// Uniform q4ku@t64 column UpWithGate SwiGLU epilogue (2 kernels: M = 1, 2)
DEFINE_Q4K_COL_U_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m1_swiglu_bf16, 1)
DEFINE_Q4K_COL_U_SWIGLU_KERNEL(q4k_qmm_matrix_nax_t64_u_col_m2_swiglu_bf16, 2)

// Affine a4g64@t64 column decode (2 kernels: M = 1, 2 bf16)
DEFINE_A4G64_COL_KERNEL(a4g64_qmm_matrix_nax_t64_col_m1_bf16, 1, bfloat)
DEFINE_A4G64_COL_KERNEL(a4g64_qmm_matrix_nax_t64_col_m2_bf16, 2, bfloat)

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

#define DEFINE_Q4K_MATRIX_U_ARGMAX_P1_KERNEL(Name, Height)                     \
  [[kernel, max_total_threads_per_threadgroup(256)]] void Name(                \
      const device uint32_t* w [[buffer(0)]],                                  \
      const device uint8_t* scales [[buffer(1)]],                              \
      const device float2* biases [[buffer(2)]],                               \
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
    (void)scales;                                                              \
    threadgroup kq_matrix::MatrixArgmaxShared shared;                          \
    kq_matrix::q4k_matrix_nax_u_argmax_p1_impl<Height>(                        \
        w, biases, x, partial_vals, partial_ids, K, N, M, softcap, group, sg,  \
        lane, shared);                                                         \
  }

// Uniform q4ku@t64 fused 2-stage argmax (3 kernels: m16 p1, m32 p1, p2)
DEFINE_Q4K_MATRIX_U_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m16_argmax_p1, 16)
DEFINE_Q4K_MATRIX_U_ARGMAX_P1_KERNEL(q4k_qmm_matrix_nax_t64_u_m32_argmax_p1, 32)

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
// clang-format on
