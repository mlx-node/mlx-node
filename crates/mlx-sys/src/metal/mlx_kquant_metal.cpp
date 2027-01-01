// Metal dispatch for the K-quant primitives. The kernel choice, tile sizes and
// launch geometry mirror MLX's affine dispatcher in
// mlx/backend/metal/quantized.cpp; the kernels are prebuilt into
// paged_attn.metallib from metal/kquant/{kquant,kquant_nax,kquant_m8_nax}.metal.

#include "mlx_kquant.h"
#include "mlx_test_counters.h"

#ifdef MLX_NODE_METAL_ENABLED

#include "mlx/allocator.h"
#include "mlx/backend/common/broadcasting.h"
#include "mlx/backend/common/reduce.h"
#include "mlx/backend/common/utils.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/matmul.h"
#include "mlx/backend/metal/reduce.h"
#include "mlx/backend/metal/utils.h"
#include "mlx/config.h"
#include "mlx/transforms_impl.h"
#include "mlx/utils.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#include "mlx_kquant_register_plan.h"

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <string_view>
#include <unordered_map>

namespace mlx::core {
// Declared in mlx/backend/metal/kernels.h, which pulls in <fmt/format.h>
// (absent from the prebuilt MLX include tree).
MTL::ComputePipelineState *get_steel_gemm_splitk_accum_kernel(
    metal::Device &d, const std::string &kernel_name, const array &in,
    const array &out, bool axbpy);
} // namespace mlx::core

namespace mlx::core::kquant {

namespace {

const char *type_string(Dtype dtype) {
  switch (dtype) {
  case float32:
    return "float";
  case float16:
    return "float16_t";
  case bfloat16:
    return "bfloat16_t";
  default:
    break;
  }
  std::ostringstream msg;
  msg << "[kquant] Only float32, float16 and bfloat16 are supported but got "
      << dtype << ".";
  throw std::invalid_argument(msg.str());
}

} // namespace

// Kernel names, built the way kquant.metal / kquant_nax.metal instantiate
// them. The dispatchers below and metal_kernel_names() share these builders
// and parameter tables, so a name the dispatcher can request is a name the
// coverage test checks against the metallib.
namespace kernels {

constexpr Mode kModes[] = {Mode::Q6K,    Mode::Q4K,   Mode::Q5K,  Mode::Q3K,
                           Mode::IQ4NL,  Mode::IQ4XS, Mode::IQ3S, Mode::Q2K,
                           Mode::IQ2XXS, Mode::IQ2XS, Mode::IQ2S, Mode::IQ3XXS,
                           Mode::IQ1S,   Mode::IQ1M,  Mode::IQ3S8};
// The MLX affine modes: the Tiled64 kernels and dequantize only; a
// row-major affine matmul stays on MLX's own route (eval_gpu refuses it).
constexpr Mode kAffineModes[] = {Mode::A4G64, Mode::A8G64};
constexpr Dtype kTypes[] = {float32, float16, bfloat16};

// qmv_wide tiles 2..8 input vectors (multi-row matvecs only) at 8 k-lanes.
constexpr int kWideMinVectors = 2;
constexpr int kWideMaxVectors = 8;
constexpr int kWideKLanes = 8;
constexpr int kSplitKSmall = 8;
constexpr int kSplitKLarge = 32;

struct Tile {
  int bm, bn, bk, wm, wn;
};
constexpr Tile kNaxTile{64, 64, 64, 2, 2};
constexpr Tile kRhsTile{16, 32, 32, 1, 2};
// gather_qmm_rhs_nax: bm 32 below kRhsNaxWideRows rows per expert, else 64.
constexpr Tile kRhsNaxTiles[] = {{32, 64, 64, 2, 2}, {64, 64, 64, 2, 2}};
constexpr int kRhsNaxWideRows = 64;

// qmv_sg8 is bfloat16 only, for the modes kq_sg8::format decodes.
constexpr Dtype kSg8Type = bfloat16;
constexpr bool sg8_mode(Mode mode) {
  return mode == Mode::Q4K || mode == Mode::Q5K || mode == Mode::Q6K ||
         mode == Mode::IQ4XS;
}

std::string base(Mode mode, const char *family, Dtype type) {
  std::string name;
  concatenate(name, mode_name(mode), "_", family, "_", type_string(type),
              "_gs_", default_group_size(mode), "_b_", default_bits(mode));
  return name;
}
const char *batch(bool batched) { return batched ? "_batch_1" : "_batch_0"; }
const char *aligned(bool aligned_n) {
  return aligned_n ? "_alN_true" : "_alN_false";
}

std::string qmv(Mode m, Dtype t, bool fast, bool batched) {
  return base(m, fast ? "qmv_fast" : "qmv", t) + batch(batched);
}
std::string qmv_wide(Mode m, Dtype t, int vecs_per_tg, bool batched) {
  std::string name = base(m, "qmv_wide", t);
  concatenate(name, "_nv_", vecs_per_tg, "_kl_", kWideKLanes, batch(batched));
  return name;
}
// The Tiled64 layout ("_t64" family suffix, mlx_kquant.h): 2-D weights read
// as x @ w.T with N % 64 == 0, so only the transposed, aligned, unbatched
// kernels exist. M = 1 takes qmv_t64, so qmv_wide_t64 starts at nv_2.
std::string qmv_wide_t64(Mode m, Dtype t, int vecs_per_tg) {
  std::string name = base(m, "qmv_wide_t64", t);
  concatenate(name, "_nv_", vecs_per_tg, "_kl_", kWideKLanes, batch(false));
  return name;
}
// qmv_t64: the lane = row M = 1 matvec, rows_per_tg rows x k_splits
// simdgroups per threadgroup (kquant_qmv_t64 in kquant.h), the row's units
// in k_splits * (32 / rows_per_tg) chunks. Rows per threadgroup: the largest
// of 32 / 16 / 8 whose grid still holds 16 threadgroups per core, else 8
// (tiled_qmv_rows). A decode step is a dependency chain, so the matvec's
// latency, not its overlapped throughput, is what the step pays: with 32-row
// threadgroups (N / 32 of them) Gemma-4-E2B decode (N = 256..12288, 40
// cores) ran 5% behind MLX's qmv (N / 8 threadgroups); 8- and 16-row
// threadgroups close it (model decode 149-150 vs 150-152 tok/s, rows 32:
// 141-147), and their ring throughput is no lower at any N up to 27648
// (0.97-1.16x of MLX), so the 32-row tile is kept only where the grid is
// already dense. K splits: 16 whenever every chunk gets a whole 32-input
// unit, 8 below (overlapped throughput is the same for 8..32 splits at
// every K, within 3%; the shorter chains of 16 measured 3-8% lower latency
// at K <= 2560).
// The K-quant modes keep the 32-row threadgroup and the K >= 8192 split
// rule they shipped with (the Qwen3.8 GGUF decode is bit-for-bit what it
// was); the sub-tiles and the chunk-count split rule are the affine modes'.
constexpr int kTiledQmvKSplits[] = {8, 16};
constexpr int kTiledQmvRows[] = {32, 16, 8};
constexpr int kTiledQmvDenseGrid = 16;
constexpr int kTiledQmvLongK = 8192;
int tiled_qmv_rows(Mode m, int N, int cores) {
  if (!is_affine(m)) {
    return kTiledQmvRows[0];
  }
  for (int rows : kTiledQmvRows) {
    if (N / rows >= kTiledQmvDenseGrid * cores) {
      return rows;
    }
  }
  return kTiledQmvRows[2];
}
int tiled_qmv_k_splits(Mode m, int K, int rows) {
  if (!is_affine(m)) {
    return K >= kTiledQmvLongK ? kTiledQmvKSplits[1] : kTiledQmvKSplits[0];
  }
  const int chunks16 = kTiledQmvKSplits[1] * (32 / rows);
  return K / 32 >= chunks16 ? kTiledQmvKSplits[1] : kTiledQmvKSplits[0];
}
std::string qmv_t64(Mode m, Dtype t, int k_splits, int rows) {
  std::string name = base(m, "qmv_t64", t);
  concatenate(name, "_ks_", k_splits, "_rows_", rows);
  return name;
}
std::string qmv_sg8(Mode m, bool tiled = false, bool split = false) {
  return base(m, split ? (tiled ? "qmv_sg8_split_t64" : "qmv_sg8_split")
                       : (tiled ? "qmv_sg8_t64" : "qmv_sg8"), kSg8Type);
}
// qmm_m8_nax: M <= 32 bfloat16 on the tensor op; 64-column tiles and at
// most 8 K splits (kquant_m8_nax.h). The Tiled64 layout has the 8-, 16- and
// 32-row tiers (kM8NaxRows; the tile's rows past M read as zeros) for the
// affine contracts and the 8-row tier at M = 8 for the K-quant modes;
// row-major only the 8-row tier of the modes qmv_sg8 does not decode
// (q3k, q2k, iq4nl and the grid formats), where it measured 1.1-1.4x of
// qmv_wide on the Qwen3.8 shapes on an M5 Max (the sg8 modes only tie
// qmv_sg8 row-major, 0.85-1.0x). The legacy iq3s8 stays on qmv_wide
// row-major, as it always has.
constexpr int kM8TileCols = 64;
constexpr int kM8MaxSplits = 8;
constexpr int kM8NaxRows[] = {8, 16, 32};
constexpr int kM8NaxMaxRows = 32;
constexpr bool m8_nax_row_major_mode(Mode mode) {
  return mode == Mode::Q3K || mode == Mode::IQ4NL || mode == Mode::Q2K ||
         is_grid(mode);
}
// The row tier of an M <= kM8NaxMaxRows dispatch: the smallest that holds M.
int m8_nax_rows(int M) {
  for (int rows : kM8NaxRows) {
    if (M <= rows) {
      return rows;
    }
  }
  return kM8NaxMaxRows;
}
// "qmm_m<rows>_nax" (+ "_t64"): the kernel family of a row tier.
std::string qmm_m8_nax_family(bool tiled, int rows) {
  std::string family = "qmm_m";
  concatenate(family, rows, "_nax");
  return tiled ? family + "_t64" : family;
}
std::string qmm_m8_nax(Mode m, bool tiled = false, int rows = 8) {
  return base(m, qmm_m8_nax_family(tiled, rows).c_str(), kSg8Type);
}
std::string qmv_sg8_prep(int group_size) {
  std::string name;
  concatenate(name, "kquant_qmv_sg8_prep_", type_string(kSg8Type), "_gs_",
              group_size);
  return name;
}
std::string qvm(Mode m, Dtype t, bool batched) {
  return base(m, "qvm", t) + batch(batched);
}
std::string qvm_split_k(Mode m, Dtype t, int split_k) {
  std::string name = base(m, "qvm_split_k", t);
  concatenate(name, "_spk_", split_k);
  return name;
}
std::string qmm_t_nax(Mode m, Dtype t, bool aligned_n, bool batched,
                      bool tiled = false) {
  std::string name = base(m, tiled ? "qmm_t_nax_t64" : "qmm_t_nax", t);
  concatenate(name, "_bm", kNaxTile.bm, "_bn", kNaxTile.bn, "_bk", kNaxTile.bk,
              "_wm", kNaxTile.wm, "_wn", kNaxTile.wn, aligned(aligned_n),
              batch(batched));
  return name;
}
std::string qmm_t(Mode m, Dtype t, bool aligned_n, bool batched,
                  bool tiled = false) {
  return base(m, tiled ? "qmm_t_t64" : "qmm_t", t) + aligned(aligned_n) +
         batch(batched);
}
std::string qmm_n(Mode m, Dtype t, bool batched) {
  return base(m, "qmm_n", t) + batch(batched);
}
std::string qmm_t_splitk(Mode m, Dtype t, bool aligned_n, bool tiled = false) {
  return base(m, tiled ? "qmm_t_splitk_t64" : "qmm_t_splitk", t) +
         aligned(aligned_n) + "_f32";
}
std::string gather_qmm_t(Mode m, Dtype t, bool aligned_n) {
  return base(m, "gather_qmm_t", t) + aligned(aligned_n);
}
std::string gather_qmm_n(Mode m, Dtype t) { return base(m, "gather_qmm_n", t); }
std::string gather_qmv(Mode m, Dtype t, bool fast) {
  return base(m, fast ? "gather_qmv_fast" : "gather_qmv", t);
}
std::string gather_qvm(Mode m, Dtype t) { return base(m, "gather_qvm", t); }
std::string gather_qmm_rhs(Mode m, Dtype t, bool transpose) {
  std::string name =
      base(m, transpose ? "gather_qmm_rhs_nt" : "gather_qmm_rhs_nn", t);
  concatenate(name, "_bm_", kRhsTile.bm, "_bn_", kRhsTile.bn, "_bk_",
              kRhsTile.bk, "_wm_", kRhsTile.wm, "_wn_", kRhsTile.wn);
  return name;
}
std::string gather_qmm_rhs_nax(Mode m, Dtype t, const Tile &tile) {
  std::string name = base(m, "gather_qmm_rhs_nax_nt", t);
  concatenate(name, "_bm_", tile.bm, "_bn_", tile.bn, "_bk_", tile.bk, "_wm_",
              tile.wm, "_wn_", tile.wn);
  return name;
}
std::string dequantize(Mode m, Dtype t) { return base(m, "dequantize", t); }

// The modes with the Tiled64 GEMM store epilogues (kquant_nax.metal),
// bfloat16 only.
constexpr Mode kEpilogueModes[] = {Mode::Q3K,   Mode::Q4K,   Mode::Q5K, Mode::Q6K,
                                   Mode::IQ4NL, Mode::IQ4XS, Mode::IQ3S};
constexpr bool epilogue_mode(Mode mode) {
  for (Mode m : kEpilogueModes) {
    if (m == mode) {
      return true;
    }
  }
  return false;
}
std::string qmm_t_nax_t64_epilogue(Mode m, StoreEpilogue ep) {
  std::string name = base(m,
                          ep == StoreEpilogue::Residual ? "qmm_t_nax_t64_res"
                                                        : "qmm_t_nax_t64_swiglu",
                          bfloat16);
  concatenate(name, "_bm", kNaxTile.bm, "_bn", kNaxTile.bn, "_bk", kNaxTile.bk,
              "_wm", kNaxTile.wm, "_wn", kNaxTile.wn);
  return name;
}

// Standalone Metal 4 BM=128 BF16 prefill kernels (`kquant_prefill_nax.metal`).
constexpr Mode kBiasEpilogueModes[] = {Mode::Q6K, Mode::Q5K, Mode::Q4K,
                                       Mode::IQ4XS, Mode::IQ4NL};
constexpr bool bias_epilogue_mode(Mode mode) {
  for (Mode m : kBiasEpilogueModes) {
    if (m == mode) {
      return true;
    }
  }
  return false;
}
std::string qmm_t_nax_t64_p128_bf16(Mode m) {
  std::string name;
  concatenate(name, mode_name(m), "_qmm_t_nax_t64_p128_w16_bf16");
  return name;
}
std::string qmm_t_nax_t64_p128_epilogue(Mode m, StoreEpilogue ep) {
  std::string name;
  const char *suffix = "_qmm_t_nax_t64_p128_w16_swiglu_bf16";
  switch (ep) {
  case StoreEpilogue::Residual:
    suffix = "_qmm_t_nax_t64_p128_w16_res_bf16";
    break;
  case StoreEpilogue::Swiglu:
    suffix = "_qmm_t_nax_t64_p128_w16_swiglu_bf16";
    break;
  case StoreEpilogue::Bias:
    suffix = "_qmm_t_nax_t64_p128_w16_bias_bf16";
    break;
  case StoreEpilogue::BiasGeluApprox:
    suffix = "_qmm_t_nax_t64_p128_w16_bias_gelu_bf16";
    break;
  }
  concatenate(name, mode_name(m), suffix);
  return name;
}

// Standalone Metal 4 BM=128 BF16 fused LoRA Up & fused fc1 -> fc2 INT8
// `(xq, x_sa)` emission kernels (`kquant_prefill_nax.metal`, Q6_K & Q5_K).
constexpr Mode kLoraI8OutModes[] = {Mode::Q6K, Mode::Q5K};
constexpr bool lora_i8out_mode(Mode mode) {
  return mode == Mode::Q6K || mode == Mode::Q5K;
}
std::string qmm_t_nax_t64_p128_lora(Mode m, bool gelu) {
  std::string name;
  concatenate(name, mode_name(m),
              gelu ? "_qmm_t_nax_t64_p128_w16_lora_bias_gelu_bf16"
                   : "_qmm_t_nax_t64_p128_w16_lora_bias_bf16");
  return name;
}
std::string qmm_t_nax_t64_p128_i8out(Mode m, bool with_lora) {
  std::string name;
  concatenate(name, mode_name(m),
              with_lora ? "_qmm_t_nax_t64_p128_w16_lora_bias_gelu_i8out_bf16"
                        : "_qmm_t_nax_t64_p128_w16_bias_gelu_i8out_bf16");
  return name;
}

// Standalone Metal 4 INT8-activation NAX prefill kernels
// (`kquant_prefill_int8_nax.metal`).
constexpr Mode kInt8PrefillModes[] = {Mode::IQ4XS, Mode::IQ4NL, Mode::Q4K,
                                      Mode::Q5K};
std::string qmm_t_nax_t64_i8_bf16(Mode m, int epilogue) {
  std::string name;
  const char *suffix = epilogue == 0
                           ? "_qmm_t_nax_t64_i8_bf16"
                           : (epilogue == 1 ? "_qmm_t_nax_t64_i8_res_bf16"
                                            : "_qmm_t_nax_t64_i8_swiglu_bf16");
  concatenate(name, mode_name(m), suffix);
  return name;
}
std::string q4k_i8_u_bf16(int epilogue) {
  return epilogue == 0
             ? "q4k_qmm_t_nax_t64_i8_u_bf16"
             : (epilogue == 1 ? "q4k_qmm_t_nax_t64_i8_u_res_bf16"
                              : "q4k_qmm_t_nax_t64_i8_u_swiglu_bf16");
}
std::string q4k_i8_swiglu_i8out_bf16(bool uniform) {
  return uniform ? "q4k_qmm_t_nax_t64_i8_u_swiglu_i8out_bf16"
                 : "q4k_qmm_t_nax_t64_i8_swiglu_i8out_bf16";
}
std::string q5k_i8_bm128_bf16(int epilogue) {
  return epilogue == 0
             ? "q5k_qmm_t_nax_t64_i8_bm128_bf16"
             : (epilogue == 1 ? "q5k_qmm_t_nax_t64_i8_bm128_res_bf16"
                              : "q5k_qmm_t_nax_t64_i8_bm128_swiglu_bf16");
}
std::string iq3s_i8_bm128_bf16(int epilogue) {
  return epilogue == 0
             ? "iq3s_qmm_t_nax_t64_i8_bm128_bf16"
             : (epilogue == 1 ? "iq3s_qmm_t_nax_t64_i8_bm128_res_bf16"
                              : "iq3s_qmm_t_nax_t64_i8_bm128_swiglu_bf16");
}
std::string iq3s_i8_bm128_swiglu_i8out_bf16() {
  return "iq3s_qmm_t_nax_t64_i8_bm128_swiglu_i8out_bf16";
}

// Standalone Metal 4 MatmulLaneQuads zero-staging decode, UpWithGate SwiGLU,
// A4G64, and extended Q5_K/Q6_K/IQ3_S kernels (`kquant_matrix_nax.metal`).
constexpr Mode kMatrixNaxExtModes[] = {Mode::Q5K, Mode::Q6K, Mode::IQ3S};
constexpr bool is_matrix_nax_ext_mode(Mode mode) {
  return mode == Mode::Q5K || mode == Mode::Q6K || mode == Mode::IQ3S;
}
std::string q4k_matrix_nax_t64(int height, bool uniform, bool out_f32) {
  std::string name =
      uniform ? "q4k_qmm_matrix_nax_t64_u_m" : "q4k_qmm_matrix_nax_t64_m";
  concatenate(name, height, out_f32 ? "_f32" : "_bf16");
  return name;
}
std::string q4k_matrix_nax_swiglu_t64(int height, bool uniform) {
  std::string name =
      uniform ? "q4k_qmm_matrix_nax_t64_u_m" : "q4k_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_swiglu_bf16");
  return name;
}
std::string q4k_col_t64(int rows, bool uniform, bool out_f32) {
  std::string name = uniform ? "q4k_qmm_matrix_nax_t64_u_col_m"
                             : "q4k_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, out_f32 ? "_f32" : "_bf16");
  return name;
}
std::string q4k_col_swiglu_t64(int rows, bool uniform) {
  std::string name = uniform ? "q4k_qmm_matrix_nax_t64_u_col_m"
                             : "q4k_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_swiglu_bf16");
  return name;
}
std::string a4g64_matrix_nax_t64(int height) {
  std::string name = "a4g64_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_bf16");
  return name;
}
std::string a4g64_col_t64(int rows) {
  std::string name = "a4g64_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_bf16");
  return name;
}
std::string kquant_matrix_nax_ext_t64(Mode m, int height) {
  std::string name;
  concatenate(name, mode_name(m), "_qmm_matrix_nax_t64_m", height, "_bf16");
  return name;
}
std::string kquant_col_ext_t64(Mode m, int rows) {
  std::string name;
  concatenate(name, mode_name(m), "_qmm_matrix_nax_t64_col_m", rows, "_bf16");
  return name;
}
std::string iq3s_matrix_nax_swiglu_t64(int height) {
  std::string name = "iq3s_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_swiglu_bf16");
  return name;
}
std::string iq3s_col_swiglu_t64(int rows) {
  std::string name = "iq3s_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_swiglu_bf16");
  return name;
}
struct DualMatrixPair {
  Mode a;
  Mode b;
};
constexpr DualMatrixPair kDualMatrixPairs[] = {
    {Mode::Q5K, Mode::IQ3S},
    {Mode::Q5K, Mode::Q4K},
    {Mode::Q4K, Mode::IQ3S},
    {Mode::Q6K, Mode::IQ3S},
};
std::string kquant_dual_matrix_nax_t64(Mode a, Mode b, int height) {
  std::string name;
  concatenate(name, mode_name(a), "_", mode_name(b),
              "_qmm_dual_matrix_nax_t64_m", height, "_bf16");
  return name;
}
std::string kquant_dual_col_t64(Mode a, Mode b, int rows) {
  std::string name;
  concatenate(name, mode_name(a), "_", mode_name(b),
              "_qmm_dual_matrix_nax_t64_col_m", rows, "_bf16");
  return name;
}
std::string q4k_matrix_nax_swiglu_stacked_t64(int height, bool uniform) {
  std::string name =
      uniform ? "q4k_qmm_matrix_nax_t64_u_m" : "q4k_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_swiglu_stacked_bf16");
  return name;
}
std::string q4k_col_swiglu_stacked_t64(int rows, bool uniform) {
  std::string name = uniform ? "q4k_qmm_matrix_nax_t64_u_col_m"
                             : "q4k_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_swiglu_stacked_bf16");
  return name;
}
std::string iq3s_matrix_nax_swiglu_stacked_t64(int height) {
  std::string name = "iq3s_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_swiglu_stacked_bf16");
  return name;
}
std::string iq3s_col_swiglu_stacked_t64(int rows) {
  std::string name = "iq3s_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_swiglu_stacked_bf16");
  return name;
}
std::string a4g64_matrix_nax_swiglu_stacked_t64(int height) {
  std::string name = "a4g64_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_swiglu_stacked_bf16");
  return name;
}
std::string a4g64_col_swiglu_stacked_t64(int rows) {
  std::string name = "a4g64_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_swiglu_stacked_bf16");
  return name;
}
std::string q4k_generic_u_t64(bool is_f32) {
  return is_f32 ? "q4k_qmm_t64_u_f32" : "q4k_qmm_t64_u_f16";
}
std::string q4k_matrix_nax_argmax_p1_t64(int height, bool uniform) {
  if (uniform) {
    return height <= 16 ? "q4k_qmm_matrix_nax_t64_u_m16_argmax_p1"
                        : "q4k_qmm_matrix_nax_t64_u_m32_argmax_p1";
  }
  return height <= 16 ? "q4k_qmm_matrix_nax_t64_m16_argmax_p1"
                      : "q4k_qmm_matrix_nax_t64_m32_argmax_p1";
}
std::string q4k_col_argmax_p1_t64(int rows, bool uniform) {
  std::string name = uniform ? "q4k_qmm_matrix_nax_t64_u_col_m"
                             : "q4k_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_argmax_p1");
  return name;
}
std::string q4k_matrix_nax_u_argmax_p2_t64() {
  return "q4k_qmm_matrix_nax_t64_u_argmax_p2";
}
std::string q4k_matrix_nax_topk64_p1_t64(int height, bool uniform) {
  std::string name =
      uniform ? "q4k_qmm_matrix_nax_t64_u_m" : "q4k_qmm_matrix_nax_t64_m";
  concatenate(name, height, "_topk64_p1");
  return name;
}
std::string q4k_col_topk64_p1_t64(int rows, bool uniform) {
  std::string name = uniform ? "q4k_qmm_matrix_nax_t64_u_col_m"
                             : "q4k_qmm_matrix_nax_t64_col_m";
  concatenate(name, rows, "_topk64_p1");
  return name;
}
std::string q4k_matrix_nax_topk64_p2_t64() {
  return "q4k_qmm_matrix_nax_t64_topk64_p2";
}

} // namespace kernels

std::vector<KernelName> metal_kernel_names() {
  using namespace kernels;
  std::vector<KernelName> names;
  auto add = [&names](std::string name, bool nax = false) {
    names.push_back({std::move(name), nax});
  };
  for (Dtype t : kTypes) {
    for (Mode m : kModes) {
      for (bool b : {false, true}) {
        add(qmv(m, t, false, b));
        add(qmv(m, t, true, b));
        for (int v = kWideMinVectors; v <= kWideMaxVectors; ++v) {
          add(qmv_wide(m, t, v, b));
        }
        add(qvm(m, t, b));
        add(qmm_n(m, t, b));
        for (bool a : {false, true}) {
          add(qmm_t(m, t, a, b));
          add(qmm_t_nax(m, t, a, b), true);
        }
      }
      for (int split_k : {kSplitKSmall, kSplitKLarge}) {
        add(qvm_split_k(m, t, split_k));
      }
      for (bool a : {false, true}) {
        add(qmm_t_splitk(m, t, a));
        add(gather_qmm_t(m, t, a));
      }
      add(gather_qmm_n(m, t));
      add(gather_qmv(m, t, false));
      add(gather_qmv(m, t, true));
      add(gather_qvm(m, t));
      add(gather_qmm_rhs(m, t, true));
      add(gather_qmm_rhs(m, t, false));
      for (const Tile &tile : kRhsNaxTiles) {
        add(gather_qmm_rhs_nax(m, t, tile), true);
      }
    }
  }
  // Dequantize and the Tiled64 family (transposed, aligned, unbatched
  // only): every mode, the affine ones included.
  auto tiled = [&](Mode m, Dtype t) {
    add(dequantize(m, t));
    for (int v = kWideMinVectors; v <= kWideMaxVectors; ++v) {
      add(qmv_wide_t64(m, t, v));
    }
    for (int rows : kTiledQmvRows) {
      for (int ks : kTiledQmvKSplits) {
        add(qmv_t64(m, t, ks, rows));
      }
    }
    add(qmm_t(m, t, true, false, true));
    add(qmm_t_splitk(m, t, true, true));
    add(qmm_t_nax(m, t, true, false, true), true);
  };
  for (Dtype t : kTypes) {
    for (Mode m : kModes) {
      tiled(m, t);
    }
    for (Mode m : kAffineModes) {
      tiled(m, t);
    }
  }
  for (Mode m : kModes) {
    if (m8_nax_row_major_mode(m)) {
      add(qmm_m8_nax(m), true);
    }
    for (int rows : kM8NaxRows) {
      add(qmm_m8_nax(m, true, rows), true);
    }
  }
  for (Mode m : kAffineModes) {
    for (int rows : kM8NaxRows) {
      add(qmm_m8_nax(m, true, rows), true);
    }
  }
  for (Mode m : kEpilogueModes) {
    for (StoreEpilogue ep : {StoreEpilogue::Residual, StoreEpilogue::Swiglu}) {
      add(qmm_t_nax_t64_epilogue(m, ep), true);
    }
  }
  // Standalone Metal 4 BM=128 BF16 prefill kernels (17 plain + 14 res/swiglu + 10 bias/gelu).
  for (Mode m : kModes) {
    add(qmm_t_nax_t64_p128_bf16(m), true);
  }
  for (Mode m : kAffineModes) {
    add(qmm_t_nax_t64_p128_bf16(m), true);
  }
  for (Mode m : kEpilogueModes) {
    for (StoreEpilogue ep : {StoreEpilogue::Residual, StoreEpilogue::Swiglu}) {
      add(qmm_t_nax_t64_p128_epilogue(m, ep), true);
    }
  }
  for (Mode m : kBiasEpilogueModes) {
    for (StoreEpilogue ep :
         {StoreEpilogue::Bias, StoreEpilogue::BiasGeluApprox}) {
      add(qmm_t_nax_t64_p128_epilogue(m, ep), true);
    }
  }
  // Standalone Metal 4 BM=128 BF16 fused LoRA Up & INT8-out kernels (2 modes x 4).
  for (Mode m : kLoraI8OutModes) {
    add(qmm_t_nax_t64_p128_lora(m, false), true);
    add(qmm_t_nax_t64_p128_lora(m, true), true);
    add(qmm_t_nax_t64_p128_i8out(m, false), true);
    add(qmm_t_nax_t64_p128_i8out(m, true), true);
  }
  // Standalone Metal 4 INT8-activation NAX prefill kernels (1 quantizer + 12
  // existing GEMMs + 5 Q4_K swiglu_i8out / uniform q4ku GEMMs + 7 Q5_K/IQ3_S
  // BM128 GEMMs).
  add("kquant_quantize_prefill_int8", true);
  for (Mode m : kInt8PrefillModes) {
    for (int ep : {0, 1, 2}) {
      add(qmm_t_nax_t64_i8_bf16(m, ep), true);
    }
  }
  add(q4k_i8_swiglu_i8out_bf16(false), true);
  for (int ep : {0, 1, 2}) {
    add(q4k_i8_u_bf16(ep), true);
  }
  add(q4k_i8_swiglu_i8out_bf16(true), true);
  for (int ep : {0, 1, 2}) {
    add(q5k_i8_bm128_bf16(ep), true);
    add(iq3s_i8_bm128_bf16(ep), true);
  }
  add(iq3s_i8_bm128_swiglu_i8out_bf16(), true);
  // Standalone Metal 4 MatmulLaneQuads zero-staging Q4_K, uniform q4ku (with
  // UpWithGate SwiGLU, fused argmax, and fused 2-stage top-64), A4G64,
  // Q5_K/Q6_K/IQ3_S (with Q4_K and IQ3_S UpWithGate SwiGLU), fused dual-quant,
  // and fused stacked gate|up SwiGLU decode kernels (116 kernels).
  for (bool uniform : {false, true}) {
    for (int h : kM8NaxRows) {
      add(q4k_matrix_nax_t64(h, uniform, false), true);
      add(q4k_matrix_nax_t64(h, uniform, true), true);
      add(q4k_matrix_nax_swiglu_t64(h, uniform), true);
      add(q4k_matrix_nax_swiglu_stacked_t64(h, uniform), true);
      add(q4k_matrix_nax_topk64_p1_t64(h, uniform), true);
    }
    for (int r : {1, 2}) {
      add(q4k_col_t64(r, uniform, false), true);
      add(q4k_col_t64(r, uniform, true), true);
      add(q4k_col_swiglu_t64(r, uniform), true);
      add(q4k_col_swiglu_stacked_t64(r, uniform), true);
      add(q4k_col_argmax_p1_t64(r, uniform), true);
      add(q4k_col_topk64_p1_t64(r, uniform), true);
    }
    add(q4k_matrix_nax_argmax_p1_t64(16, uniform), true);
    add(q4k_matrix_nax_argmax_p1_t64(32, uniform), true);
  }
  for (int h : kM8NaxRows) {
    add(a4g64_matrix_nax_t64(h), true);
    add(a4g64_matrix_nax_swiglu_stacked_t64(h), true);
    add(iq3s_matrix_nax_swiglu_t64(h), true);
    if (h <= 16) {
      add(iq3s_matrix_nax_swiglu_stacked_t64(h), true);
    }
  }
  for (int r : {1, 2}) {
    add(a4g64_col_t64(r), true);
    add(a4g64_col_swiglu_stacked_t64(r), true);
    add(iq3s_col_swiglu_t64(r), true);
    add(iq3s_col_swiglu_stacked_t64(r), true);
  }
  for (Mode m : kMatrixNaxExtModes) {
    for (int h : kM8NaxRows) {
      add(kquant_matrix_nax_ext_t64(m, h), true);
    }
    for (int r : {1, 2}) {
      add(kquant_col_ext_t64(m, r), true);
    }
  }
  for (const auto &pair : kDualMatrixPairs) {
    for (int h : kM8NaxRows) {
      add(kquant_dual_matrix_nax_t64(pair.a, pair.b, h), true);
    }
    for (int r : {1, 2}) {
      add(kquant_dual_col_t64(pair.a, pair.b, r), true);
    }
  }
  add(q4k_generic_u_t64(true), true);
  add(q4k_generic_u_t64(false), true);
  add(q4k_matrix_nax_u_argmax_p2_t64(), true);
  add(q4k_matrix_nax_topk64_p2_t64(), true);
  add("q4k_qmm_matrix_nax_t64_topk64_flags_abi_v1", true);
  // Head-only M8 instantiation stores the same tensor-op accumulator as F32.
  add("q6k_head_f32_m8_nax_t64", true);
  add("q4k_gather_t64_m1");
  add("q5k_gather_t64_m1");
  add("q6k_gather_t64_m1");
  std::vector<int> prep_group_sizes;
  add(qmv_sg8(Mode::A4G64, true));
  add(qmv_sg8(Mode::A4G64, true, true));
  for (Mode m : kModes) {
    if (!sg8_mode(m)) {
      continue;
    }
    add(qmv_sg8(m));
    add(qmv_sg8(m, false, true));
    if (m == Mode::Q4K) {
      add(qmv_sg8(m, true));
      add(qmv_sg8(m, true, true));
    }
    int gs = default_group_size(m);
    if (std::find(prep_group_sizes.begin(), prep_group_sizes.end(), gs) ==
        prep_group_sizes.end()) {
      prep_group_sizes.push_back(gs);
      add(qmv_sg8_prep(gs));
    }
  }
  return names;
}

namespace {

// The prebuilt pipeline for `kname`. Function-constant kernels pass the
// specialization in `hash_name` / `func_consts`.
MTL::ComputePipelineState *
load_kernel(metal::Device &d, const std::string &kname,
            const std::string &hash_name = "",
            const metal::MTLFCList &func_consts = {}) {
  return fast::paged::get_prebuilt_kernel(d, "kquant", "K-quant", kname,
                                          hash_name, func_consts);
}

// Under MLX_METAL_COMMAND_TRACE (any value >= 1, the fork's command-trace
// diagnostic), prints each distinct (kernel, M, N, K) the dispatcher
// requests, once.
void log_route(const std::string &kname, int M, int N, int K) {
  static const bool enabled = config::get("MLX_METAL_COMMAND_TRACE", 0) >= 1;
  if (!enabled) {
    return;
  }
  static std::mutex mutex;
  static std::set<std::string> seen;
  std::lock_guard<std::mutex> lock(mutex);
  std::string key;
  concatenate(key, kname, " M=", M, " N=", N, " K=", K);
  if (seen.insert(key).second) {
    std::cerr << "[kquant route] " << key << std::endl;
  }
}

MTL::ComputePipelineState *get_kernel(metal::Device &d,
                                      std::string_view family,
                                      const std::string &kname, int M = 0,
                                      int N = 0, int K = 0) {
  bridge_testing::record(family);
  log_route(kname, M, N, K);
  return load_kernel(d, kname);
}

inline array ensure_row_contiguous(const array &x, const Stream &s) {
  if (!x.flags().row_contiguous) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  }
  return x;
}

inline array ensure_row_contiguous_matrix(const array &x, const Stream &s) {
  if (x.ndim() < 2) {
    if (x.strides()[0] == 1) {
      return x;
    }
  } else {
    auto stride_0 = x.strides()[x.ndim() - 2];
    auto stride_1 = x.strides()[x.ndim() - 1];
    if (stride_0 == x.shape(-1) && stride_1 == 1) {
      return x;
    }
  }
  array x_copy = contiguous_copy_gpu(x, s);
  metal::get_command_encoder(s).add_temporary(x_copy);
  return x_copy;
}

// Ensures a row-contiguous matrix has a 16-byte-aligned buffer offset so
// vectorized uint4 / uint2 / half2 loads in `kquant_prefill_nax.h` never fault
// on sliced views with nonzero offsets.
inline array ensure_aligned16_matrix(const array &x, const Stream &s) {
  if (x.offset() % 16 != 0) {
    array x_copy = contiguous_copy_gpu(x, s);
    metal::get_command_encoder(s).add_temporary(x_copy);
    return x_copy;
  }
  return x;
}

// Zero-copy row-strided view for LoRA `h` (`[..., R]` sliced e.g. from `[B, S, 3*R]`).
// Checks `try_row_strided_view` first and also collapses leading batch dims when
// all `M` rows share a uniform aligned inter-row stride <= INT32_MAX; otherwise
// falls back to `ensure_aligned_contiguous`.
inline const array &ensure_lora_h_row_strided_ref(
    const array &input, size_t rows, size_t row_elems, size_t align_bytes,
    std::optional<array> &copy_slot, const Stream &s,
    metal::CommandEncoder &enc, uint32_t &out_row_stride) {
  constexpr uint32_t kMaxStride =
      static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
  uint32_t stride = 0u;
  if (metal_helpers::try_row_strided_view(input, rows, row_elems, align_bytes,
                                          stride) &&
      stride <= kMaxStride) {
    out_row_stride = stride;
    return input;
  }

  const size_t align = align_bytes == 0u ? 1u : align_bytes;
  if (input.ndim() >= 3 && rows > 1u && row_elems > 0u &&
      input.size() == rows * row_elems && (input.offset() % align) == 0u &&
      input.shape(-1) == static_cast<int64_t>(row_elems) &&
      input.strides(-1) == 1) {
    int d = static_cast<int>(input.ndim()) - 2;
    while (d >= 0 && input.shape(d) == 1) {
      --d;
    }
    if (d >= 0) {
      const int64_t rs = input.strides(d);
      if (rs >= static_cast<int64_t>(row_elems) &&
          rs <= static_cast<int64_t>(kMaxStride) &&
          ((static_cast<size_t>(rs) * input.itemsize()) % align) == 0u) {
        bool uniform = true;
        int64_t expected_stride = rs * input.shape(d);
        size_t prod_rows = static_cast<size_t>(input.shape(d));
        for (int i = d - 1; i >= 0; --i) {
          const int64_t dim = input.shape(i);
          if (dim > 1) {
            if (input.strides(i) != expected_stride) {
              uniform = false;
              break;
            }
            if (expected_stride > std::numeric_limits<int64_t>::max() / dim) {
              uniform = false;
              break;
            }
            expected_stride *= dim;
            prod_rows *= static_cast<size_t>(dim);
          }
        }
        if (uniform && prod_rows == rows) {
          out_row_stride = static_cast<uint32_t>(rs);
          return input;
        }
      }
    }
  }

  copy_slot.emplace(metal_helpers::ensure_aligned_contiguous(input, s, enc));
  out_row_stride = static_cast<uint32_t>(row_elems);
  return *copy_slot;
}

// Parameter ABI matching `kq_prefill::KQPrefillLoraParams` in `kquant_prefill_nax.h`.
struct KQPrefillLoraParams {
  uint32_t R;
  uint32_t h_stride;
  uint32_t M_pad;
  uint32_t flags;
};
static_assert(sizeof(KQPrefillLoraParams) == 16, "KQPrefillLoraParams ABI");

struct PrefillMetallibCaps {
  bool has_p128 = false;
  bool has_p128_bias = false;
  bool has_p128_lora = false;
  bool has_p128_i8out = false;
  bool has_int8 = false;
  bool has_int8_q4k_i8out = false;
  bool has_int8_q4ku = false;
  bool has_int8_q5k_bm128 = false;
  bool has_int8_iq3s_bm128 = false;
  bool has_q4k_matrix = false;
  bool has_q4k_matrix_col = false;
  bool has_q4k_matrix_swiglu = false;
  bool has_q4k_matrix_swiglu_general = false;
  bool has_iq3s_matrix_swiglu = false;
  bool has_a4g64_matrix = false;
  bool has_q4k_matrix_argmax = false;
  bool has_q4k_matrix_argmax_general = false;
  bool has_q4k_matrix_argmax_col = false;
  bool has_q4k_matrix_argmax_col_general = false;
  bool has_q4k_matrix_topk64 = false;
  bool has_q4k_matrix_topk64_general = false;
  bool has_q4k_matrix_topk64_flags = false;
  bool has_kquant_matrix_nax_ext = false;
  bool has_kquant_dual_matrix_nax = false;
  bool has_matrix_nax_swiglu_stacked = false;
};

PrefillMetallibCaps kquant_prefill_caps(metal::Device &d) {
  auto *lib = fast::paged::get_paged_attn_library(d);
  static std::mutex mu;
  static MTL::Library *cached_lib = nullptr;
  static PrefillMetallibCaps cached{};
  std::lock_guard<std::mutex> lock(mu);
  if (lib == cached_lib) {
    return cached;
  }
  PrefillMetallibCaps caps{};
  uint32_t bias_mask = 0u;
  uint8_t lora_mask = 0u;
  uint8_t i8out_mask = 0u;
  uint8_t q4k_matrix_mask = 0u;
  uint8_t q4k_col_mask = 0u;
  uint8_t q4k_swiglu_mask = 0u;
  uint8_t q4k_swiglu_gen_mask = 0u;
  uint8_t iq3s_swiglu_mask = 0u;
  uint8_t a4g64_matrix_mask = 0u;
  uint8_t q4k_argmax_mask = 0u;
  uint8_t q4k_argmax_gen_mask = 0u;
  uint8_t q4k_argmax_col_mask = 0u;
  uint8_t q4k_argmax_col_gen_mask = 0u;
  uint8_t q4k_topk64_mask = 0u;
  uint8_t q4k_topk64_gen_mask = 0u;
  uint8_t q4ku_i8_mask = 0u;
  uint8_t q5k_bm128_mask = 0u;
  uint8_t iq3s_bm128_mask = 0u;
  uint32_t ext_matrix_mask = 0u;
  uint32_t dual_matrix_mask = 0u;
  uint32_t swiglu_stacked_mask = 0u;
  bool has_int8_quantizer = false;
  if (lib != nullptr) {
    auto *names = lib->functionNames();
    if (names != nullptr) {
      for (NS::UInteger i = 0; i < names->count(); ++i) {
        auto *name = names->object<NS::String>(i);
        if (name == nullptr) {
          continue;
        }
        std::string_view sv(name->utf8String());
        if (sv == "q4k_qmm_t_nax_t64_p128_w16_bf16") {
          caps.has_p128 = true;
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_bias_bf16") {
          bias_mask |= (1u << 0);
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_bias_gelu_bf16") {
          bias_mask |= (1u << 1);
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_bias_bf16") {
          bias_mask |= (1u << 2);
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_bias_gelu_bf16") {
          bias_mask |= (1u << 3);
        } else if (sv == "q4k_qmm_t_nax_t64_p128_w16_bias_bf16") {
          bias_mask |= (1u << 4);
        } else if (sv == "q4k_qmm_t_nax_t64_p128_w16_bias_gelu_bf16") {
          bias_mask |= (1u << 5);
        } else if (sv == "iq4xs_qmm_t_nax_t64_p128_w16_bias_bf16") {
          bias_mask |= (1u << 6);
        } else if (sv == "iq4xs_qmm_t_nax_t64_p128_w16_bias_gelu_bf16") {
          bias_mask |= (1u << 7);
        } else if (sv == "iq4nl_qmm_t_nax_t64_p128_w16_bias_bf16") {
          bias_mask |= (1u << 8);
        } else if (sv == "iq4nl_qmm_t_nax_t64_p128_w16_bias_gelu_bf16") {
          bias_mask |= (1u << 9);
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_lora_bias_bf16") {
          lora_mask |= 1u;
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_lora_bias_gelu_bf16") {
          lora_mask |= 2u;
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_lora_bias_bf16") {
          lora_mask |= 4u;
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_lora_bias_gelu_bf16") {
          lora_mask |= 8u;
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_bias_gelu_i8out_bf16") {
          i8out_mask |= 1u;
        } else if (sv == "q6k_qmm_t_nax_t64_p128_w16_lora_bias_gelu_i8out_bf16") {
          i8out_mask |= 2u;
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_bias_gelu_i8out_bf16") {
          i8out_mask |= 4u;
        } else if (sv == "q5k_qmm_t_nax_t64_p128_w16_lora_bias_gelu_i8out_bf16") {
          i8out_mask |= 8u;
        } else if (sv == "kquant_quantize_prefill_int8") {
          has_int8_quantizer = true;
        } else if (sv == "q4k_qmm_t_nax_t64_i8_swiglu_i8out_bf16") {
          caps.has_int8_q4k_i8out = true;
        } else if (sv == "q4k_qmm_t_nax_t64_i8_u_bf16") {
          q4ku_i8_mask |= 1u;
        } else if (sv == "q4k_qmm_t_nax_t64_i8_u_swiglu_i8out_bf16") {
          q4ku_i8_mask |= 2u;
        } else if (sv == "q5k_qmm_t_nax_t64_i8_bm128_bf16") {
          q5k_bm128_mask |= 1u;
        } else if (sv == "q5k_qmm_t_nax_t64_i8_bm128_res_bf16") {
          q5k_bm128_mask |= 2u;
        } else if (sv == "q5k_qmm_t_nax_t64_i8_bm128_swiglu_bf16") {
          q5k_bm128_mask |= 4u;
        } else if (sv == "iq3s_qmm_t_nax_t64_i8_bm128_bf16") {
          iq3s_bm128_mask |= 1u;
        } else if (sv == "iq3s_qmm_t_nax_t64_i8_bm128_res_bf16") {
          iq3s_bm128_mask |= 2u;
        } else if (sv == "iq3s_qmm_t_nax_t64_i8_bm128_swiglu_bf16") {
          iq3s_bm128_mask |= 4u;
        } else if (sv == "iq3s_qmm_t_nax_t64_i8_bm128_swiglu_i8out_bf16") {
          iq3s_bm128_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m8_bf16") {
          q4k_matrix_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m8_bf16") {
          q4k_matrix_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m1_bf16") {
          q4k_matrix_mask |= 4u;
        } else if (sv == "q4k_qmm_t64_u_f32") {
          q4k_matrix_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_bf16") {
          q4k_col_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_bf16") {
          q4k_col_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_f32") {
          q4k_col_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_f32") {
          q4k_col_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m8_swiglu_bf16") {
          q4k_swiglu_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m16_swiglu_bf16") {
          q4k_swiglu_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m32_swiglu_bf16") {
          q4k_swiglu_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m1_swiglu_bf16") {
          q4k_swiglu_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m2_swiglu_bf16") {
          q4k_swiglu_mask |= 16u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m8_swiglu_bf16") {
          q4k_swiglu_gen_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m16_swiglu_bf16") {
          q4k_swiglu_gen_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m32_swiglu_bf16") {
          q4k_swiglu_gen_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_swiglu_bf16") {
          q4k_swiglu_gen_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_swiglu_bf16") {
          q4k_swiglu_gen_mask |= 16u;
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m8_swiglu_bf16") {
          iq3s_swiglu_mask |= 1u;
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m16_swiglu_bf16") {
          iq3s_swiglu_mask |= 2u;
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m32_swiglu_bf16") {
          iq3s_swiglu_mask |= 4u;
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m1_swiglu_bf16") {
          iq3s_swiglu_mask |= 8u;
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m2_swiglu_bf16") {
          iq3s_swiglu_mask |= 16u;
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m8_bf16") {
          a4g64_matrix_mask |= 1u;
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m16_bf16") {
          a4g64_matrix_mask |= 2u;
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m32_bf16") {
          a4g64_matrix_mask |= 4u;
        } else if (sv == "a4g64_qmm_matrix_nax_t64_col_m1_bf16") {
          a4g64_matrix_mask |= 8u;
        } else if (sv == "a4g64_qmm_matrix_nax_t64_col_m2_bf16") {
          a4g64_matrix_mask |= 16u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m16_argmax_p1") {
          q4k_argmax_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m32_argmax_p1") {
          q4k_argmax_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_argmax_p2") {
          q4k_argmax_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m16_argmax_p1") {
          q4k_argmax_gen_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m32_argmax_p1") {
          q4k_argmax_gen_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m1_argmax_p1") {
          q4k_argmax_col_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m2_argmax_p1") {
          q4k_argmax_col_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_argmax_p1") {
          q4k_argmax_col_gen_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_argmax_p1") {
          q4k_argmax_col_gen_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m1_topk64_p1") {
          q4k_topk64_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m2_topk64_p1") {
          q4k_topk64_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m8_topk64_p1") {
          q4k_topk64_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m16_topk64_p1") {
          q4k_topk64_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m32_topk64_p1") {
          q4k_topk64_mask |= 16u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_topk64_p2") {
          q4k_topk64_mask |= 32u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_topk64_p1") {
          q4k_topk64_gen_mask |= 1u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_topk64_p1") {
          q4k_topk64_gen_mask |= 2u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m8_topk64_p1") {
          q4k_topk64_gen_mask |= 4u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m16_topk64_p1") {
          q4k_topk64_gen_mask |= 8u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_m32_topk64_p1") {
          q4k_topk64_gen_mask |= 16u;
        } else if (sv == "q4k_qmm_matrix_nax_t64_topk64_flags_abi_v1") {
          caps.has_q4k_matrix_topk64_flags = true;
        } else if (sv == "q5k_qmm_matrix_nax_t64_col_m1_bf16") {
          ext_matrix_mask |= (1u << 0);
        } else if (sv == "q5k_qmm_matrix_nax_t64_col_m2_bf16") {
          ext_matrix_mask |= (1u << 1);
        } else if (sv == "q5k_qmm_matrix_nax_t64_m8_bf16") {
          ext_matrix_mask |= (1u << 2);
        } else if (sv == "q5k_qmm_matrix_nax_t64_m16_bf16") {
          ext_matrix_mask |= (1u << 3);
        } else if (sv == "q5k_qmm_matrix_nax_t64_m32_bf16") {
          ext_matrix_mask |= (1u << 4);
        } else if (sv == "q6k_qmm_matrix_nax_t64_col_m1_bf16") {
          ext_matrix_mask |= (1u << 5);
        } else if (sv == "q6k_qmm_matrix_nax_t64_col_m2_bf16") {
          ext_matrix_mask |= (1u << 6);
        } else if (sv == "q6k_qmm_matrix_nax_t64_m8_bf16") {
          ext_matrix_mask |= (1u << 7);
        } else if (sv == "q6k_qmm_matrix_nax_t64_m16_bf16") {
          ext_matrix_mask |= (1u << 8);
        } else if (sv == "q6k_qmm_matrix_nax_t64_m32_bf16") {
          ext_matrix_mask |= (1u << 9);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m1_bf16") {
          ext_matrix_mask |= (1u << 10);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m2_bf16") {
          ext_matrix_mask |= (1u << 11);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m8_bf16") {
          ext_matrix_mask |= (1u << 12);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m16_bf16") {
          ext_matrix_mask |= (1u << 13);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m32_bf16") {
          ext_matrix_mask |= (1u << 14);
        } else if (sv == "q5k_iq3s_qmm_dual_matrix_nax_t64_col_m1_bf16") {
          dual_matrix_mask |= (1u << 0);
        } else if (sv == "q5k_iq3s_qmm_dual_matrix_nax_t64_col_m2_bf16") {
          dual_matrix_mask |= (1u << 1);
        } else if (sv == "q5k_iq3s_qmm_dual_matrix_nax_t64_m8_bf16") {
          dual_matrix_mask |= (1u << 2);
        } else if (sv == "q5k_iq3s_qmm_dual_matrix_nax_t64_m16_bf16") {
          dual_matrix_mask |= (1u << 3);
        } else if (sv == "q5k_iq3s_qmm_dual_matrix_nax_t64_m32_bf16") {
          dual_matrix_mask |= (1u << 4);
        } else if (sv == "q5k_q4k_qmm_dual_matrix_nax_t64_col_m1_bf16") {
          dual_matrix_mask |= (1u << 5);
        } else if (sv == "q5k_q4k_qmm_dual_matrix_nax_t64_col_m2_bf16") {
          dual_matrix_mask |= (1u << 6);
        } else if (sv == "q5k_q4k_qmm_dual_matrix_nax_t64_m8_bf16") {
          dual_matrix_mask |= (1u << 7);
        } else if (sv == "q5k_q4k_qmm_dual_matrix_nax_t64_m16_bf16") {
          dual_matrix_mask |= (1u << 8);
        } else if (sv == "q5k_q4k_qmm_dual_matrix_nax_t64_m32_bf16") {
          dual_matrix_mask |= (1u << 9);
        } else if (sv == "q4k_iq3s_qmm_dual_matrix_nax_t64_col_m1_bf16") {
          dual_matrix_mask |= (1u << 10);
        } else if (sv == "q4k_iq3s_qmm_dual_matrix_nax_t64_col_m2_bf16") {
          dual_matrix_mask |= (1u << 11);
        } else if (sv == "q4k_iq3s_qmm_dual_matrix_nax_t64_m8_bf16") {
          dual_matrix_mask |= (1u << 12);
        } else if (sv == "q4k_iq3s_qmm_dual_matrix_nax_t64_m16_bf16") {
          dual_matrix_mask |= (1u << 13);
        } else if (sv == "q4k_iq3s_qmm_dual_matrix_nax_t64_m32_bf16") {
          dual_matrix_mask |= (1u << 14);
        } else if (sv == "q6k_iq3s_qmm_dual_matrix_nax_t64_col_m1_bf16") {
          dual_matrix_mask |= (1u << 15);
        } else if (sv == "q6k_iq3s_qmm_dual_matrix_nax_t64_col_m2_bf16") {
          dual_matrix_mask |= (1u << 16);
        } else if (sv == "q6k_iq3s_qmm_dual_matrix_nax_t64_m8_bf16") {
          dual_matrix_mask |= (1u << 17);
        } else if (sv == "q6k_iq3s_qmm_dual_matrix_nax_t64_m16_bf16") {
          dual_matrix_mask |= (1u << 18);
        } else if (sv == "q6k_iq3s_qmm_dual_matrix_nax_t64_m32_bf16") {
          dual_matrix_mask |= (1u << 19);
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m1_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 0);
        } else if (sv == "q4k_qmm_matrix_nax_t64_col_m2_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 1);
        } else if (sv == "q4k_qmm_matrix_nax_t64_m8_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 2);
        } else if (sv == "q4k_qmm_matrix_nax_t64_m16_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 3);
        } else if (sv == "q4k_qmm_matrix_nax_t64_m32_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 4);
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m1_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 5);
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_col_m2_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 6);
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m8_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 7);
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m16_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 8);
        } else if (sv == "q4k_qmm_matrix_nax_t64_u_m32_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 9);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m1_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 10);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_col_m2_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 11);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m8_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 12);
        } else if (sv == "iq3s_qmm_matrix_nax_t64_m16_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 13);
        } else if (sv == "a4g64_qmm_matrix_nax_t64_col_m1_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 14);
        } else if (sv == "a4g64_qmm_matrix_nax_t64_col_m2_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 15);
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m8_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 16);
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m16_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 17);
        } else if (sv == "a4g64_qmm_matrix_nax_t64_m32_swiglu_stacked_bf16") {
          swiglu_stacked_mask |= (1u << 18);
        }
        if (caps.has_p128 && bias_mask == 0x3FFu && lora_mask == 0xFu &&
            i8out_mask == 0xFu && has_int8_quantizer &&
            caps.has_int8_q4k_i8out && q4ku_i8_mask == 0x3u &&
            q5k_bm128_mask == 0x7u && iq3s_bm128_mask == 0xFu &&
            q4k_matrix_mask == 0xFu && q4k_col_mask == 0xFu &&
            q4k_swiglu_mask == 0x1Fu && q4k_swiglu_gen_mask == 0x1Fu &&
            iq3s_swiglu_mask == 0x1Fu && a4g64_matrix_mask == 0x1Fu &&
            q4k_argmax_mask == 0x7u && q4k_argmax_gen_mask == 0x3u &&
            q4k_argmax_col_mask == 0x3u && q4k_argmax_col_gen_mask == 0x3u &&
            q4k_topk64_mask == 0x3Fu && q4k_topk64_gen_mask == 0x1Fu &&
            caps.has_q4k_matrix_topk64_flags &&
            ext_matrix_mask == 0x7FFFu && dual_matrix_mask == 0xFFFFFu &&
            swiglu_stacked_mask == 0x7FFFFu) {
          break;
        }
      }
    }
  }
  caps.has_p128_bias = (bias_mask == 0x3FFu);
  caps.has_p128_lora = (lora_mask == 0xFu);
  caps.has_p128_i8out = (i8out_mask == 0xFu);
  caps.has_int8_q4ku = (q4ku_i8_mask == 0x3u);
  caps.has_int8_q5k_bm128 = (q5k_bm128_mask == 0x7u);
  caps.has_int8_iq3s_bm128 = (iq3s_bm128_mask == 0xFu);
  // The rebuilt INT8 prefill metallib changed `kquant_quantize_prefill_int8`
  // to Even/Odd slot order for all INT8 modes and upgraded `Mode::Q4K` to the
  // BM=64 / 128-thread ABI. Gate `has_int8` on `has_int8_q4ku` (symbols only
  // present in the rebuilt metallib) so stale `main`-era metallibs fall back
  // cleanly instead of launching 128 threads on a 64-thread BM=32 kernel.
  caps.has_int8 = has_int8_quantizer && caps.has_int8_q4ku;
  caps.has_q4k_matrix = (q4k_matrix_mask == 0xFu);
  caps.has_q4k_matrix_col = (q4k_col_mask == 0xFu);
  caps.has_q4k_matrix_swiglu = (q4k_swiglu_mask == 0x1Fu);
  caps.has_q4k_matrix_swiglu_general = (q4k_swiglu_gen_mask == 0x1Fu);
  caps.has_iq3s_matrix_swiglu = (iq3s_swiglu_mask == 0x1Fu);
  caps.has_a4g64_matrix = (a4g64_matrix_mask == 0x1Fu);
  caps.has_q4k_matrix_argmax = (q4k_argmax_mask == 0x7u);
  caps.has_q4k_matrix_argmax_general =
      (q4k_argmax_gen_mask == 0x3u) && ((q4k_argmax_mask & 4u) != 0u);
  caps.has_q4k_matrix_argmax_col =
      (q4k_argmax_col_mask == 0x3u) && ((q4k_argmax_mask & 4u) != 0u);
  caps.has_q4k_matrix_argmax_col_general =
      (q4k_argmax_col_gen_mask == 0x3u) && ((q4k_argmax_mask & 4u) != 0u);
  caps.has_q4k_matrix_topk64 = (q4k_topk64_mask == 0x3Fu);
  caps.has_q4k_matrix_topk64_general =
      (q4k_topk64_gen_mask == 0x1Fu) && ((q4k_topk64_mask & 32u) != 0u);
  caps.has_kquant_matrix_nax_ext = (ext_matrix_mask == 0x7FFFu);
  caps.has_kquant_dual_matrix_nax = (dual_matrix_mask == 0xFFFFFu);
  caps.has_matrix_nax_swiglu_stacked = (swiglu_stacked_mask == 0x7FFFFu);
  cached_lib = lib;
  cached = caps;
  return caps;
}

inline bool p128_pipeline_ready(metal::Device &d, const std::string &kname) {
  try {
    auto *pipe = load_kernel(d, kname);
    return pipe != nullptr &&
           pipe->maxTotalThreadsPerThreadgroup() >= 128u &&
           pipe->threadExecutionWidth() == 32u;
  } catch (const std::exception &) {
    return false;
  }
}

inline bool metallib_has_kquant_prefill128(metal::Device &d) {
  return kquant_prefill_caps(d).has_p128;
}

// 2D L2/SLC tile-band grid for BM=128, BN=64 prefill kernels (`kPrefillWalkM = 16`):
// keeps `group.x` in [0..walk_m-1] inside one contiguous M band while `group.y`
// walks all N tiles of the band, eliminating cross-band M jumps when m_tiles % 16 != 0.
inline MTL::Size p128_grid_dims(int M, int N) {
  const size_t m_tiles = (static_cast<size_t>(M) + 127u) / 128u;
  const size_t n_tiles = static_cast<size_t>(N) / 64u;
  const size_t walk_m = std::min<size_t>(16u, m_tiles);
  const size_t bands = (m_tiles + 15u) / 16u;
  return MTL::Size(walk_m, bands * n_tiles, 1);
}

inline bool metallib_has_kquant_prefill_int8(metal::Device &d) {
  return kquant_prefill_caps(d).has_int8;
}

inline int get_qmv_batch_limit(int D, int O, metal::Device &d) {
  auto arch_size = d.get_architecture().back();
  auto arch_gen = d.get_architecture_gen();
  if (arch_gen == 13 || arch_gen == 14) {
    switch (arch_size) {
    case 'd':
      if (D <= 2048 && O <= 2048) {
        return 32;
      } else if (D <= 4096 && O <= 4096) {
        return 18;
      } else {
        return 12;
      }
    default:
      if (D <= 2048 && O <= 2048) {
        return 14;
      } else if (D <= 4096 && O <= 4096) {
        return 10;
      } else {
        return 6;
      }
    }
  } else {
    switch (arch_size) {
    case 'd':
      if (D <= 2048 && O <= 2048) {
        return 32;
      } else if (D <= 4096 && O <= 4096) {
        return 18;
      } else {
        return 12;
      }
    default:
      if (D <= 2048 && O <= 2048) {
        return 18;
      } else if (D <= 4096 && O <= 4096) {
        return 12;
      } else {
        return 10;
      }
    }
  }
}

inline int add_strides_and_shapes(metal::CommandEncoder &enc, bool skip,
                                  const array &x, const array &w,
                                  const array &scales, const array &biases,
                                  int offset) {
  if (skip) {
    return 0;
  }
  int x_batch_ndims = x.ndim() - 2;
  int w_batch_ndims = w.ndim() - 2;
  enc.set_bytes(x_batch_ndims, offset++);
  enc.set_vector_bytes(x.shape(), offset++);
  enc.set_vector_bytes(x.strides(), offset++);
  enc.set_bytes(w_batch_ndims, offset++);
  enc.set_vector_bytes(w.shape(), offset++);
  enc.set_vector_bytes(w.strides(), offset++);
  enc.set_vector_bytes(scales.strides(), offset++);
  enc.set_vector_bytes(biases.strides(), offset++);
  return offset;
}

inline int add_gather_strides_and_shapes(metal::CommandEncoder &enc,
                                         const array &lhs_indices,
                                         const array &rhs_indices, int offset) {
  auto [shape, strides] = collapse_contiguous_dims(
      lhs_indices.shape(), {lhs_indices.strides(), rhs_indices.strides()});
  int ndims = shape.size();
  enc.set_bytes(ndims, offset++);
  enc.set_vector_bytes(shape, offset++);
  enc.set_vector_bytes(strides[0], offset++);
  enc.set_vector_bytes(strides[1], offset++);
  return offset;
}

void set_weights(metal::CommandEncoder &enc, const array &w,
                 const array &scales, const array &biases) {
  enc.set_input_array_with_budget(w, 0, 0);
  enc.set_input_array_with_budget(scales, 1, 0);
  enc.set_input_array_with_budget(biases, 2, 0);
}

struct Operands {
  const array &x;
  const array &w;
  const array &scales;
  const array &biases;
  array &out;
  int group_size;
  int bits;
  Mode mode;
  metal::Device &d;
  const Stream &s;
  // Tiled64 weight layout (mlx_kquant.h): routes only to the "_t64" kernels.
  bool tiled = false;
};

// Kernel-family counter names carry the layout so a test can see that a
// tiled tensor never reached a row-major kernel.
std::string family_of(const char *family, bool tiled) {
  return tiled ? std::string(family) + "_t64" : std::string(family);
}

void qmv(const Operands &o, int M, int N, int K) {
  int B = o.out.size() / M / N;
  int bn = 8;
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  bool fast = N % bn == 0 && K % 512 == 0;
  auto kernel = get_kernel(o.d, fast ? "qmv_fast" : "qmv",
                           kernels::qmv(o.mode, o.x.dtype(), fast, B > 1), M,
                           N, K);
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  add_strides_and_shapes(enc, B <= 1, o.x, o.w, o.scales, o.biases, 7);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

// K-quants share affine's ALU-per-load balance, so qmv_wide only beats qmv on
// gen-15+.
inline bool use_qmv_wide(metal::Device &d) {
  return d.get_architecture_gen() >= 15;
}

int gpu_core_count(metal::Device &d);

// The tiled M = 1 matvec, lane = row: grid (M, N / rows) of 32 x k_splits
// threads (kquant_qmv_t64). Measured against qmv_wide_t64 nv_1 at 8 and 4
// k-lanes on the Qwen3.8 shapes; lane = row won.
void qmv_t64(const Operands &o, int M, int N, int K) {
  const int rows_per_tg = kernels::tiled_qmv_rows(o.mode, N, gpu_core_count(o.d));
  const int k_splits = kernels::tiled_qmv_k_splits(o.mode, K, rows_per_tg);
  if (bridge_testing::counting) {
    bridge_testing::record("qmv_t64_ks" + std::to_string(k_splits));
    bridge_testing::record("qmv_t64_rows" + std::to_string(rows_per_tg));
  }
  auto kernel = get_kernel(
      o.d, "qmv_t64",
      kernels::qmv_t64(o.mode, o.x.dtype(), k_splits, rows_per_tg), M, N, K);
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.dispatch_threadgroups(MTL::Size(M, N / rows_per_tg, 1),
                            MTL::Size(32, k_splits, 1));
}

void qmv_wide(const Operands &o, int M, int N, int K) {
  // Each tile re-reads the weights: fewest tiles, then the smallest tile that
  // fills them. Up to 8 vectors per tile only when N is large enough that the
  // row dimension already saturates the GPU.
  const int tile_cap = N >= 2048 ? kernels::kWideMaxVectors : 5;
  int n_tiles = (M + tile_cap - 1) / tile_cap;
  int vecs_per_tg = (M + n_tiles - 1) / n_tiles;
  constexpr int k_lanes = kernels::kWideKLanes;
  constexpr int num_simdgroups = 2;
  int B = o.out.size() / M / N;
  bool batched = B > 1;
  int rows_per_tg = (32 / k_lanes) * num_simdgroups;

  MTL::Size group_dims(32, num_simdgroups, 1);
  MTL::Size grid_dims((M + vecs_per_tg - 1) / vecs_per_tg,
                      (N + rows_per_tg - 1) / rows_per_tg, B);

  if (bridge_testing::counting) {
    bridge_testing::record(family_of("qmv_wide", o.tiled) + "_nv" +
                           std::to_string(vecs_per_tg));
  }
  auto kernel = get_kernel(
      o.d, family_of("qmv_wide", o.tiled),
      o.tiled ? kernels::qmv_wide_t64(o.mode, o.x.dtype(), vecs_per_tg)
              : kernels::qmv_wide(o.mode, o.x.dtype(), vecs_per_tg, batched),
      M, N, K);
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  add_strides_and_shapes(enc, !batched, o.x, o.w, o.scales, o.biases, 8);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

// 8-row bfloat16 matvec on gen-17+, where it beats qmv_wide. The kernel has no
// batch strides, no column tail and only aligned vector loads (x: uint2,
// scales: uint4, biases: half2).
bool use_qmv_sg8(const Operands &o, int M, int N) {
  if (M != 8 || o.d.get_architecture_gen() < 17) {
    return false;
  }
  if (!kernels::sg8_mode(o.mode)) {
    return false;
  }
  return o.x.dtype() == kernels::kSg8Type && o.out.size() == size_t(8) * N &&
         N % 32 == 0 && o.x.offset() % 8 == 0 && o.scales.offset() % 16 == 0 &&
         o.biases.offset() % 4 == 0;
}

// The prepared path consumes the exact existing bt/sums packing; a fused
// producer may call it without a separate activation-preparation dispatch.
int gpu_core_count(metal::Device &d);
array m8_nax_counters(const Stream &s, int tiles);
void qmv_sg8_prepared(const Operands &o, int N, int K,
                      const array &bt, const array &sums) {
  auto &enc = metal::get_command_encoder(o.s);
  const char* option = std::getenv("MLX_KQUANT_SG8_SPLIT_K");
  const int splits = option && std::string_view(option) == "1"
      ? sg8_register_splits(N,K,gpu_core_count(o.d)) : 1;
  if (splits > 1) {
    array partials({splits, 8, N}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    auto counters = m8_nax_counters(o.s, N / 32);
    auto kernel = get_kernel(o.d, family_of("qmv_sg8_split", o.tiled),
        kernels::qmv_sg8(o.mode, o.tiled, true), 8, N, K);
    if (bridge_testing::counting)
      bridge_testing::record("qmv_sg8_splits" + std::to_string(splits));
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, o.w, o.scales, o.biases);
    enc.set_input_array(bt,3);
    enc.set_input_array(sums,4);
    enc.set_output_array(o.out,5);
    enc.set_bytes(K,6);
    enc.set_bytes(N,7);
    enc.set_output_array(partials,8);
    enc.set_output_array(counters,9);
    enc.set_bytes(splits,10);
    enc.dispatch_threadgroups(MTL::Size(N / 32, splits, 1), MTL::Size(128,1,1));
    return;
  }
  auto kernel = get_kernel(o.d, family_of("qmv_sg8", o.tiled),
                           kernels::qmv_sg8(o.mode, o.tiled), 8, N, K);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(bt, 3);
  enc.set_input_array(sums, 4);
  enc.set_output_array(o.out, 5);
  enc.set_bytes(K, 6);
  enc.set_bytes(N, 7);
  enc.dispatch_threadgroups(MTL::Size(N / 32, 1, 1), MTL::Size(128, 1, 1));
}

// Two dispatches: the prep packs x into MMA operand order with fp32 per-group
// row sums, then qmv_sg8 runs over N / 32 threadgroups.
void qmv_sg8(const Operands &o, int N, int K) {
  const int sum_group_size = o.mode == Mode::A4G64 ? 32 : o.group_size;
  array bt({K * 4}, uint32, nullptr, {});
  array sums({(K / sum_group_size) * 8}, float32, nullptr, {});
  bt.set_data(allocator::malloc(bt.nbytes()));
  sums.set_data(allocator::malloc(sums.nbytes()));
  auto &enc = metal::get_command_encoder(o.s);
  enc.add_temporary(bt);
  enc.add_temporary(sums);

  auto prep = load_kernel(o.d, kernels::qmv_sg8_prep(sum_group_size));
  enc.set_compute_pipeline_state(prep);
  enc.set_input_array(o.x, 0);
  enc.set_output_array(bt, 1);
  enc.set_output_array(sums, 2);
  enc.set_bytes(K, 3);
  enc.dispatch_threadgroups(MTL::Size((K / 32 + 3) / 4, 1, 1),
                            MTL::Size(128, 1, 1));

  qmv_sg8_prepared(o, N, K, bt, sums);
}

// GPU cores from the IORegistry `gpu-core-count` of the accelerator entry
// behind the Metal device (its registry ID, or an ancestor up to 4 levels;
// the first IOAccelerator service as the fallback). Metal itself does not
// expose the count. 0 when nothing publishes it.
int gpu_reported_core_count(metal::Device &d) {
  static const int cores = [&d]() {
    int count = 0;
    auto read = [&count](io_registry_entry_t entry) {
      if (!entry) {
        return false;
      }
      CFTypeRef value = IORegistryEntryCreateCFProperty(
          entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
      if (value) {
        int64_t number = 0;
        if (CFGetTypeID(value) == CFNumberGetTypeID() &&
            CFNumberGetValue(static_cast<CFNumberRef>(value),
                             kCFNumberSInt64Type, &number) &&
            number > 0 && number <= 4096) {
          count = static_cast<int>(number);
        }
        CFRelease(value);
      }
      return count != 0;
    };
    io_registry_entry_t entry = IOServiceGetMatchingService(
        kIOMainPortDefault,
        IORegistryEntryIDMatching(d.mtl_device()->registryID()));
    for (int depth = 0; entry && depth < 4 && !read(entry); ++depth) {
      io_registry_entry_t parent = MACH_PORT_NULL;
      if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) !=
          KERN_SUCCESS) {
        parent = MACH_PORT_NULL;
      }
      IOObjectRelease(entry);
      entry = parent;
    }
    if (entry) {
      IOObjectRelease(entry);
    }
    if (!count) {
      io_registry_entry_t accelerator = IOServiceGetMatchingService(
          kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
      if (accelerator) {
        read(accelerator);
        IOObjectRelease(accelerator);
      }
    }
    return count;
  }();
  return cores;
}

// The reported cores, or 8 when nothing publishes them: the smallest Apple
// silicon GPUs have 7 to 10, so the split rule errs towards fewer splits.
int gpu_core_count(metal::Device &d) {
  const int cores = gpu_reported_core_count(d);
  return cores ? cores : 8;
}

// Source Splash policy: staged decode on Apple GPU family 10 or later,
// at least 16 cores. The experiment is opt-in and applies only at physical M8.
bool staged_decode_spread(metal::Device& d) {
  const char* option = std::getenv("MLX_KQUANT_STAGED_SPREAD");
  return option && std::string_view(option) == "1" &&
      metal_helpers::supports_apple10_cached(d) && gpu_core_count(d) >= 16;
}

// K splits of a tensor-op dispatch (Splash LinearGguf.cpp decodeSplits,
// staged tier {6 threadgroups per core, 512 inputs per partition}): doubles
// while the grid holds fewer than 6 threadgroups per core, each partition
// would keep 512 inputs of whole 32-input units, and the fp32 partials the
// splits publish (splits x rows x N x 4 bytes, written and read back) stay
// under an eighth of the weight bytes (N x K x bits / 8): the taller row
// tiers publish 2-4x the partials of the 8-row one, and on the short-K wide-N
// shapes (K = 2560, N = 12288, 32 rows) the unbounded split measured 0.83x of
// MLX's GEMM where one partition runs at 1.0x (M5 Max).
// The partials bound and the taller tiers are the affine modes'; the K-quant
// modes split as they shipped (the Qwen3.8 GGUF verify is bit-for-bit what
// it was).
int qmm_m8_nax_splits(Mode mode, int N, int K, int cores, int rows, int bits,
                      bool lane_tier = false) {
  const int64_t tiles = N / kernels::kM8TileCols;
  const bool apply_partials_cap =
      is_affine(mode) || (mode == Mode::Q4K && rows > 8 && !lane_tier);
  int splits = 1;
  while (splits < kernels::kM8MaxSplits &&
         tiles * splits < int64_t(6) * cores && K / (2 * splits) >= 512 &&
         (K / 32) % (2 * splits) == 0 &&
         (!apply_partials_cap ||
          int64_t(2 * splits) * rows * 4 * 8 <= int64_t(K) * bits / 8)) {
    splits *= 2;
  }
  return splits;
}

// Tensor-op matmul on gen-17+ (is_nax_available): M = 8 row-major, M = 8..32
// (the 8/16/32-row tiers, affine) or M = 8 (K-quant) Tiled64; whole 64-column tiles, whole 32-input
// units, no batch, aligned operands (x rows as 16-byte tensor rows, scales as
// ushort pairs, biases as half2 pairs). Every Tiled64 mode (1.18-1.40x of
// qmv_sg8 at M = 8 on the Qwen3.8 shapes; the taller tiers stream the
// weights once where qmv_wide re-reads them per 8-row tile); row-major only
// the modes of kernels::m8_nax_row_major_mode. The grid must reach the
// target of m8_nax_grid_reaches_target: when K is too short to split that
// far, the few long threadgroups leave the GPU idle (N = 2048, K = 1536
// affine at M = 8 measured 0.44x of MLX's qmv_wide on 64 threadgroups,
// N = 6144, K = 2048 0.99x on 192, N = 9216, K = 2560 1.23x on 288, M5 Max).
//
// The grid rule: at M = 8 the alternative, qmv_wide on N / 8 row
// threadgroups, streams the weights once too, so the tier must fill the GPU
// as the split rule intends (6 threadgroups per core); above 8 the
// alternatives re-read the weights (qmv_wide's 8-row tiles) or run the GEMM's
// mostly empty 64-row tiles, so two threadgroups per core already win
// (N = 1536, K = 6144: 96 threadgroups 1.6x the GEMM at M = 12..16; N = 2048,
// K = 1536: 64 threadgroups 0.8x, M5 Max).
// The K-quant modes take the 8-row tier at M = 8 on every grid, as they
// shipped; the taller tiers and the grid rule are the affine modes'.
bool m8_nax_grid_reaches_target(Mode mode, int M, int N, int K, int bits,
                                metal::Device &d) {
  const bool q4k_large_vocab = (mode == Mode::Q4K && N >= 65536);
  if (!is_affine(mode) && mode != Mode::Q6K && !q4k_large_vocab) {
    return M == 8;
  }
  if ((mode == Mode::Q6K || q4k_large_vocab) && M == 8) {
    return true;
  }
  const int cores = gpu_core_count(d);
  const int64_t grid =
      int64_t(N / kernels::kM8TileCols) *
      qmm_m8_nax_splits(mode, N, K, cores, kernels::m8_nax_rows(M), bits);
  return grid >= int64_t(M <= 8 ? 6 : 2) * cores;
}

bool use_qmm_m8_nax(const Operands &o, int M, int N, int K) {
  if (!metal::is_nax_available()) {
    return false;
  }
  const int min_m =
      (o.tiled && (o.mode == Mode::Q6K || (o.mode == Mode::Q4K && N >= 65536)))
          ? 4
          : 8;
  if (o.tiled ? (M < min_m || M > kernels::kM8NaxMaxRows)
              : (M != 8 || !kernels::m8_nax_row_major_mode(o.mode))) {
    return false;
  }
  // The affine modes load a super-block's bfloat16 companions as one uint2
  // / uint4.
  const int64_t companion_align = is_affine(o.mode) ? 16 : 2;
  return o.x.dtype() == kernels::kSg8Type && o.out.dtype() == kernels::kSg8Type &&
         o.out.size() == size_t(M) * N && N % kernels::kM8TileCols == 0 &&
         K % 32 == 0 && o.x.offset() % 8 == 0 &&
         o.scales.offset() % companion_align == 0 &&
         o.biases.offset() % companion_align == 0 &&
         m8_nax_grid_reaches_target(o.mode, M, N, K, o.bits, o.d);
}

// The split-K arrival counters of a stream: one uint32 per 64-column tile,
// zero between dispatches (the last arriver of a tile resets its counter).
// Bound as an output so the encoder orders dispatches that share them; each
// stream rotates an 8-slot ring so independent projections (q/k/v, gate/up)
// bind disjoint counter buffers with zero WAW barriers.
array m8_nax_counters(const Stream &s, int tiles) {
  struct StreamRing {
    std::array<std::optional<array>, 8> slots;
    size_t cursor = 0;
  };
  static std::mutex mutex;
  static std::unordered_map<int, StreamRing> by_stream;
  std::lock_guard<std::mutex> lock(mutex);
  auto &ring = by_stream[s.index];
  const size_t idx = ring.cursor & 7u;
  ring.cursor = (ring.cursor + 1u) & 7u;
  auto &slot = ring.slots[idx];
  if (slot.has_value() && slot->size() >= size_t(tiles)) {
    return *slot;
  }
  auto &enc = metal::get_command_encoder(s);
  int size = std::max(tiles, 4096);
  array zero(uint32_t(0), uint32);
  array counters({size}, uint32, nullptr, {});
  fill_gpu(zero, counters, s);
  enc.add_temporary(zero);
  if (slot.has_value()) {
    enc.add_temporary(*slot);
  }
  slot = counters;
  return counters;
}

// One dispatch: grid (N / 64, splits) of 64 threads. Splits > 1 publish fp32
// partials [splits][rows][N] in a temporary; the last-arriving partition of
// a tile sums them in split order (kquant_m8_nax.h).
void qmm_m8_nax(const Operands &o, int M, int N, int K, bool lane_tier = false) {
  const int tiles = N / kernels::kM8TileCols;
  const int rows = o.tiled ? kernels::m8_nax_rows(M) : 8;
  const int splits = qmm_m8_nax_splits(o.mode, N, K, gpu_core_count(o.d), rows,
                                       o.bits, lane_tier);
  if (bridge_testing::counting) {
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(o.d, kernels::qmm_m8_nax_family(o.tiled, rows),
                           kernels::qmm_m8_nax(o.mode, o.tiled, rows), M, N, K);
  auto &enc = metal::get_command_encoder(o.s);
  array partials = o.out;
  array counters = o.out;
  if (splits > 1) {
    partials = array({splits * rows * N}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(o.s, tiles);
  }
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_output_array(partials, 5);
  enc.set_output_array(counters, 6);
  enc.set_bytes(K, 7);
  enc.set_bytes(N, 8);
  enc.set_bytes(splits, 9);
  enc.set_bytes(M, 10);
  const uint32_t spread = (M == 8 || lane_tier) && staged_decode_spread(o.d);
  enc.set_bytes(spread, 11);
  enc.dispatch_threadgroups(MTL::Size(tiles, splits, 1), MTL::Size(64, 1, 1));
}

// The K-quant qvm kernels tile 32 / pack_factor packs per thread, so a
// simdgroup covers 32 columns whatever the group size (16 for q6k/q3k).
constexpr int qvm_columns_per_simdgroup = 32;

void qvm_split_k(const Operands &o, int M, int N, int K) {
  auto &enc = metal::get_command_encoder(o.s);
  const auto &x = o.x;
  const auto &w = o.w;
  const auto &scales = o.scales;
  const auto &biases = o.biases;

  int split_k = K > 8192 ? kernels::kSplitKLarge : kernels::kSplitKSmall;
  int split_D = (K + split_k - 1) / split_k;
  int B = o.out.size() / M / N;
  B *= split_k;

  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  // Round up: IQ4_NL allows N in 32s, and the kernel skips a simdgroup whose
  // columns start at or past N.
  int bn = qvm_columns_per_simdgroup * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  auto x_shape = x.shape();
  auto x_strides = x.strides();
  if (x_shape.size() == 1) {
    x_shape.insert(x_shape.begin(), 1);
    x_strides.insert(x_strides.begin(), 0);
  }
  int x_ndim = x_shape.size();
  int x_batch_ndims = x_ndim - 2;
  int w_batch_ndims = w.ndim() - 2;
  auto w_shape = w.shape();
  auto w_strides = w.strides();
  auto s_strides = scales.strides();

  x_shape.insert(x_shape.end() - 2, split_k);
  x_shape.back() /= split_k;
  x_strides.insert(x_strides.end() - 2, split_D);
  x_strides[x_ndim - 1] = split_D;
  x_batch_ndims += 1;

  w_shape.insert(w_shape.end() - 2, split_k);
  w_shape[w.ndim() - 1] /= split_k;
  w_strides.insert(w_strides.end() - 2, split_D * w.shape(-1));
  w_batch_ndims += 1;
  s_strides.insert(s_strides.end() - 2, split_D * scales.shape(-1));

  int final_block_size = K - (split_k - 1) * split_D;

  auto temp_shape = o.out.shape();
  if (temp_shape.size() == 1) {
    temp_shape.insert(temp_shape.begin(), 1);
  }
  temp_shape.insert(temp_shape.end() - 2, split_k);
  array intermediate(temp_shape, x.dtype(), nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  enc.add_temporary(intermediate);

  auto kernel = get_kernel(o.d, "qvm_split_k",
                           kernels::qvm_split_k(o.mode, x.dtype(), split_k));
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  int c = 3;
  enc.set_input_array(x, c++);
  enc.set_output_array(intermediate, c++);
  enc.set_bytes(split_D, c++);
  enc.set_bytes(N, c++);
  enc.set_bytes(x_batch_ndims, c++);
  enc.set_vector_bytes(x_shape, c++);
  enc.set_vector_bytes(x_strides, c++);
  enc.set_bytes(w_batch_ndims, c++);
  enc.set_vector_bytes(w_shape, c++);
  enc.set_vector_bytes(w_strides, c++);
  enc.set_vector_bytes(s_strides, c++);
  auto b_strides = biases.strides();
  b_strides.insert(b_strides.end() - 2, split_D * biases.shape(-1));
  enc.set_vector_bytes(b_strides, c++);
  enc.set_bytes(final_block_size, c++);
  enc.dispatch_threadgroups(grid_dims, group_dims);

  int axis = intermediate.ndim() - 3;
  ReductionPlan plan(ReductionOpType::ContiguousStridedReduce,
                     {intermediate.shape(axis)}, {intermediate.strides(axis)});
  strided_reduce_general_dispatch(intermediate, o.out, "sum", plan, {axis}, enc,
                                  o.d, o.s);
}

void qvm(const Operands &o, int M, int N, int K) {
  int B = o.out.size() / M / N;
  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = qvm_columns_per_simdgroup * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  auto kernel =
      get_kernel(o.d, "qvm", kernels::qvm(o.mode, o.x.dtype(), B > 1));
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  add_strides_and_shapes(enc, B <= 1, o.x, o.w, o.scales, o.biases, 7);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

// The NAX family covers qmm with a transposed weight only.
void qmm_nax(const Operands &o, int M, int N, int K) {
  int B = o.out.size() / M / N;
  constexpr auto tile = kernels::kNaxTile;
  const bool prefill_128 = o.tiled && o.x.dtype() == bfloat16 && M >= 65 &&
                           metallib_has_kquant_prefill128(o.d);
  MTL::Size group_dims =
      prefill_128 ? MTL::Size(128, 1, 1) : MTL::Size(32, tile.wn, tile.wm);
  MTL::Size grid_dims = prefill_128
      ? p128_grid_dims(M, N)
      : MTL::Size((N + tile.bn - 1) / tile.bn, (M + tile.bm - 1) / tile.bm, B);

  bool aligned = N % tile.bn == 0;
  std::string kname = prefill_128
      ? kernels::qmm_t_nax_t64_p128_bf16(o.mode)
      : kernels::qmm_t_nax(o.mode, o.x.dtype(), aligned, B > 1, o.tiled);
  if (bridge_testing::counting && prefill_128) {
    bridge_testing::record("qmm_t_nax_t64_p128");
  }
  std::string family = family_of("qmm_t_nax", o.tiled);
  auto kernel = get_kernel(o.d, family, kname, M, N, K);
  array w = prefill_128 ? ensure_aligned16_matrix(o.w, o.s) : o.w;
  array scales = prefill_128 ? ensure_aligned16_matrix(o.scales, o.s) : o.scales;
  array biases = prefill_128 ? ensure_aligned16_matrix(o.biases, o.s) : o.biases;
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  add_strides_and_shapes(enc, B <= 1, o.x, o.w, o.scales, o.biases, 8);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

void qmm(const Operands &o, bool transpose, int M, int N, int K) {
  if (metal::is_nax_available() && transpose && (K % 64 == 0) &&
      (env::enable_tf32() || o.x.dtype() != float32)) {
    return qmm_nax(o, M, N, K);
  }

  int B = o.out.size() / M / N;
  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  bool aligned = N % 32 == 0;
  bool batched = B > 1;
  auto kernel = transpose
      ? get_kernel(
            o.d, family_of("qmm_t", o.tiled),
            kernels::qmm_t(o.mode, o.x.dtype(), aligned, batched, o.tiled), M,
            N, K)
      : get_kernel(o.d, "qmm_n", kernels::qmm_n(o.mode, o.x.dtype(), batched),
                   M, N, K);
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  add_strides_and_shapes(enc, B <= 1, o.x, o.w, o.scales, o.biases, 8);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

// The K partitions qmm_splitk runs; 1 sends it to qmm.
int splitk_count(Mode mode, int group_size, int M, int N, int K,
                 bool tiled = false, Dtype x_dtype = bfloat16) {
  if (M >= 65 && (K % 64 == 0) && metal::is_nax_available()) {
    return 1;
  }
  // Keep M = 18..64 BF16 Tiled64 Q6_K/Q5_K/IQ3_S/IQ4_XS projections
  // (N >= 2048, e.g. Qwen-Image N=3072, Qwen2.5-VL N=3584, Muse-Glimmer-1.5)
  // and ragged M = 10..32 BF16 Tiled64 Q4_K projections (N >= 2048, e.g.
  // mixed verify+decode waves) on Metal 4 NAX qmm_t_nax_t64 instead of
  // dropping off NAX onto legacy non-NAX qmm_t_splitk_t64 + FP32 scratch +
  // accum, while preserving FP32 / row-major / M = 40 Q4_K split-K parity
  // tests and affine split-K contracts unchanged (for M = 33..64, wide
  // N >= 4160 already yields split_k = 1 naturally).
  if (tiled && x_dtype == bfloat16 && N >= 2048 && (K % 64 == 0) &&
      metal::is_nax_available() &&
      (((mode == Mode::Q6K || mode == Mode::Q5K || mode == Mode::IQ3S ||
         mode == Mode::IQ4XS) &&
        M >= 18) ||
       (mode == Mode::Q4K && M >= 10 && M <= 32))) {
    return 1;
  }
  // Target ~512 threadgroups.
  int bm = 32, bn = 32;
  int n_tiles = (N + bn - 1) / bn;
  int m_tiles = (M + bm - 1) / bm;
  int current_tgs = n_tiles * m_tiles;
  int split_k = std::max(1, 512 / current_tgs);

  // qmm_t_splitk tiles K by BK=32 without bounding it, so every partition
  // must be whole BK tiles and whole groups.
  int k_align = group_size > 32 ? group_size : 32;
  split_k = std::min(split_k, K / k_align);
  while (split_k > 1 && (K % (split_k * k_align) != 0)) {
    split_k--;
  }
  return split_k;
}

void qmm_splitk(const Operands &o, int M, int N, int K) {
  int bm = 32, bn = 32;
  int n_tiles = (N + bn - 1) / bn;
  int m_tiles = (M + bm - 1) / bm;
  int split_k =
      splitk_count(o.mode, o.group_size, M, N, K, o.tiled, o.x.dtype());
  if (split_k <= 1) {
    return qmm(o, true, M, N, K);
  }

  int k_partition_size = K / split_k;
  int split_k_partition_stride = M * N;

  // Allocate a float32 buffer for the partial sums, so that each partition is
  // rounded to the output type only once, after they're summed, as in
  // steel_matmul_splitk and upstream quantized.cpp.
  auto &enc = metal::get_command_encoder(o.s);
  array intermediate({split_k, M, N}, float32, nullptr, {});
  intermediate.set_data(allocator::malloc(intermediate.nbytes()));
  enc.add_temporary(intermediate);

  MTL::Size group_dims(32, 2, 2);
  MTL::Size grid_dims(n_tiles, m_tiles, split_k);

  bool aligned = N % 32 == 0;
  auto kernel = get_kernel(
      o.d, family_of("qmm_t_splitk", o.tiled),
      kernels::qmm_t_splitk(o.mode, o.x.dtype(), aligned, o.tiled), M, N, K);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(intermediate, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  enc.set_bytes(k_partition_size, 8);
  enc.set_bytes(split_k_partition_stride, 9);
  enc.dispatch_threadgroups(grid_dims, group_dims);

  // Sum the partitions and cast to the output type.
  auto accum_kname = "steel_gemm_splitk_accum_" + type_to_name(o.out) + "_" +
                     type_to_name(intermediate);
  auto accum_kernel = get_steel_gemm_splitk_accum_kernel(
      o.d, accum_kname, intermediate, o.out, false);
  enc.set_compute_pipeline_state(accum_kernel);
  enc.set_input_array(intermediate, 0);
  enc.set_output_array(o.out, 1);
  enc.set_bytes(split_k, 2);
  enc.set_bytes(split_k_partition_stride, 3);
  enc.set_bytes(N, 4);
  enc.dispatch_threads(MTL::Size(N, M, 1), get_block_dims(N, M, 1));
}

void gather_qmm(const Operands &o, const array &lhs_indices,
                const array &rhs_indices, bool transpose, int M, int N, int K) {
  int B = o.out.size() / M / N;
  int wm = 2;
  int wn = 2;
  int bm = 32;
  int bn = 32;
  MTL::Size group_dims(32, wn, wm);
  MTL::Size grid_dims((N + bn - 1) / bn, (M + bm - 1) / bm, B);

  bool aligned = N % 32 == 0;
  auto kernel =
      transpose
          ? get_kernel(o.d, "gather_qmm_t",
                       kernels::gather_qmm_t(o.mode, o.x.dtype(), aligned))
          : get_kernel(o.d, "gather_qmm_n",
                       kernels::gather_qmm_n(o.mode, o.x.dtype()));
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  int c = 3;
  enc.set_input_array(o.x, c++);
  enc.set_input_array(lhs_indices, c++);
  enc.set_input_array(rhs_indices, c++);
  enc.set_output_array(o.out, c++);
  enc.set_bytes(K, c++);
  enc.set_bytes(N, c++);
  enc.set_bytes(M, c++);
  c = add_strides_and_shapes(enc, false, o.x, o.w, o.scales, o.biases, c);
  add_gather_strides_and_shapes(enc, lhs_indices, rhs_indices, c);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qmv(const Operands &o, const array &lhs_indices,
                const array &rhs_indices, int M, int N, int K) {
  int B = o.out.size() / M / N;
  int bn = 8;
  int bk = 32;
  MTL::Size group_dims(bk, 2, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  bool fast = N % bn == 0 && K % 512 == 0;
  auto kernel = get_kernel(o.d, fast ? "gather_qmv_fast" : "gather_qmv",
                           kernels::gather_qmv(o.mode, o.x.dtype(), fast));
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  int c = 3;
  enc.set_input_array(o.x, c++);
  enc.set_input_array(lhs_indices, c++);
  enc.set_input_array(rhs_indices, c++);
  enc.set_output_array(o.out, c++);
  enc.set_bytes(K, c++);
  enc.set_bytes(N, c++);
  c = add_strides_and_shapes(enc, false, o.x, o.w, o.scales, o.biases, c);
  add_gather_strides_and_shapes(enc, lhs_indices, rhs_indices, c);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

void gather_qvm(const Operands &o, const array &lhs_indices,
                const array &rhs_indices, int M, int N, int K) {
  int B = o.out.size() / M / N;
  constexpr int num_simdgroups = 2;
  constexpr int bk = 32;
  int bn = qvm_columns_per_simdgroup * num_simdgroups;
  MTL::Size group_dims(bk, num_simdgroups, 1);
  MTL::Size grid_dims(M, (N + bn - 1) / bn, B);

  auto kernel =
      get_kernel(o.d, "gather_qvm", kernels::gather_qvm(o.mode, o.x.dtype()));
  auto &enc = metal::get_command_encoder(o.s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, o.w, o.scales, o.biases);
  int c = 3;
  enc.set_input_array(o.x, c++);
  enc.set_input_array(lhs_indices, c++);
  enc.set_input_array(rhs_indices, c++);
  enc.set_output_array(o.out, c++);
  enc.set_bytes(K, c++);
  enc.set_bytes(N, c++);
  c = add_strides_and_shapes(enc, false, o.x, o.w, o.scales, o.biases, c);
  add_gather_strides_and_shapes(enc, lhs_indices, rhs_indices, c);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

// lhs_indices are implied: x is broadcast against rhs_indices and copied as
// if the lhs gather had been applied, then the sorted rhs walk reuses each
// expert's weights across consecutive rows.
void gather_qmm_rhs(const array &x_, const array &w_, const array &scales_,
                    const array &biases_, const array &indices_, array &out,
                    bool transpose, Mode mode, int M, int N, int K,
                    bool fixed_tile, bool allow_tf32, int max_y_tiles,
                    int max_group, metal::Device &d, const Stream &s) {
  array indices = ensure_row_contiguous(indices_, s);
  auto broadcast_with_indices = [&s, &indices](const array &x) {
    if (x.size() / x.shape(-2) / x.shape(-1) == indices.size()) {
      return ensure_row_contiguous(x, s);
    }
    auto x_shape = indices.shape();
    x_shape.push_back(x.shape(-2));
    x_shape.push_back(x.shape(-1));
    array new_x(std::move(x_shape), x.dtype(), nullptr, {});
    broadcast(x, new_x);
    return ensure_row_contiguous(new_x, s);
  };
  array x = broadcast_with_indices(x_);
  array w = ensure_row_contiguous(w_, s);
  array scales = ensure_row_contiguous(scales_, s);
  array biases = ensure_row_contiguous(biases_, s);
  auto &enc = metal::get_command_encoder(s);

  // Tensor-op route: per-expert row tiles over `offsets`, so the small
  // simdgroup tiles below (which straddle experts and re-dequantize) are only
  // the fallback. Aligned tiles only; float32 only under tf32 as qmm does.
  if (!bridge_testing::force_gather_rhs_fallback &&
      metal::is_nax_available() && transpose && N % 64 == 0 &&
      K % 64 == 0 &&
      (allow_tf32 || env::enable_tf32() || x.dtype() != float32)) {
    const int E = w.size() / w.shape(-1) / w.shape(-2);
    const int num_groups =
        (max_group > 0 && max_group < E) ? max_group : E;
    const auto &tile =
        kernels::kRhsNaxTiles[fixed_tile || M / num_groups < kernels::kRhsNaxWideRows
                                  ? 0
                                  : 1];
    array offsets = gather_mm_offsets(indices, num_groups, M, d, s);
    auto kernel = get_kernel(d, "gather_qmm_rhs_nax_nt",
                             kernels::gather_qmm_rhs_nax(mode, x.dtype(), tile),
                             M, N, K);
    enc.set_compute_pipeline_state(kernel);
    int c = 0;
    enc.set_input_array(x, c++);
    enc.set_input_array_with_budget(w, c++, 0);
    enc.set_input_array_with_budget(scales, c++, 0);
    enc.set_input_array_with_budget(biases, c++, 0);
    enc.set_input_array(offsets, c++);
    enc.set_output_array(out, c++);
    enc.set_bytes(M, c++);
    enc.set_bytes(N, c++);
    enc.set_bytes(K, c++);
    enc.set_bytes(num_groups, c++);
    const int default_y_tiles =
        std::min(M, (M + tile.bm - 1) / tile.bm + num_groups - 1);
    const int y_tiles =
        (fixed_tile && max_y_tiles > 0)
            ? std::min(default_y_tiles, max_y_tiles)
            : default_y_tiles;
    enc.dispatch_threadgroups(
        MTL::Size(N / tile.bn, y_tiles, 1),
        MTL::Size(32, tile.wn, tile.wm));
    return;
  }

  constexpr auto tile = kernels::kRhsTile;
  const bool align_M = (M % tile.bm) == 0;
  const bool align_N = (N % tile.bn) == 0;
  const bool align_K = (K % tile.bk) == 0;

  std::string kname = kernels::gather_qmm_rhs(mode, x.dtype(), transpose);
  metal::MTLFCList func_consts = {
      {&align_M, MTL::DataType::DataTypeBool, 200},
      {&align_N, MTL::DataType::DataTypeBool, 201},
      {&align_K, MTL::DataType::DataTypeBool, 202},
  };
  std::string hash_name;
  concatenate(hash_name, kname, "_align_M_", align_M ? 't' : 'n', "_align_N_",
              align_N ? 't' : 'n', "_align_K_", align_K ? 't' : 'n');

  bridge_testing::record(transpose ? "gather_qmm_rhs_nt" : "gather_qmm_rhs_nn");
  auto kernel = load_kernel(d, kname, hash_name, func_consts);
  enc.set_compute_pipeline_state(kernel);

  MTL::Size group_dims(32, tile.wn, tile.wm);
  MTL::Size grid_dims((N + tile.bn - 1) / tile.bn, (M + tile.bm - 1) / tile.bm,
                      1);

  int c = 0;
  enc.set_input_array(x, c++);
  enc.set_input_array_with_budget(w, c++, 0);
  enc.set_input_array_with_budget(scales, c++, 0);
  enc.set_input_array_with_budget(biases, c++, 0);
  enc.set_input_array(indices, c++);
  enc.set_output_array(out, c++);
  enc.set_bytes(M, c++);
  enc.set_bytes(N, c++);
  enc.set_bytes(K, c++);
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

int qmv_vector_limit(int K, int N, bool transpose, metal::Device &d) {
  int vector_limit = transpose ? get_qmv_batch_limit(K, N, d) : 4;
  if (const char *e = std::getenv("MLX_QMM_SPLITK_MIN_M")) {
    int v = std::atoi(e);
    if (v > 0) {
      vector_limit = v;
    }
  }
  return vector_limit;
}

// Splash 1.9.1 latency-splits law (`KernelSelection.cpp` `latencySplits`) for
// the 8-SG MatmulLaneQuads Q4_K decode tile (BN = 32, 4608 B in flight/TG).
// Independent of M so lane-tier M = 8, 16, 24, 32 keep bit-identical K splits.
int q4k_matrix_splits(int N, int K, int cores) {
  const int64_t tiles = N / 32;
  const int64_t have = tiles * 4608;
  const int64_t need = int64_t(cores) * 8400;
  int splits = 1;
  while (splits < kernels::kM8MaxSplits && have * splits < need &&
         K / (2 * splits) >= 512 && (K / 32) % (2 * splits) == 0) {
    splits *= 2;
  }
  // Long-K tail-wave mitigation (e.g. down_proj N=6656, K=19968 -> 208 tiles
  // = 5.2 waves on 40 cores): when the grid runs < 16 waves and leaves a
  // <= half-full tail wave, double splits (up to 4) while each split retains
  // >= 4096 K elements. Still M-independent for lane-tier bit-exactness.
  while (splits < 4 && cores > 0 && K >= 12288 && tiles * splits > cores &&
         tiles * splits < int64_t(cores) * 16 &&
         ((tiles * splits) % cores) > 0 &&
         ((tiles * splits) % cores) * 2 <= cores &&
         K / (2 * splits) >= 4096 && (K / 32) % (2 * splits) == 0) {
    splits *= 2;
  }
  return splits;
}

bool q4k_matrix_nax_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix;
}

bool q4k_matrix_swiglu_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix_swiglu;
}

bool q4k_matrix_swiglu_general_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix_swiglu_general;
}

bool iq3s_matrix_swiglu_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_iq3s_matrix_swiglu;
}

bool use_matrix_nax_swiglu_non_uniform(
    Mode mode, StoreEpilogue epilogue, int M, int N, int K,
    metal::Device &d) {
  if (epilogue != StoreEpilogue::Swiglu || M < 1 ||
      M > kernels::kM8NaxMaxRows || N <= 0 ||
      N % kernels::kM8TileCols != 0 || K <= 0 || K % 256 != 0) {
    return false;
  }
  if (mode == Mode::Q4K) {
    return !(M == 8 && N == 2048 && K == 4096) &&
           q4k_matrix_swiglu_general_device_ready(d);
  }
  if (mode == Mode::IQ3S) {
    return iq3s_matrix_swiglu_device_ready(d);
  }
  return false;
}

bool a4g64_matrix_nax_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_a4g64_matrix;
}

bool q4k_matrix_argmax_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix_argmax;
}

bool q4k_matrix_col_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix_col;
}

bool q4k_matrix_argmax_general_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_q4k_matrix_argmax_general;
}

bool q4k_matrix_argmax_col_device_ready(metal::Device &d, bool uniform) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  const auto caps = kquant_prefill_caps(d);
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         (uniform ? caps.has_q4k_matrix_argmax_col
                  : caps.has_q4k_matrix_argmax_col_general);
}

bool q4k_matrix_topk64_device_ready(metal::Device &d, bool uniform,
                                    uint32_t flags = 0u) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  const auto caps = kquant_prefill_caps(d);
  if (flags != 0u && !caps.has_q4k_matrix_topk64_flags) {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         (uniform ? caps.has_q4k_matrix_topk64
                  : caps.has_q4k_matrix_topk64_general);
}

bool kquant_matrix_nax_ext_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_kquant_matrix_nax_ext;
}

bool kquant_dual_matrix_nax_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_kquant_dual_matrix_nax;
}

bool matrix_nax_swiglu_stacked_device_ready(metal::Device &d) {
  if (const char *v = std::getenv("MLX_KQUANT_MATRIX_NAX");
      v && std::string_view(v) == "0") {
    return false;
  }
  if (const char *v = std::getenv("MLX_KQUANT_SWIGLU_STACKED");
      v && std::string_view(v) == "0") {
    return false;
  }
  return metal::is_nax_available() &&
         metal_helpers::supports_apple10_cached(d) &&
         kquant_prefill_caps(d).has_matrix_nax_swiglu_stacked;
}

bool use_a4g64_matrix_nax(const Operands &o, int M, int N, int K) {
  if (!o.tiled || o.mode != Mode::A4G64 ||
      !a4g64_matrix_nax_device_ready(o.d)) {
    return false;
  }
  if (o.x.dtype() != bfloat16 || o.out.dtype() != bfloat16 || M < 1 ||
      M > kernels::kM8NaxMaxRows || N % kernels::kM8TileCols != 0 ||
      K % 256 != 0 || o.out.size() != size_t(M) * N ||
      o.x.offset() % 8 != 0 || o.scales.offset() % 8 != 0 ||
      o.biases.offset() % 8 != 0) {
    return false;
  }
  if (M == 1) {
    return true;
  }
  if (const char *v = std::getenv("MLX_KQUANT_A4G64_MATRIX_ALL_M");
      v && std::string_view(v) == "1") {
    return true;
  }
  // At M = 2..32, require at least one 32-column tile per GPU core so narrow
  // projections (`N = 1024` on 40-core GPUs) keep `qmv_wide_t64`/`qmm_splitk_t64`
  // while Muse-Glimmer `conv_proj` (`N = 1664`, 52 tiles), DFlash2 `fc`
  // (`N = 5120`/`6656`), `qkv_proj`, `gate_up`, `down_proj`, and `context_kv`
  // run 8-SG zero-staging MatmulLaneQuads (`col_m2` at M = 2, `m8`/`m16`/`m32`
  // at M = 3..32) with Splash's `q4k_matrix_splits` law.
  return M >= 2 && (N / 32) >= gpu_core_count(o.d);
}

// Dispatch zero-staging 8-SG MatmulLaneQuads (M = 3..32) or column (M = 1..2)
// kernel for `a4g64@t64`. At M = 1, holds splits = 1 so merged vs separate
// narrow projections preserve bit-exact K-reduction order; at M = 2..32
// applies Splash's exact `q4k_matrix_splits(N, K, cores)` latency-splits law
// (splitting `conv_proj` N=1664 and long-K tail waves such as Muse-Glimmer
// DFlash2 `fc` N=6656, K=33280).
void a4g64_matrix_nax(const Operands &o, int M, int N, int K) {
  auto &enc = metal::get_command_encoder(o.s);
  array w = ensure_aligned16_matrix(o.w, o.s);
  array scales = ensure_aligned16_matrix(o.scales, o.s);
  array biases = ensure_aligned16_matrix(o.biases, o.s);
  const int tiles = N / 32;

  if (M == 1 || M == 2) {
    array x = ensure_aligned16_matrix(o.x, o.s);
    const int splits =
        (M == 2) ? q4k_matrix_splits(N, K, gpu_core_count(o.d)) : 1;
    if (bridge_testing::counting) {
      bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
    }
    auto kernel = get_kernel(o.d, "a4g64_matrix_nax_t64_col",
                             kernels::a4g64_col_t64(M), M, N, K);
    array partials = o.out;
    array counters = o.out;
    if (splits > 1) {
      partials = array({splits * M * N}, float32, nullptr, {});
      partials.set_data(allocator::malloc(partials.nbytes()));
      enc.add_temporary(partials);
      counters = m8_nax_counters(o.s, tiles);
    }
    const uint32_t uK = static_cast<uint32_t>(K);
    const uint32_t uN = static_cast<uint32_t>(N);
    const uint32_t uSplits = static_cast<uint32_t>(splits);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w, scales, biases);
    enc.set_input_array(x, 3);
    enc.set_output_array(o.out, 4);
    enc.set_output_array(partials, 5);
    enc.set_output_array(counters, 6);
    enc.set_bytes(uK, 7);
    enc.set_bytes(uN, 8);
    enc.set_bytes(uSplits, 9);
    enc.dispatch_threadgroups(MTL::Size(tiles, splits, 1), MTL::Size(32, 8, 1));
    return;
  }

  const int height = kernels::m8_nax_rows(M);
  const int row_groups = (M + height - 1) / height;
  const int splits =
      (row_groups == 1) ? q4k_matrix_splits(N, K, gpu_core_count(o.d)) : 1;
  if (bridge_testing::counting) {
    bridge_testing::record("a4g64_matrix_nax_t64");
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(o.d, kernels::qmm_m8_nax_family(true, height),
                           kernels::a4g64_matrix_nax_t64(height), M, N, K);
  array partials = o.out;
  array counters = o.out;
  if (splits > 1) {
    partials = array({splits * M * N}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(o.s, tiles * row_groups);
  }
  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uN = static_cast<uint32_t>(N);
  const uint32_t uSplits = static_cast<uint32_t>(splits);
  const uint32_t uM = static_cast<uint32_t>(M);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(o.x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_output_array(partials, 5);
  enc.set_output_array(counters, 6);
  enc.set_bytes(uK, 7);
  enc.set_bytes(uN, 8);
  enc.set_bytes(uSplits, 9);
  enc.set_bytes(uM, 10);
  enc.dispatch_threadgroups(MTL::Size(tiles, splits, row_groups),
                            MTL::Size(32, 8, 1));
}

bool use_q4k_matrix_nax(const Operands &o, int M, int N, int K) {
  if (!o.tiled || o.mode != Mode::Q4K || !q4k_matrix_nax_device_ready(o.d)) {
    return false;
  }
  if (N % kernels::kM8TileCols != 0 || K % 256 != 0 ||
      o.out.size() != size_t(M) * N) {
    return false;
  }
  const bool uniform = is_q4k_uniform(o.mode, Layout::Tiled64, o.biases);
  if (uniform) {
    return M >= 1 && (o.x.dtype() == bfloat16 || o.x.dtype() == float32 ||
                      o.x.dtype() == float16);
  }
  if (o.x.dtype() != bfloat16 || o.out.dtype() != bfloat16 || M < 1 ||
      M > kernels::kM8NaxMaxRows || o.x.offset() % 8 != 0 ||
      o.scales.offset() % 2 != 0 || o.biases.offset() % 4 != 0) {
    return false;
  }
  if (M == 1 || M == 2) {
    return q4k_matrix_col_device_ready(o.d);
  }
  return true;
}

// Dispatch zero-staging MatmulLaneQuads Q4_K (or uniform q4ku column/generic,
// with optional fused `UpWithGate` SwiGLU store epilogue for both uniform q4ku
// and non-uniform Q4_K BF16) kernel for `o`.
void q4k_matrix_nax(const Operands &o, int M, int N, int K,
                    const array *aux_swiglu = nullptr) {
  const bool uniform = is_q4k_uniform(o.mode, Layout::Tiled64, o.biases);
  const bool out_f32 = (o.out.dtype() == float32);
  const bool has_swiglu = (aux_swiglu != nullptr);
  auto &enc = metal::get_command_encoder(o.s);
  array w = ensure_aligned16_matrix(o.w, o.s);
  array scales = uniform ? o.scales : ensure_aligned16_matrix(o.scales, o.s);
  array biases = ensure_aligned16_matrix(o.biases, o.s);

  if (!has_swiglu && uniform &&
      (o.x.dtype() == float32 || o.x.dtype() == float16)) {
    const bool is_f32 = (o.x.dtype() == float32);
    auto kernel = get_kernel(o.d, "qmm_t64_u_generic",
                             kernels::q4k_generic_u_t64(is_f32), M, N, K);
    const uint32_t uK = static_cast<uint32_t>(K);
    const uint32_t uN = static_cast<uint32_t>(N);
    const uint32_t uM = static_cast<uint32_t>(M);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w, scales, biases);
    enc.set_input_array(o.x, 3);
    enc.set_output_array(o.out, 4);
    enc.set_bytes(uK, 5);
    enc.set_bytes(uN, 6);
    enc.set_bytes(uM, 7);
    enc.dispatch_threadgroups(MTL::Size(N / 32, 1, M), MTL::Size(32, 8, 1));
    return;
  }

  if ((uniform ||
       (has_swiglu ? q4k_matrix_swiglu_general_device_ready(o.d)
                   : q4k_matrix_col_device_ready(o.d))) &&
      (M == 1 || M == 2)) {
    array x = ensure_aligned16_matrix(o.x, o.s);
    const int tiles = N / 32;
    const int splits = q4k_matrix_splits(N, K, gpu_core_count(o.d));
    if (bridge_testing::counting) {
      if (uniform) {
        bridge_testing::record("qmm_matrix_nax_t64_col");
        if (has_swiglu) {
          bridge_testing::record("qmm_matrix_nax_t64_u_col");
          bridge_testing::record("qmm_matrix_nax_t64_u_swiglu");
        }
      } else if (has_swiglu) {
        bridge_testing::record("qmm_matrix_nax_t64_swiglu");
      }
      bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
    }
    auto kernel = get_kernel(
        o.d,
        has_swiglu
            ? (uniform ? "qmm_matrix_nax_t64_u_col_swiglu"
                       : "qmm_matrix_nax_t64_col_swiglu")
            : (uniform ? "qmm_matrix_nax_t64_u_col" : "qmm_matrix_nax_t64_col"),
        has_swiglu ? kernels::q4k_col_swiglu_t64(M, uniform)
                   : kernels::q4k_col_t64(M, uniform, out_f32),
        M, N, K);
    array partials = o.out;
    array counters = o.out;
    if (splits > 1) {
      partials = array({splits * M * N}, float32, nullptr, {});
      partials.set_data(allocator::malloc(partials.nbytes()));
      enc.add_temporary(partials);
      counters = m8_nax_counters(o.s, tiles);
    }
    const uint32_t uK = static_cast<uint32_t>(K);
    const uint32_t uN = static_cast<uint32_t>(N);
    const uint32_t uSplits = static_cast<uint32_t>(splits);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w, scales, biases);
    enc.set_input_array(x, 3);
    enc.set_output_array(o.out, 4);
    enc.set_output_array(partials, 5);
    enc.set_output_array(counters, 6);
    enc.set_bytes(uK, 7);
    enc.set_bytes(uN, 8);
    enc.set_bytes(uSplits, 9);
    if (has_swiglu) {
      enc.set_input_array(*aux_swiglu, 10);
    }
    enc.dispatch_threadgroups(MTL::Size(tiles, splits, 1), MTL::Size(32, 8, 1));
    return;
  }

  const int height = kernels::m8_nax_rows(M);
  const int row_groups = (M + height - 1) / height;
  const int tiles = N / 32;
  const int splits =
      (row_groups == 1) ? q4k_matrix_splits(N, K, gpu_core_count(o.d)) : 1;
  if (bridge_testing::counting) {
    bridge_testing::record("qmm_matrix_nax_t64");
    if (uniform) {
      bridge_testing::record("qmm_matrix_nax_t64_u");
    }
    if (has_swiglu) {
      bridge_testing::record(uniform ? "qmm_matrix_nax_t64_u_swiglu"
                                     : "qmm_matrix_nax_t64_swiglu");
    }
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(
      o.d,
      has_swiglu
          ? (uniform ? "qmm_matrix_nax_t64_u_swiglu_mat"
                     : "qmm_matrix_nax_t64_swiglu_mat")
          : kernels::qmm_m8_nax_family(true, height),
      has_swiglu ? kernels::q4k_matrix_nax_swiglu_t64(height, uniform)
                 : kernels::q4k_matrix_nax_t64(height, uniform, out_f32),
      M, N, K);
  array x = (uniform || o.x.offset() % 8 != 0)
                ? ensure_aligned16_matrix(o.x, o.s)
                : o.x;
  array partials = o.out;
  array counters = o.out;
  if (splits > 1) {
    partials = array({splits * M * N}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(o.s, tiles * row_groups);
  }
  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uN = static_cast<uint32_t>(N);
  const uint32_t uSplits = static_cast<uint32_t>(splits);
  const uint32_t uM = static_cast<uint32_t>(M);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_output_array(partials, 5);
  enc.set_output_array(counters, 6);
  enc.set_bytes(uK, 7);
  enc.set_bytes(uN, 8);
  enc.set_bytes(uSplits, 9);
  enc.set_bytes(uM, 10);
  if (has_swiglu) {
    enc.set_input_array(*aux_swiglu, 11);
  }
  enc.dispatch_threadgroups(MTL::Size(tiles, splits, row_groups),
                            MTL::Size(32, 8, 1));
}

bool use_kquant_matrix_nax_ext(const Operands &o, int M, int N, int K) {
  if (!o.tiled || !kernels::is_matrix_nax_ext_mode(o.mode) ||
      !kquant_matrix_nax_ext_device_ready(o.d)) {
    return false;
  }
  if (o.x.dtype() != bfloat16 || o.out.dtype() != bfloat16 || M < 1 ||
      M > kernels::kM8NaxMaxRows || N % kernels::kM8TileCols != 0 ||
      K % 256 != 0 || o.out.size() != size_t(M) * N) {
    return false;
  }
  const int64_t bias_align = (o.mode == Mode::Q5K) ? 4 : 2;
  return o.x.offset() % 8 == 0 && o.scales.offset() % 2 == 0 &&
         o.biases.offset() % bias_align == 0;
}

// Dispatch zero-staging 8-SG MatmulLaneQuads (M = 3..32) or column (M = 1..2)
// BF16 kernel for `q5k@t64`, `q6k@t64`, and `iq3s@t64` (with optional fused
// `UpWithGate` SwiGLU store epilogue for `iq3s@t64`).
void kquant_matrix_nax_ext(const Operands &o, int M, int N, int K,
                           const array *aux_swiglu = nullptr) {
  const bool has_swiglu = (aux_swiglu != nullptr);
  auto &enc = metal::get_command_encoder(o.s);
  array w = ensure_aligned16_matrix(o.w, o.s);
  array scales = ensure_aligned16_matrix(o.scales, o.s);
  array biases = ensure_aligned16_matrix(o.biases, o.s);
  const int tiles = N / 32;

  if (M == 1 || M == 2) {
    array x = ensure_aligned16_matrix(o.x, o.s);
    const int splits = q4k_matrix_splits(N, K, gpu_core_count(o.d));
    if (bridge_testing::counting) {
      if (has_swiglu) {
        bridge_testing::record("iq3s_matrix_nax_t64_swiglu");
      }
      bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
    }
    auto kernel = get_kernel(
        o.d,
        has_swiglu ? "iq3s_matrix_nax_t64_col_swiglu"
                   : "qmm_matrix_nax_t64_col",
        has_swiglu ? kernels::iq3s_col_swiglu_t64(M)
                   : kernels::kquant_col_ext_t64(o.mode, M),
        M, N, K);
    array partials = o.out;
    array counters = o.out;
    if (splits > 1) {
      partials = array({splits * M * N}, float32, nullptr, {});
      partials.set_data(allocator::malloc(partials.nbytes()));
      enc.add_temporary(partials);
      counters = m8_nax_counters(o.s, tiles);
    }
    const uint32_t uK = static_cast<uint32_t>(K);
    const uint32_t uN = static_cast<uint32_t>(N);
    const uint32_t uSplits = static_cast<uint32_t>(splits);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w, scales, biases);
    enc.set_input_array(x, 3);
    enc.set_output_array(o.out, 4);
    enc.set_output_array(partials, 5);
    enc.set_output_array(counters, 6);
    enc.set_bytes(uK, 7);
    enc.set_bytes(uN, 8);
    enc.set_bytes(uSplits, 9);
    if (has_swiglu) {
      enc.set_input_array(*aux_swiglu, 10);
    }
    enc.dispatch_threadgroups(MTL::Size(tiles, splits, 1), MTL::Size(32, 8, 1));
    return;
  }

  const int height = kernels::m8_nax_rows(M);
  const int row_groups = (M + height - 1) / height;
  const int splits =
      (row_groups == 1) ? q4k_matrix_splits(N, K, gpu_core_count(o.d)) : 1;
  if (bridge_testing::counting) {
    bridge_testing::record("qmm_matrix_nax_t64");
    if (has_swiglu) {
      bridge_testing::record("iq3s_matrix_nax_t64_swiglu");
    }
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(
      o.d,
      has_swiglu ? "iq3s_matrix_nax_t64_swiglu_mat"
                 : kernels::qmm_m8_nax_family(true, height),
      has_swiglu ? kernels::iq3s_matrix_nax_swiglu_t64(height)
                 : kernels::kquant_matrix_nax_ext_t64(o.mode, height),
      M, N, K);
  array x = (o.x.offset() % 8 != 0) ? ensure_aligned16_matrix(o.x, o.s) : o.x;
  array partials = o.out;
  array counters = o.out;
  if (splits > 1) {
    partials = array({splits * M * N}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(o.s, tiles * row_groups);
  }
  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uN = static_cast<uint32_t>(N);
  const uint32_t uSplits = static_cast<uint32_t>(splits);
  const uint32_t uM = static_cast<uint32_t>(M);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(o.out, 4);
  enc.set_output_array(partials, 5);
  enc.set_output_array(counters, 6);
  enc.set_bytes(uK, 7);
  enc.set_bytes(uN, 8);
  enc.set_bytes(uSplits, 9);
  enc.set_bytes(uM, 10);
  if (has_swiglu) {
    enc.set_input_array(*aux_swiglu, 11);
  }
  enc.dispatch_threadgroups(MTL::Size(tiles, splits, row_groups),
                            MTL::Size(32, 8, 1));
}

// A K-quant Tiled64 (N, K) whose M = 8 call takes qmm_m8_nax (or Apple10+
// 8-SG matrix_nax for Q4_K / Q5_K / Q6_K / IQ3_S): not the M = 8 register
// output route, and 8 under the GEMM's row limit (or unconditionally on
// Apple10+ matrix_nax).
bool m8_tier_is_the_eight_row_route(Mode mode, int N, int K, metal::Device &d) {
  if (kernels::is_matrix_nax_ext_mode(mode) &&
      kquant_matrix_nax_ext_device_ready(d) && N % kernels::kM8TileCols == 0 &&
      K % 256 == 0) {
    return true;
  }
  if (mode == Mode::Q4K && q4k_matrix_nax_device_ready(d) &&
      N % kernels::kM8TileCols == 0 && K % 256 == 0 &&
      !(N == 2048 && K == 4096)) {
    return true;
  }
  return metal::is_nax_available() && !is_affine(mode) &&
         N % kernels::kM8TileCols == 0 && K % 32 == 0 &&
         !(mode == Mode::Q4K && N == 2048 && K == 4096) &&
         8 < qmv_vector_limit(K, N, true, d);
}

// The lane tier: M of 16, 24 or 32 on the 16/32-row tile. A K-quant mode's
// split count does not depend on the row tier (qmm_m8_nax_splits), so each
// 8-row block of x is summed in the M = 8 call's order.
bool lane_tier_fits(const Operands &o, int M, int N, int K) {
  const bool uniform_q4k = is_q4k_uniform(o.mode, Layout::Tiled64, o.biases);
  const bool eight_row_route = uniform_q4k
      ? (q4k_matrix_nax_device_ready(o.d) && N % kernels::kM8TileCols == 0 &&
         K % 256 == 0)
      : m8_tier_is_the_eight_row_route(o.mode, N, K, o.d);
  return (M == 16 || M == 24 || M == 32) && o.tiled && eight_row_route &&
         o.x.dtype() == kernels::kSg8Type && o.out.dtype() == kernels::kSg8Type &&
         o.out.size() == size_t(M) * N;
}

// Rows [8 * lane, 8 * lane + 8) of a row-contiguous [M, cols] array: the
// view an 8-row call on that lane reads or writes.
array lane_rows(const array &a, int lane, int cols) {
  array view({8, cols}, a.dtype(), nullptr, {});
  auto flags = a.flags();
  flags.contiguous = true;
  flags.row_contiguous = true;
  flags.col_contiguous = cols == 1;
  view.copy_shared_buffer(a, Strides{int64_t(cols), 1}, flags,
                          size_t(8) * cols, int64_t(lane) * 8 * cols);
  return view;
}

// The Tiled64 route of x @ w.T without the lane tier.
void tiled_route(const Operands &o, int M, int N, int K) {
  // Explicit opt-in to the 2-SG register MMA experiment for A4G64; otherwise
  // Apple10+ zero-staging 8-SG MatmulLaneQuads serves A4G64 M = 1..32 directly.
  if (o.mode == Mode::A4G64 && M == 8 && N >= 2048 && N % 32 == 0 && K <= 8192 &&
      o.d.get_architecture_gen() >= 17 && o.x.dtype() == bfloat16 &&
      o.x.offset() % 8 == 0 && o.scales.offset() % 8 == 0 && o.biases.offset() % 8 == 0) {
    const char* experiment = std::getenv("MLX_KQUANT_REGISTER_AFFINE");
    if (experiment && std::string_view(experiment) == "1") {
      qmv_sg8(o, N, K);
      return;
    }
  }
  if (use_a4g64_matrix_nax(o, M, N, K)) {
    a4g64_matrix_nax(o, M, N, K);
    return;
  }
  if (o.mode == Mode::A4G64 && M == 8 && N >= 2048 && N % 32 == 0 && K <= 8192 &&
      o.d.get_architecture_gen() >= 17 && o.x.dtype() == bfloat16 &&
      o.x.offset() % 8 == 0 && o.scales.offset() % 8 == 0 && o.biases.offset() % 8 == 0) {
    const char* experiment = std::getenv("MLX_KQUANT_REGISTER_AFFINE");
    const bool measured_shape =
        (K == 2048 && (N == 6144 || N == 12288)) ||
        (N == 2048 && (K == 6144 || K == 4096));
    if (!experiment && measured_shape) {
      qmv_sg8(o, N, K);
      return;
    }
  }
  // Keep this default limited to the measured target output projection.
  // The Rust prepared-SG8 eligibility uses the same unset/1/0 policy.
  if (o.mode == Mode::Q4K && !is_q4k_uniform(o.mode, Layout::Tiled64, o.biases) &&
      M == 8 && N == 2048 && K == 4096 && use_qmv_sg8(o, M, N)) {
    const char* experiment = std::getenv("MLX_KQUANT_REGISTER_OUTPUT");
    if (!experiment || std::string_view(experiment) == "1") {
      qmv_sg8(o, N, K);
      return;
    }
  }
  // Apple10+ zero-staging MatmulLaneQuads decode tile for Q4_K (`M = 1..32`,
  // all N), uniform-subblock compacted Q4_KU (all M and floating dtypes), and
  // extended Q5_K / Q6_K / IQ3_S (`M = 1..32`, BF16).
  if (use_q4k_matrix_nax(o, M, N, K)) {
    q4k_matrix_nax(o, M, N, K);
    return;
  }
  if (use_kquant_matrix_nax_ext(o, M, N, K)) {
    kquant_matrix_nax_ext(o, M, N, K);
    return;
  }
  if (is_q4k_uniform(o.mode, Layout::Tiled64, o.biases)) {
    throw std::runtime_error(
        "[quantized_matmul] Uniform q4k@t64 requires Apple10+ Metal 4 NAX "
        "kernels.");
  }
  // The tensor-op tiers cover M = 8..32 ahead of the GEMM: at these
  // heights the GEMM's 64-row tiles stream the weights at 190-210 GB/s
  // where the tiers hold 450 (M5 Max, Qwen3.8 shapes).
  // The affine tiers go ahead of the GEMM; a K-quant mode keeps the
  // GEMM ahead of its 8-row tier, as it shipped.
  const bool tier = use_qmm_m8_nax(o, M, N, K);
  // Plain tiled Q6_K and Q4_K take the m8/m16/m32 NAX row tiers ahead of
  // qmm_splitk on large vocabulary projections (N >= 65536, e.g. Qwen4 Q6_K
  // 248320x2048 and Muse-Glimmer-1.5 Q4_K 202048x6656) where 64-row GEMM tiles
  // underfill at M = 4..32 and no fused MLP store epilogue applies; smaller
  // projections (e.g. dense MLPs) keep qmm_splitk ahead for M >= qmv_vector_limit
  // so store epilogues match plain linear bit-for-bit.
  if (tier &&
      (is_affine(o.mode) ||
       ((o.mode == Mode::Q6K || o.mode == Mode::Q4K) && N >= 65536))) {
    qmm_m8_nax(o, M, N, K);
    return;
  }
  if (M >= qmv_vector_limit(K, N, true, o.d)) {
    qmm_splitk(o, M, N, K);
    return;
  }
  if (tier) {
    qmm_m8_nax(o, M, N, K);
    return;
  }
  if (M == 1) {
    qmv_t64(o, M, N, K);
    return;
  }
  qmv_wide(o, M, N, K);
}

// One lane-tier dispatch when every lane's own 8-row call takes the 8-row
// tier; otherwise each lane runs its own 8-row route (a lane at a byte
// offset not divisible by 8 takes qmv_wide alone, and the tier's bits differ).
void lane_tiers_matmul(const Operands &o, int M, int N, int K) {
  if (is_q4k_uniform(o.mode, Layout::Tiled64, o.biases)) {
    if (q4k_matrix_nax_device_ready(o.d) && N % kernels::kM8TileCols == 0 &&
        K % 256 == 0) {
      q4k_matrix_nax(o, M, N, K);
      return;
    }
    throw std::runtime_error(
        "[quantized_matmul] Uniform q4k@t64 requires Apple10+ Metal 4 NAX "
        "kernels.");
  }
  const int lanes = M / 8;
  std::vector<array> xs, outs;
  xs.reserve(lanes);
  outs.reserve(lanes);
  const bool try_q4k_mat =
      o.mode == Mode::Q4K && !(N == 2048 && K == 4096) &&
      q4k_matrix_nax_device_ready(o.d);
  const bool try_ext_mat = kernels::is_matrix_nax_ext_mode(o.mode) &&
                           kquant_matrix_nax_ext_device_ready(o.d);
  bool mat_q4k = try_q4k_mat;
  bool mat_ext = try_ext_mat;
  bool tier = true;
  for (int lane = 0; lane < lanes; ++lane) {
    xs.push_back(lane_rows(o.x, lane, K));
    outs.push_back(lane_rows(o.out, lane, N));
    Operands lo{xs.back(), o.w, o.scales, o.biases, outs.back(), o.group_size,
                o.bits,    o.mode, o.d, o.s, o.tiled};
    if (mat_q4k) {
      mat_q4k = use_q4k_matrix_nax(lo, 8, N, K);
    }
    if (mat_ext) {
      mat_ext = use_kquant_matrix_nax_ext(lo, 8, N, K);
    }
    tier = tier && use_qmm_m8_nax(lo, 8, N, K);
  }
  if (mat_q4k) {
    q4k_matrix_nax(o, M, N, K);
    return;
  }
  if (mat_ext) {
    kquant_matrix_nax_ext(o, M, N, K);
    return;
  }
  if (tier) {
    qmm_m8_nax(o, M, N, K, true);
    return;
  }
  for (int lane = 0; lane < lanes; ++lane) {
    Operands lo{xs[lane], o.w, o.scales, o.biases, outs[lane], o.group_size,
                o.bits,   o.mode, o.d, o.s, o.tiled};
    tiled_route(lo, 8, N, K);
  }
}

} // namespace

int tiled_projection_splits(int N, int K) {
  auto& d = metal::device(Device::gpu);
  return qmm_m8_nax_splits(Mode::Q4K, N, K, gpu_core_count(d), 8, 4);
}

int kquant_tiled_splits(int N, int K, int cores) {
  return qmm_m8_nax_splits(Mode::Q4K, N, K, cores, 8, 4);
}

bool tiled_projection_spread(const Stream& s) {
  return staged_decode_spread(metal::device(s.device));
}

array tiled_projection_counters(const Stream& s, int tiles) {
  return m8_nax_counters(s, tiles);
}

int tiled_qmv_vector_limit(int K, int N) {
  if (!is_available(Device::gpu)) {
    return 0;
  }
  return qmv_vector_limit(K, N, true, metal::device(Device::gpu));
}

bool lane_tier_available(Mode mode, int N, int K) {
  return is_available(Device::gpu) &&
         m8_tier_is_the_eight_row_route(mode, N, K, metal::device(Device::gpu));
}

bool tiled_tensor_op_tier(int M, int N, int K, int bits, bool affine) {
  if (!is_available(Device::gpu) || !metal::is_nax_available() || M < 8 ||
      M > kernels::kM8NaxMaxRows || N % kernels::kM8TileCols != 0 ||
      K % 32 != 0) {
    return false;
  }
  return m8_nax_grid_reaches_target(affine ? Mode::A4G64 : Mode::Q4K, M, N, K,
                                    bits, metal::device(Device::gpu));
}

// Internal prepared-input consumer. The producer retains ordinary x for
// shape/provenance; only its already rounded SG8 operands are read by the GPU.
void prepared_sg8_matmul_eval(const std::vector<array>& inputs, array& out,
                              const Stream& s) {
  if (inputs.size() != 6) throw std::invalid_argument("prepared SG8 input count");
  auto& d = metal::device(s.device);
  const int K = inputs[0].shape(-1), N = inputs[1].shape(0);
  auto& enc = metal::get_command_encoder(s);
  auto a = metal_helpers::ensure_aligned_contiguous(inputs, s, enc);
  out.set_data(allocator::malloc(out.nbytes()));
  Operands o{a[0], a[1], a[2], a[3], out, 32, 4, Mode::Q4K, d, s, true};
  bridge_testing::record("qmv_sg8_t64_prepared");
  qmv_sg8_prepared(o, N, K, a[4], a[5]);
}

void KQuantMatmul::eval_gpu(const std::vector<array> &inputs, array &out) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  if (out.size() == 0) {
    out.set_data(allocator::malloc(out.nbytes()));
    return;
  }
  if (inputs[0].size() == 0 || inputs[0].shape(-1) <= 0) {
    array zero = array(0, out.dtype());
    fill_gpu(zero, out, s);
    metal::get_command_encoder(s).add_temporary(std::move(zero));
    return;
  }
  out.set_data(allocator::malloc(out.nbytes()));

  const bool tiled = layout_ == Layout::Tiled64;
  // The tiled kernels take x as one row-contiguous [M, K] (no batch strides).
  array x = tiled ? ensure_row_contiguous(inputs[0], s)
                  : ensure_row_contiguous_matrix(inputs[0], s);
  array w = ensure_row_contiguous_matrix(inputs[1], s);
  array scales = ensure_row_contiguous_matrix(inputs[2], s);
  array biases = ensure_row_contiguous_matrix(inputs[3], s);

  bool non_batched = w.ndim() == 2 && x.flags().row_contiguous;
  int K = x.shape(-1);
  int M = non_batched ? x.size() / K : x.shape(-2);
  int N = out.shape(-1);
  Operands o{x,     w,     scales, biases, out, group_size_,
             bits_, mode_, d,      s,      tiled};

  if (tiled) {
    // quantized_matmul() admits Tiled64 only as a 2-D transposed weight; the
    // routes below are the ported kernels, every other kernel reads the
    // row-major layout and must not be reached.
    if (!transpose_ || !non_batched) {
      throw std::runtime_error(
          "[quantized_matmul] The @t64 layout needs x @ w.T on a 2-D weight.");
    }
    if (lane_tiers_) {
      if (!lane_tier_fits(o, M, N, K)) {
        throw std::runtime_error(
            "[quantized_matmul] The lane tier needs 16, 24 or 32 bfloat16 rows "
            "of a K-quant whose 8-row call takes the tensor-op tier.");
      }
      lane_tiers_matmul(o, M, N, K);
      return;
    }
    tiled_route(o, M, N, K);
    return;
  }
  if (lane_tiers_) {
    throw std::runtime_error(
        "[quantized_matmul] The lane tier reads the @t64 layout only.");
  }
  if (is_affine(mode_)) {
    throw std::runtime_error(
        std::string("[quantized_matmul] The ") + mode_name(mode_) +
        " mode has Metal kernels for the " + std::string(kTiledSuffix) +
        " layout only; row-major affine weights take MLX's own route.");
  }

  if (M >= qmv_vector_limit(K, N, transpose_, d)) {
    int B = out.size() / M / N;
    if (transpose_ && B == 1) {
      qmm_splitk(o, M, N, K);
      return;
    }
    qmm(o, transpose_, M, N, K);
    return;
  }

  if (transpose_) {
    // MLX routes K of 64 or 128 to qmv_quad, which has no K-quant kernel;
    // only IQ4_NL (32-value blocks) can reach those K, and qmv covers it.
    if (use_qmm_m8_nax(o, M, N, K)) {
      qmm_m8_nax(o, M, N, K);
      return;
    }
    if (use_qmv_sg8(o, M, N)) {
      qmv_sg8(o, N, K);
      return;
    }
    if (M >= 2 && use_qmv_wide(d)) {
      qmv_wide(o, M, N, K);
      return;
    }
    qmv(o, M, N, K);
    return;
  }

  if (K < 1024) {
    qvm(o, M, N, K);
    return;
  }
  qvm_split_k(o, M, N, K);
}

// Mirrors the Tiled64 branch of KQuantMatmul::eval_gpu for a bfloat16 x of a
// K-quant mode: true only where it reaches qmm_nax (qmm_splitk with one
// partition, then qmm on the tensor op). The Q4_K output shape that may take
// qmv_sg8 is refused whatever the environment says.
bool store_epilogue_route(Mode mode, int M, int N, int K) {
  if (!is_available(Device::gpu) || !metal::is_nax_available() ||
      !kernels::epilogue_mode(mode) || M < 1 || N % kernels::kNaxTile.bn != 0 ||
      K % kernels::kNaxTile.bk != 0) {
    return false;
  }
  if (mode == Mode::Q4K && M == 8 && N == 2048 && K == 4096) {
    return false;
  }
  auto &d = metal::device(Device::gpu);
  // Mirror KQuantMatmul::eval_gpu above: Apple10+ non-uniform Tiled64 Q4_K
  // routes M = 1..32 (M = 1..2 when col kernels present, M = 3..32 always,
  // all N) to the zero-staging MatmulLaneQuads kernel ahead of qmm_splitk, so
  // decline the BF16 GEMM store epilogue there.
  if (mode == Mode::Q4K && M >= 1 && M <= kernels::kM8NaxMaxRows &&
      N % kernels::kM8TileCols == 0 && K % 256 == 0 &&
      q4k_matrix_nax_device_ready(d) &&
      (M >= 3 || q4k_matrix_col_device_ready(d))) {
    return false;
  }
  // Mirror KQuantMatmul::eval_gpu above: Apple10+ Tiled64 Q5_K/Q6_K/IQ3_S
  // routes M = 1..32 (all N) to the zero-staging MatmulLaneQuads / col kernel
  // ahead of qmm_splitk, so decline the BF16 GEMM store epilogue there.
  if (kernels::is_matrix_nax_ext_mode(mode) && M >= 1 &&
      M <= kernels::kM8NaxMaxRows && N % kernels::kM8TileCols == 0 &&
      K % 256 == 0 && kquant_matrix_nax_ext_device_ready(d)) {
    return false;
  }
  // Mirror KQuantMatmul::eval_gpu above: large-vocab tiled Q6_K/Q4_K
  // (N >= 65536) routes M = 4..32 to the m8/m16/m32 NAX row tier ahead of
  // qmm_splitk (FP16 weight staging vs GEMM's BF16 staging), so decline the
  // GEMM store epilogue on those exact shapes to preserve bitwise parity with
  // plain linear.
  if ((mode == Mode::Q6K || mode == Mode::Q4K) && M >= 4 &&
      M <= kernels::kM8NaxMaxRows && N >= 65536 &&
      N % kernels::kM8TileCols == 0 && K % 32 == 0 &&
      m8_nax_grid_reaches_target(mode, M, N, K, default_bits(mode), d)) {
    return false;
  }
  return M >= qmv_vector_limit(K, N, true, d) &&
         splitk_count(mode, default_group_size(mode), M, N, K, true,
                      bfloat16) <= 1;
}

std::optional<array> quantized_matmul_epilogue(
    const array &x, const array &w, const array &scales, const array &biases,
    const array &aux, Mode mode, StoreEpilogue epilogue) {
  if (detail::in_grad_tracing() || !(default_device() == Device::gpu) ||
      x.dtype() != bfloat16 || aux.dtype() != bfloat16 || w.ndim() != 2 ||
      x.ndim() < 1) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  if (K <= 0 || x.size() % K != 0) {
    return std::nullopt;
  }
  const int M = x.size() / K;
  const int N = w.shape(0);
  const bool q4k_u = is_q4k_uniform(mode, Layout::Tiled64, biases);
  if (q4k_u) {
    if (epilogue != StoreEpilogue::Swiglu || M < 1 || N <= 0 ||
        N % kernels::kM8TileCols != 0 || K % 256 != 0 ||
        !q4k_matrix_swiglu_device_ready(metal::device(Device::gpu))) {
      return std::nullopt;
    }
    array plain = quantized_matmul(x, w, scales, biases, true, std::nullopt,
                                   std::nullopt, mode, {}, Layout::Tiled64);
    if (aux.shape() != plain.shape()) {
      return std::nullopt;
    }
    std::vector<array> inputs = plain.inputs();
    inputs.push_back(aux);
    return array(plain.shape(), bfloat16,
                 std::make_shared<KQuantMatmulEpilogue>(
                     plain.primitive().stream(), default_group_size(mode),
                     default_bits(mode), mode, epilogue),
                 std::move(inputs));
  }
  if (use_matrix_nax_swiglu_non_uniform(mode, epilogue, M, N, K,
                                        metal::device(Device::gpu))) {
    const int64_t bias_align = (mode == Mode::Q4K) ? 4 : 2;
    const bool offsets_ok =
        (!x.flags().row_contiguous || x.offset() % 8 == 0) &&
        (!scales.flags().row_contiguous || scales.offset() % 2 == 0) &&
        (!biases.flags().row_contiguous || biases.offset() % bias_align == 0);
    if (!offsets_ok) {
      return std::nullopt;
    }
    array plain = quantized_matmul(x, w, scales, biases, true, std::nullopt,
                                   std::nullopt, mode, {}, Layout::Tiled64);
    if (aux.shape() != plain.shape()) {
      return std::nullopt;
    }
    std::vector<array> inputs = plain.inputs();
    inputs.push_back(aux);
    return array(plain.shape(), bfloat16,
                 std::make_shared<KQuantMatmulEpilogue>(
                     plain.primitive().stream(), default_group_size(mode),
                     default_bits(mode), mode, epilogue),
                 std::move(inputs));
  }
  if (!store_epilogue_route(mode, M, N, K)) {
    return std::nullopt;
  }
  const bool is_1d_bias = (epilogue == StoreEpilogue::Bias ||
                           epilogue == StoreEpilogue::BiasGeluApprox);
  if (is_1d_bias) {
    auto &d = metal::device(Device::gpu);
    const auto caps = kquant_prefill_caps(d);
    if (M < 65 || !kernels::bias_epilogue_mode(mode) || !caps.has_p128 ||
        !caps.has_p128_bias ||
        !p128_pipeline_ready(
            d, kernels::qmm_t_nax_t64_p128_epilogue(mode, epilogue))) {
      return std::nullopt;
    }
    if (aux.ndim() != 1 || aux.shape(0) != N) {
      return std::nullopt;
    }
  }
  // The plain op validates the operands and gives the output's shape.
  array plain = quantized_matmul(x, w, scales, biases, true, std::nullopt,
                                 std::nullopt, mode, {}, Layout::Tiled64);
  if (!is_1d_bias && aux.shape() != plain.shape()) {
    return std::nullopt;
  }
  std::vector<array> inputs = plain.inputs();
  inputs.push_back(aux);
  return array(plain.shape(), bfloat16,
               std::make_shared<KQuantMatmulEpilogue>(
                   plain.primitive().stream(), default_group_size(mode),
                   default_bits(mode), mode, epilogue),
               std::move(inputs));
}

void KQuantMatmulEpilogue::eval_gpu(const std::vector<array> &inputs,
                                    array &out) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_row_contiguous(inputs[0], s);
  array w = ensure_row_contiguous_matrix(inputs[1], s);
  array scales = ensure_row_contiguous_matrix(inputs[2], s);
  array biases = ensure_row_contiguous_matrix(inputs[3], s);
  array aux = ensure_row_contiguous(inputs[4], s);
  const int K = x.shape(-1);
  const int M = x.size() / K;
  const int N = out.shape(-1);
  if (is_q4k_uniform(mode_, Layout::Tiled64, biases)) {
    if (epilogue_ != StoreEpilogue::Swiglu ||
        !q4k_matrix_swiglu_device_ready(d) ||
        N % kernels::kM8TileCols != 0 || K % 256 != 0) {
      throw std::runtime_error(
          "[quantized_matmul] Uniform q4k@t64 store epilogue supports SwiGLU "
          "on Apple10+ Metal 4 NAX only.");
    }
    Operands o{x, w, scales, biases, out, group_size_,
               bits_, mode_, d, s, true};
    q4k_matrix_nax(o, M, N, K, &aux);
    return;
  }
  if (use_matrix_nax_swiglu_non_uniform(mode_, epilogue_, M, N, K, d)) {
    Operands o{x, w, scales, biases, out, group_size_,
               bits_, mode_, d, s, true};
    if (mode_ == Mode::Q4K) {
      q4k_matrix_nax(o, M, N, K, &aux);
    } else {
      kquant_matrix_nax_ext(o, M, N, K, &aux);
    }
    return;
  }
  const bool is_1d_bias = (epilogue_ == StoreEpilogue::Bias ||
                           epilogue_ == StoreEpilogue::BiasGeluApprox);
  if (!store_epilogue_route(mode_, M, N, K)) {
    throw std::runtime_error(
        "[quantized_matmul] The K-quant store epilogue left the tensor-op GEMM.");
  }
  constexpr auto tile = kernels::kNaxTile;
  const bool prefill_128 = M >= 65 && metallib_has_kquant_prefill128(d);
  if (is_1d_bias &&
      (!prefill_128 || !kernels::bias_epilogue_mode(mode_) ||
       !kquant_prefill_caps(d).has_p128_bias)) {
    throw std::runtime_error(
        "[quantized_matmul] The K-quant 1D bias/GELU store epilogue requires M >= 65 p128 prefill.");
  }
  MTL::Size group_dims =
      prefill_128 ? MTL::Size(128, 1, 1) : MTL::Size(32, tile.wn, tile.wm);
  MTL::Size grid_dims = prefill_128
      ? p128_grid_dims(M, N)
      : MTL::Size(N / tile.bn, (M + tile.bm - 1) / tile.bm, 1);
  std::string_view family = "qmm_t_nax_t64_swiglu";
  switch (epilogue_) {
  case StoreEpilogue::Residual:
    family = "qmm_t_nax_t64_res";
    break;
  case StoreEpilogue::Swiglu:
    family = "qmm_t_nax_t64_swiglu";
    break;
  case StoreEpilogue::Bias:
    family = "qmm_t_nax_t64_bias";
    break;
  case StoreEpilogue::BiasGeluApprox:
    family = "qmm_t_nax_t64_bias_gelu";
    break;
  }
  std::string kname = prefill_128
      ? kernels::qmm_t_nax_t64_p128_epilogue(mode_, epilogue_)
      : kernels::qmm_t_nax_t64_epilogue(mode_, epilogue_);
  auto kernel = get_kernel(d, family, kname, M, N, K);
  if (prefill_128) {
    w = ensure_aligned16_matrix(w, s);
    scales = ensure_aligned16_matrix(scales, s);
    biases = ensure_aligned16_matrix(biases, s);
    if (is_1d_bias) {
      aux = ensure_aligned16_matrix(aux, s);
    }
  }
  auto &enc = metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  if (is_1d_bias) {
    enc.set_input_array_with_budget(aux, 8, 0);
  } else {
    enc.set_input_array(aux, 8);
  }
  enc.dispatch_threadgroups(grid_dims, group_dims);
}

namespace {

bool validate_p128_lora_i8out_operands(
    const array &x, const array &w, const array &scales, const array &biases,
    const std::optional<array> &bias, const std::optional<array> &lora_h,
    const std::optional<array> &lora_up, Mode mode, int &out_M, int &out_N,
    int &out_K) {
  if (!kernels::lora_i8out_mode(mode)) {
    return false;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 2 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2 ||
      scales.dtype() != scales_dtype(mode) || scales.ndim() != 2 ||
      biases.dtype() != biases_dtype(mode) || biases.ndim() != 2) {
    return false;
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0) {
    return false;
  }
  if (x.size() % static_cast<size_t>(K) != 0) {
    return false;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 18 || M64 > std::numeric_limits<int>::max() - 127) {
    return false;
  }
  const int bits = default_bits(mode);
  const int gs = default_group_size(mode);
  const int sr = super_ratio(mode);
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  const int64_t expected_scale_cols =
      (static_cast<int64_t>(K) / gs) * scale_bytes_per_group(mode);
  const int64_t expected_bias_cols =
      (static_cast<int64_t>(K) / (static_cast<int64_t>(gs) * sr)) *
      bias_entries_per_super_block(mode);
  if (static_cast<int64_t>(w.shape(1)) != expected_w_cols ||
      scales.shape(0) != N || biases.shape(0) != N ||
      static_cast<int64_t>(scales.shape(1)) != expected_scale_cols ||
      static_cast<int64_t>(biases.shape(1)) != expected_bias_cols) {
    return false;
  }
  if (bias.has_value()) {
    if (bias->dtype() != bfloat16 || bias->ndim() != 1 ||
        bias->shape(0) != N) {
      return false;
    }
  }
  if (lora_h.has_value() != lora_up.has_value()) {
    return false;
  }
  if (lora_h.has_value()) {
    if (lora_h->dtype() != bfloat16 || lora_up->dtype() != bfloat16 ||
        lora_h->ndim() < 2 || lora_up->ndim() != 2) {
      return false;
    }
    const int64_t R = lora_h->shape(-1);
    if (R < 16 || R > std::numeric_limits<int32_t>::max()) {
      return false;
    }
    if (lora_h->size() !=
            static_cast<size_t>(M64) * static_cast<size_t>(R) ||
        lora_up->shape(0) != N || lora_up->shape(1) != R) {
      return false;
    }
  }
  out_M = static_cast<int>(M64);
  out_N = N;
  out_K = K;
  return true;
}

} // namespace

std::optional<array> quantized_matmul_lora_epilogue(
    const array &x, const array &w, const array &scales, const array &biases,
    const std::optional<array> &bias, const array &lora_h, const array &lora_up,
    Mode mode, bool apply_gelu, StreamOrDevice s) {
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu) || !metal::is_nax_available()) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!kquant_prefill_caps(d).has_p128_lora) {
    return std::nullopt;
  }
  int M = 0, N = 0, K = 0;
  if (!validate_p128_lora_i8out_operands(x, w, scales, biases, bias, lora_h,
                                         lora_up, mode, M, N, K)) {
    return std::nullopt;
  }
  if (!p128_pipeline_ready(
          d, kernels::qmm_t_nax_t64_p128_lora(mode, apply_gelu))) {
    return std::nullopt;
  }
  (void)M;
  (void)K;
  Shape out_shape = x.shape();
  out_shape.back() = N;
  std::vector<array> inputs = {x, w, scales, biases, lora_h, lora_up};
  if (bias.has_value()) {
    inputs.push_back(*bias);
  }
  return array(std::move(out_shape), bfloat16,
               std::make_shared<KQuantMatmulLoraEpilogue>(
                   st, default_group_size(mode), default_bits(mode), mode,
                   bias.has_value(), apply_gelu),
               std::move(inputs));
}

void KQuantMatmulLoraEpilogue::eval_gpu(const std::vector<array> &inputs,
                                        array &out) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  auto &enc = metal::get_command_encoder(s);

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[1], s), s);
  array scales =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[2], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);
  const int K = x.shape(-1);
  const int M = static_cast<int>(x.size() / K);
  const int N = out.shape(-1);
  const uint32_t R = static_cast<uint32_t>(inputs[4].shape(-1));

  std::optional<array> h_copy;
  uint32_t h_stride = R;
  const array &lora_h = ensure_lora_h_row_strided_ref(
      inputs[4], static_cast<size_t>(M), static_cast<size_t>(R),
      /*align_bytes=*/16u, h_copy, s, enc, h_stride);
  array lora_up =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[5], s), s);
  std::optional<array> bias;
  if (has_bias_) {
    bias = ensure_aligned16_matrix(ensure_row_contiguous(inputs[6], s), s);
  }

  out.set_data(allocator::malloc(out.nbytes()));

  std::string_view family =
      apply_gelu_ ? "qmm_t_nax_t64_p128_lora_bias_gelu"
                  : "qmm_t_nax_t64_p128_lora_bias";
  auto kernel = get_kernel(
      d, family, kernels::qmm_t_nax_t64_p128_lora(mode_, apply_gelu_), M, N, K);

  const KQPrefillLoraParams lp{R, h_stride, 0u, has_bias_ ? 1u : 0u};

  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(out, 4);
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  enc.set_input_array_with_budget(has_bias_ ? *bias : lora_up, 8, 0);
  enc.set_input_array(lora_h, 9);
  enc.set_input_array_with_budget(lora_up, 10, 0);
  enc.set_bytes(lp, 11);
  enc.dispatch_threadgroups(p128_grid_dims(M, N), MTL::Size(128, 1, 1));
}

std::optional<std::tuple<std::optional<array>, array, array>>
quantized_matmul_gelu_i8out(
    const array &x, const array &w, const array &scales, const array &biases,
    const std::optional<array> &bias, const std::optional<array> &lora_h,
    const std::optional<array> &lora_up, Mode mode, bool emit_bf16,
    StreamOrDevice s) {
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu) || !metal::is_nax_available()) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!kquant_prefill_caps(d).has_p128_i8out) {
    return std::nullopt;
  }
  int M = 0, N = 0, K = 0;
  if (!validate_p128_lora_i8out_operands(x, w, scales, biases, bias, lora_h,
                                         lora_up, mode, M, N, K)) {
    return std::nullopt;
  }
  if (!p128_pipeline_ready(
          d, kernels::qmm_t_nax_t64_p128_i8out(mode, lora_h.has_value()))) {
    return std::nullopt;
  }
  (void)K;
  const int M_pad = ((M + 31) / 32) * 32;
  const bool has_bias = bias.has_value();
  const bool has_lora = lora_h.has_value();
  std::vector<array> inputs = {x, w, scales, biases};
  if (has_bias) {
    inputs.push_back(*bias);
  }
  if (has_lora) {
    inputs.push_back(*lora_h);
    inputs.push_back(*lora_up);
  }
  auto prim = std::make_shared<KQuantMatmulGeluI8Out>(
      st, default_group_size(mode), default_bits(mode), mode, has_bias,
      has_lora, emit_bf16);
  if (emit_bf16) {
    Shape y_shape = x.shape();
    y_shape.back() = N;
    auto outputs = array::make_arrays(
        {std::move(y_shape), Shape{M_pad, N}, Shape{N / 64, M_pad}},
        {bfloat16, int8, float32}, std::move(prim), std::move(inputs));
    return std::make_tuple(std::optional<array>(std::move(outputs[0])),
                           std::move(outputs[1]), std::move(outputs[2]));
  }
  auto outputs = array::make_arrays(
      {Shape{M_pad, N}, Shape{N / 64, M_pad}}, {int8, float32}, std::move(prim),
      std::move(inputs));
  return std::make_tuple(std::optional<array>(std::nullopt),
                         std::move(outputs[0]), std::move(outputs[1]));
}

void KQuantMatmulGeluI8Out::eval_gpu(const std::vector<array> &inputs,
                                     std::vector<array> &outputs) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  auto &enc = metal::get_command_encoder(s);

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[1], s), s);
  array scales =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[2], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);
  const int K = x.shape(-1);
  const int M = static_cast<int>(x.size() / K);
  const int N = w.shape(0);
  const int M_pad = ((M + 31) / 32) * 32;

  size_t idx = 4;
  std::optional<array> bias;
  if (has_bias_) {
    bias = ensure_aligned16_matrix(ensure_row_contiguous(inputs[idx++], s), s);
  }
  std::optional<array> h_copy;
  const array *lora_h_ptr = nullptr;
  std::optional<array> lora_up;
  uint32_t R = 0u;
  uint32_t h_stride = 0u;
  if (has_lora_) {
    const array &raw_h = inputs[idx++];
    const array &raw_up = inputs[idx++];
    R = static_cast<uint32_t>(raw_h.shape(-1));
    h_stride = R;
    lora_h_ptr = &ensure_lora_h_row_strided_ref(
        raw_h, static_cast<size_t>(M), static_cast<size_t>(R),
        /*align_bytes=*/16u, h_copy, s, enc, h_stride);
    lora_up =
        ensure_aligned16_matrix(ensure_row_contiguous_matrix(raw_up, s), s);
  }

  array &out_xq = emit_bf16_ ? outputs[1] : outputs[0];
  array &out_x_sa = emit_bf16_ ? outputs[2] : outputs[1];
  if (emit_bf16_) {
    outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  }
  out_xq.set_data(allocator::malloc(out_xq.nbytes()));
  out_x_sa.set_data(allocator::malloc(out_x_sa.nbytes()));

  std::string_view family =
      has_lora_ ? "qmm_t_nax_t64_p128_lora_bias_gelu_i8out"
                : "qmm_t_nax_t64_p128_bias_gelu_i8out";
  auto kernel = get_kernel(
      d, family, kernels::qmm_t_nax_t64_p128_i8out(mode_, has_lora_), M, N, K);

  const uint32_t flags = (has_bias_ ? 1u : 0u) | (emit_bf16_ ? 2u : 0u);
  const KQPrefillLoraParams lp{
      R, h_stride, static_cast<uint32_t>(M_pad), flags};

  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  if (emit_bf16_) {
    enc.set_output_array(outputs[0], 4);
  } else {
    // emit_bf16 == 0: shader never writes buffer(4); bind out_xq as valid dummy
    // (registered as output once at slot 12 below).
    enc.set_input_array(out_xq, 4);
  }
  enc.set_bytes(K, 5);
  enc.set_bytes(N, 6);
  enc.set_bytes(M, 7);
  enc.set_input_array_with_budget(has_bias_ ? *bias : w, 8, 0);
  if (has_lora_) {
    enc.set_input_array(*lora_h_ptr, 9);
    enc.set_input_array_with_budget(*lora_up, 10, 0);
  }
  enc.set_bytes(lp, 11);
  enc.set_output_array(out_xq, 12);
  enc.set_output_array(out_x_sa, 13);
  enc.dispatch_threadgroups(p128_grid_dims(M, N), MTL::Size(128, 1, 1));
}

std::optional<std::tuple<array, array, array>>
quantize_prefill_int8(const array &x, StreamOrDevice s) {
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu) || !metal::is_nax_available()) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!metallib_has_kquant_prefill_int8(d)) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 2) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % 256 != 0 || x.size() == 0) {
    return std::nullopt;
  }
  const int64_t M = x.size() / K;
  if (M < 1 || M > std::numeric_limits<int>::max() - 31) {
    return std::nullopt;
  }
  const int M_pad = static_cast<int>(((M + 31) / 32) * 32);
  const int U_pad = (((K / 32) + 15) / 16) * 16;
  auto outputs = array::make_arrays(
      {Shape{M_pad, K}, Shape{K / 64, M_pad}, Shape{M_pad, U_pad}},
      {int8, float32, float32},
      std::make_shared<KQuantQuantizePrefillInt8>(st), {x});
  return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]),
                         std::move(outputs[2]));
}

void KQuantQuantizePrefillInt8::eval_gpu(const std::vector<array> &inputs,
                                         std::vector<array> &outputs) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
  outputs[2].set_data(allocator::malloc(outputs[2].nbytes()));

  const int K = x.shape(-1);
  const int M = static_cast<int>(x.size() / K);
  const int M_pad = outputs[0].shape(0);

  auto kernel = get_kernel(d, "kquant_quantize_prefill_int8",
                           "kquant_quantize_prefill_int8", M, M_pad, K);
  auto &enc = metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  enc.set_input_array(x, 0);
  enc.set_output_array(outputs[0], 1);
  enc.set_output_array(outputs[1], 2);
  enc.set_output_array(outputs[2], 3);
  enc.set_bytes(K, 4);
  enc.set_bytes(M, 5);
  enc.set_bytes(M_pad, 6);
  enc.dispatch_threadgroups(MTL::Size(K / 256, M_pad / 8, 1),
                            MTL::Size(32, 4, 1));
}

namespace {

bool validate_dual_matrix_side(const array &w, const array &scales,
                               const array &biases, Mode mode, int K,
                               int &out_N) {
  if (is_q4k_uniform(mode, Layout::Tiled64, biases)) {
    return false;
  }
  if (w.dtype() != uint32 || w.ndim() != 2 ||
      scales.dtype() != scales_dtype(mode) || scales.ndim() != 2 ||
      biases.dtype() != biases_dtype(mode) || biases.ndim() != 2) {
    return false;
  }
  const int N = w.shape(0);
  if (N <= 0 || N % kTileRows != 0) {
    return false;
  }
  const int bits = default_bits(mode);
  const int gs = default_group_size(mode);
  const int sr = super_ratio(mode);
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  const int64_t expected_scale_cols =
      (static_cast<int64_t>(K) / gs) * scale_bytes_per_group(mode);
  const int64_t expected_bias_cols =
      (static_cast<int64_t>(K) / (static_cast<int64_t>(gs) * sr)) *
      bias_entries_per_super_block(mode);
  if (static_cast<int64_t>(w.shape(1)) != expected_w_cols ||
      scales.shape(0) != N ||
      static_cast<int64_t>(scales.shape(1)) != expected_scale_cols ||
      biases.shape(0) != N ||
      static_cast<int64_t>(biases.shape(1)) != expected_bias_cols) {
    return false;
  }
  out_N = N;
  return true;
}

} // namespace

std::optional<array> quantized_matmul_dual_matrix(
    const array &x,
    const array &w_a, const array &scales_a, const array &biases_a, Mode mode_a,
    const array &w_b, const array &scales_b, const array &biases_b, Mode mode_b,
    StreamOrDevice s) {
  if (detail::in_grad_tracing() || detail::in_dynamic_tracing() ||
      !is_dual_matrix_pair(mode_a, mode_b)) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu)) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!kquant_dual_matrix_nax_device_ready(d)) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  if (K <= 0 || K % 256 != 0 || x.size() % static_cast<size_t>(K) != 0) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > kernels::kM8NaxMaxRows) {
    return std::nullopt;
  }
  int Na = 0;
  int Nb = 0;
  if (!validate_dual_matrix_side(w_a, scales_a, biases_a, mode_a, K, Na) ||
      !validate_dual_matrix_side(w_b, scales_b, biases_b, mode_b, K, Nb) ||
      Na > std::numeric_limits<int>::max() - Nb) {
    return std::nullopt;
  }
  Shape out_shape = x.shape();
  out_shape.back() = Na + Nb;
  return array(std::move(out_shape), bfloat16,
               std::make_shared<KQuantDualMatmulMatrix>(st, mode_a, mode_b),
               {x, w_a, scales_a, biases_a, w_b, scales_b, biases_b});
}

void KQuantDualMatmulMatrix::eval_gpu(const std::vector<array> &inputs,
                                      array &out) {
  if (inputs.size() != 7 || inputs[0].ndim() < 1 ||
      inputs[0].dtype() != bfloat16 || !is_dual_matrix_pair(mode_a_, mode_b_)) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Invalid operands on GPU dispatch.");
  }
  const int K = inputs[0].shape(-1);
  if (K <= 0 || K % 256 != 0 || inputs[0].size() == 0 ||
      inputs[0].size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Invalid activation shape on GPU dispatch.");
  }
  const int64_t M64 =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > kernels::kM8NaxMaxRows) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Row count out of supported range.");
  }
  int Na = 0;
  int Nb = 0;
  if (!validate_dual_matrix_side(inputs[1], inputs[2], inputs[3], mode_a_, K,
                                 Na) ||
      !validate_dual_matrix_side(inputs[4], inputs[5], inputs[6], mode_b_, K,
                                 Nb) ||
      Na > std::numeric_limits<int>::max() - Nb) {
    throw std::invalid_argument(
        "[kquant_dual_matrix_matmul] Invalid dual weight operands on GPU "
        "dispatch.");
  }

  auto &s = stream();
  auto &d = metal::device(s.device);
  auto &enc = metal::get_command_encoder(s);
  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w_a =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[1], s), s);
  array scales_a =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[2], s), s);
  array biases_a =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);
  array w_b =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[4], s), s);
  array scales_b =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[5], s), s);
  array biases_b =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[6], s), s);

  const int M = static_cast<int>(M64);
  const int N_total = Na + Nb;
  const int tiles_total = N_total / 32;
  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uNa = static_cast<uint32_t>(Na);
  const uint32_t uNb = static_cast<uint32_t>(Nb);

  if (M == 1 || M == 2) {
    const int splits = q4k_matrix_splits(N_total, K, gpu_core_count(d));
    if (bridge_testing::counting) {
      bridge_testing::record("qmm_dual_matrix_nax_t64_col");
      bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
    }
    auto kernel = get_kernel(d, "qmm_dual_matrix_nax_t64_col",
                             kernels::kquant_dual_col_t64(mode_a_, mode_b_, M),
                             M, N_total, K);
    array partials = out;
    array counters = out;
    if (splits > 1) {
      partials = array({splits * M * N_total}, float32, nullptr, {});
      partials.set_data(allocator::malloc(partials.nbytes()));
      enc.add_temporary(partials);
      counters = m8_nax_counters(s, tiles_total);
    }
    const uint32_t uSplits = static_cast<uint32_t>(splits);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w_a, scales_a, biases_a);
    enc.set_input_array_with_budget(w_b, 3, 0);
    enc.set_input_array_with_budget(scales_b, 4, 0);
    enc.set_input_array_with_budget(biases_b, 5, 0);
    enc.set_input_array(x, 6);
    enc.set_output_array(out, 7);
    enc.set_output_array(partials, 8);
    enc.set_output_array(counters, 9);
    enc.set_bytes(uK, 10);
    enc.set_bytes(uNa, 11);
    enc.set_bytes(uNb, 12);
    enc.set_bytes(uSplits, 13);
    enc.dispatch_threadgroups(MTL::Size(tiles_total, splits, 1),
                              MTL::Size(32, 8, 1));
    return;
  }

  const int height = kernels::m8_nax_rows(M);
  const int row_groups = (M + height - 1) / height;
  const int splits =
      (row_groups == 1) ? q4k_matrix_splits(N_total, K, gpu_core_count(d)) : 1;
  if (bridge_testing::counting) {
    bridge_testing::record("qmm_dual_matrix_nax_t64");
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(
      d, "qmm_dual_matrix_nax_t64",
      kernels::kquant_dual_matrix_nax_t64(mode_a_, mode_b_, height), M, N_total,
      K);
  array partials = out;
  array counters = out;
  if (splits > 1) {
    partials = array({splits * M * N_total}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(s, tiles_total * row_groups);
  }
  const uint32_t uSplits = static_cast<uint32_t>(splits);
  const uint32_t uM = static_cast<uint32_t>(M);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w_a, scales_a, biases_a);
  enc.set_input_array_with_budget(w_b, 3, 0);
  enc.set_input_array_with_budget(scales_b, 4, 0);
  enc.set_input_array_with_budget(biases_b, 5, 0);
  enc.set_input_array(x, 6);
  enc.set_output_array(out, 7);
  enc.set_output_array(partials, 8);
  enc.set_output_array(counters, 9);
  enc.set_bytes(uK, 10);
  enc.set_bytes(uNa, 11);
  enc.set_bytes(uNb, 12);
  enc.set_bytes(uSplits, 13);
  enc.set_bytes(uM, 14);
  enc.dispatch_threadgroups(MTL::Size(tiles_total, splits, row_groups),
                            MTL::Size(32, 8, 1));
}

bool q4k_matrix_nax_supported() {
  if (!is_available(Device::gpu)) {
    return false;
  }
  auto &d = metal::device(Device::gpu);
  const auto caps = kquant_prefill_caps(d);
  return q4k_matrix_nax_device_ready(d) && caps.has_int8_q4ku &&
         caps.has_q4k_matrix_swiglu;
}

bool matrix_nax_swiglu_supported(Mode mode) {
  if (!is_available(Device::gpu)) {
    return false;
  }
  auto &d = metal::device(Device::gpu);
  if (mode == Mode::Q4K) {
    return q4k_matrix_swiglu_general_device_ready(d);
  }
  if (mode == Mode::IQ3S) {
    return iq3s_matrix_swiglu_device_ready(d);
  }
  return false;
}

bool matrix_nax_swiglu_stacked_supported(Mode mode) {
  if (!is_available(Device::gpu) || !is_swiglu_stacked_mode(mode)) {
    return false;
  }
  return matrix_nax_swiglu_stacked_device_ready(metal::device(Device::gpu));
}

namespace {

bool validate_swiglu_stacked_operands(
    const array &x, const array &w, const array &scales, const array &biases,
    Mode mode, int &out_K, int &out_N_full, bool &out_uniform) {
  if (!is_swiglu_stacked_mode(mode)) {
    return false;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 1 || w.dtype() != uint32 ||
      w.ndim() != 2) {
    return false;
  }
  const int K = x.shape(-1);
  const int N_full = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N_full <= 0 ||
      N_full % (2 * kTileRows) != 0 ||
      x.size() % static_cast<size_t>(K) != 0) {
    return false;
  }
  const int bits = default_bits(mode);
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  if (static_cast<int64_t>(w.shape(1)) != expected_w_cols) {
    return false;
  }
  const bool uniform = is_q4k_uniform(mode, Layout::Tiled64, biases);
  if (uniform) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N_full &&
           scales.shape(1) == K / 16))) {
      return false;
    }
    if (biases.dtype() != float32 || biases.ndim() != 2 ||
        biases.shape(0) != N_full || biases.shape(1) != K / 128) {
      return false;
    }
  } else {
    const int gs = default_group_size(mode);
    const int sr = super_ratio(mode);
    if (scales.dtype() != scales_dtype(mode) || scales.ndim() != 2 ||
        scales.shape(0) != N_full || biases.dtype() != biases_dtype(mode) ||
        biases.ndim() != 2 || biases.shape(0) != N_full) {
      return false;
    }
    const int64_t expected_scale_cols =
        ((static_cast<int64_t>(K) / gs) * scale_bytes_per_group(mode)) /
        static_cast<int64_t>(scales.itemsize());
    const int64_t expected_bias_cols =
        (static_cast<int64_t>(K) / (static_cast<int64_t>(gs) * sr)) *
        bias_entries_per_super_block(mode);
    if (static_cast<int64_t>(scales.shape(1)) != expected_scale_cols ||
        static_cast<int64_t>(biases.shape(1)) != expected_bias_cols) {
      return false;
    }
  }
  out_K = K;
  out_N_full = N_full;
  out_uniform = uniform;
  return true;
}

bool maybe_odd_offset(const array &a, int64_t align) {
  const array *cur = &a;
  for (int depth = 0; depth < 8; ++depth) {
    if (cur->is_available()) {
      return cur->flags().row_contiguous && (cur->offset() % align != 0);
    }
    if (!cur->has_primitive() || cur->inputs().empty()) {
      return false;
    }
    const char *pname = cur->primitive().name();
    if (std::strcmp(pname, "BroadcastAxes") == 0 ||
        std::strcmp(pname, "Depends") == 0) {
      cur = &cur->inputs()[0];
      continue;
    }
    if (cur->inputs().size() != 1) {
      return false;
    }
    if (std::strcmp(pname, "Reshape") == 0 ||
        std::strcmp(pname, "Squeeze") == 0 ||
        std::strcmp(pname, "ExpandDims") == 0 ||
        std::strcmp(pname, "Flatten") == 0 ||
        std::strcmp(pname, "Unflatten") == 0 ||
        std::strcmp(pname, "StopGradient") == 0 ||
        std::strcmp(pname, "Broadcast") == 0 ||
        std::strcmp(pname, "Transpose") == 0 ||
        std::strcmp(pname, "Copy") == 0) {
      cur = &cur->inputs()[0];
      continue;
    }
    if (std::strcmp(pname, "Slice") == 0) {
      const auto &src = cur->inputs()[0];
      if (src.ndim() == cur->ndim() && cur->ndim() >= 2 &&
          src.shape(-1) == cur->shape(-1) &&
          (static_cast<int64_t>(src.shape(-1)) *
           static_cast<int64_t>(src.itemsize())) %
                  align ==
              0) {
        cur = &src;
        continue;
      }
      return true;
    }
    if (std::strcmp(pname, "AsStrided") == 0 ||
        std::strcmp(pname, "View") == 0 ||
        std::strcmp(pname, "Split") == 0) {
      return true;
    }
    return false;
  }
  return true;
}

static constexpr const char *kSwigluStackedFallbackSource =
#include "metal/common/swiglu_stacked.metal.inc"
    ;

struct SwigluStackedFallbackParams {
  uint64_t rows;
  uint32_t inter;
  uint32_t pad0;
};
static_assert(sizeof(SwigluStackedFallbackParams) == 16,
              "SwigluStackedFallbackParams ABI mismatch");

MTL::ComputePipelineState *try_get_swiglu_stacked_bf16_fallback_pipe(
    metal::Device &d) {
  try {
    MTL::Library *lib = d.get_library("mlx_node_swiglu_stacked_v1", [] {
      return std::string(kSwigluStackedFallbackSource);
    });
    return lib ? d.get_kernel("mlx_node_swiglu_stacked_vec8_bf16", lib)
               : nullptr;
  } catch (const std::exception &) {
    return nullptr;
  }
}

// Runs the exact `FusedSwigluStacked` vec8 BF16 shader directly on stream `s`
// (no dependency on `default_device()` or `default_stream(Device::gpu)`).
void dispatch_swiglu_stacked_bf16_fallback(metal::Device &d, const Stream &s,
                                           const array &combined, array &out,
                                           int M, int N_half) {
  MTL::ComputePipelineState *pipe =
      try_get_swiglu_stacked_bf16_fallback_pipe(d);
  if (!pipe) {
    throw std::runtime_error(
        "[kquant_matmul_swiglu_stacked] Fallback SwiGLU pipeline unavailable.");
  }
  const uint32_t inter = static_cast<uint32_t>(N_half);
  const uint32_t width = inter / 8u;
  const uint64_t rows = static_cast<uint64_t>(M);
  const uint32_t max_tg = std::min<uint32_t>(
      256u, static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup()) & ~31u);
  const uint32_t aligned_width = ((width + 31u) / 32u) * 32u;
  uint32_t tg_x = (rows == 1u)
      ? std::min<uint32_t>(max_tg, std::min<uint32_t>(64u, aligned_width))
      : std::min<uint32_t>(max_tg, aligned_width);
  if (tg_x < 32u) {
    tg_x = 32u;
  }
  const uint32_t tg_y = (rows > 1u && tg_x < max_tg)
      ? std::max<uint32_t>(
            1u,
            std::min<uint32_t>(
                static_cast<uint32_t>(std::min<uint64_t>(rows, 65535ull)),
                max_tg / tg_x))
      : 1u;
  const size_t grid_x = static_cast<size_t>((width + tg_x - 1u) / tg_x);
  const size_t grid_y = static_cast<size_t>(
      std::min<uint64_t>((rows + tg_y - 1u) / tg_y, 65535ull));

  const SwigluStackedFallbackParams params{rows, inter, 0u};
  out.set_data(allocator::malloc(out.nbytes()));
  auto &enc = metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(pipe);
  enc.set_input_array(combined, 0);
  enc.set_output_array(out, 1);
  enc.set_bytes(params, 2);
  enc.dispatch_threadgroups(MTL::Size(grid_x, grid_y, 1u),
                            MTL::Size(tg_x, tg_y, 1u));
}

bool swiglu_stacked_direct_eligible(Mode mode, bool uniform, int M, int N_full,
                                    int K, metal::Device &d) {
  if (!matrix_nax_swiglu_stacked_device_ready(d)) {
    return false;
  }
  if (mode == Mode::Q4K) {
    if (!q4k_matrix_nax_device_ready(d)) {
      return false;
    }
    if (!uniform && (M == 1 || M == 2) && !q4k_matrix_col_device_ready(d)) {
      return false;
    }
  } else if (mode == Mode::IQ3S) {
    if (!kquant_matrix_nax_ext_device_ready(d)) {
      return false;
    }
  } else if (mode == Mode::A4G64) {
    if (!a4g64_matrix_nax_device_ready(d)) {
      return false;
    }
  } else {
    return false;
  }
  if (!uniform && M > kernels::kM8NaxMaxRows) {
    return false;
  }
  // On M5 Max silicon, IQ3_S at M > 16 hits the register cliff on both 256T
  // and 512T stacked kernels (+35-45 us/layer), so keep M = 1..16 fused and
  // leave M = 17..32 on the faster unfused path (still 0-ULP lane-invariant).
  if (mode == Mode::IQ3S && M > 16) {
    return false;
  }
  // `m32_swiglu_stacked` compiles with `HasSplitK = false` so 32 FP32
  // accumulators stay spill-free on Apple10; require single-split K when
  // `17 <= M <= 32` (all real MLP shapes `N_half >= 1216` already split = 1).
  if (M > 16 && M <= 32 &&
      q4k_matrix_splits(N_full, K, gpu_core_count(d)) != 1) {
    return false;
  }
  if (!uniform) {
    if (mode == Mode::Q4K && M == 8 && N_full == 2048 && K == 4096) {
      return false;
    }
    if (mode == Mode::A4G64 && M == 8 && N_full >= 2048 && K <= 8192) {
      if (const char *experiment = std::getenv("MLX_KQUANT_REGISTER_AFFINE");
          experiment && std::string_view(experiment) == "1") {
        return false;
      }
    }
    if (mode == Mode::A4G64 && M != 1) {
      const char *all_m = std::getenv("MLX_KQUANT_A4G64_MATRIX_ALL_M");
      const bool allow_all_m = all_m && std::string_view(all_m) == "1";
      if (!allow_all_m && !(M >= 2 && (N_full / 32) >= gpu_core_count(d))) {
        return false;
      }
    }
  }
  return true;
}

} // namespace

std::optional<array> quantized_matmul_swiglu_stacked(
    const array &x, const array &w, const array &scales, const array &biases,
    Mode mode, bool lane_tiers, StreamOrDevice s) {
  if (detail::in_grad_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu)) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!matrix_nax_swiglu_stacked_device_ready(d)) {
    return std::nullopt;
  }
  int K = 0;
  int N_full = 0;
  bool uniform = false;
  if (!validate_swiglu_stacked_operands(x, w, scales, biases, mode, K, N_full,
                                        uniform) ||
      x.size() == 0) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > std::numeric_limits<int>::max() - 32) {
    return std::nullopt;
  }
  const int M = static_cast<int>(M64);
  if (!swiglu_stacked_direct_eligible(mode, uniform, M, N_full, K, d)) {
    return std::nullopt;
  }
  if (detail::in_dynamic_tracing() &&
      !try_get_swiglu_stacked_bf16_fallback_pipe(d)) {
    return std::nullopt;
  }
  if (!uniform) {
    const int64_t scale_align = (mode == Mode::A4G64) ? 8 : 2;
    const int64_t bias_align =
        (mode == Mode::A4G64) ? 8 : (mode == Mode::Q4K ? 4 : 2);
    if (maybe_odd_offset(x, 8) || maybe_odd_offset(scales, scale_align) ||
        maybe_odd_offset(biases, bias_align)) {
      return std::nullopt;
    }
  }
  Shape out_shape = x.shape();
  out_shape.back() = N_full / 2;
  return array(std::move(out_shape), bfloat16,
               std::make_shared<KQuantMatmulSwigluStacked>(st, mode, lane_tiers),
               {x, w, scales, biases});
}

void KQuantMatmulSwigluStacked::eval_gpu(const std::vector<array> &inputs,
                                         array &out) {
  if (out.size() == 0) {
    out.set_data(allocator::malloc(out.nbytes()));
    return;
  }
  int K = 0;
  int N_full = 0;
  bool uniform = false;
  if (inputs.size() != 4 ||
      !validate_swiglu_stacked_operands(inputs[0], inputs[1], inputs[2],
                                        inputs[3], mode_, K, N_full, uniform) ||
      inputs[0].size() == 0) {
    throw std::invalid_argument(
        "[kquant_matmul_swiglu_stacked] Invalid operands on GPU dispatch.");
  }
  const int64_t M64 =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > std::numeric_limits<int>::max() - 32) {
    throw std::invalid_argument(
        "[kquant_matmul_swiglu_stacked] Row count out of supported range.");
  }

  auto &s = stream();
  auto &d = metal::device(s.device);
  const int M = static_cast<int>(M64);

  array x_raw = ensure_row_contiguous(inputs[0], s);
  array w_raw = ensure_row_contiguous_matrix(inputs[1], s);
  array scales_raw = ensure_row_contiguous_matrix(inputs[2], s);
  array biases_raw = ensure_row_contiguous_matrix(inputs[3], s);

  const int64_t scale_align = (mode_ == Mode::A4G64) ? 8 : 2;
  const int64_t bias_align =
      (mode_ == Mode::A4G64) ? 8 : (mode_ == Mode::Q4K ? 4 : 2);
  const bool runtime_offsets_ok = uniform ||
      ((x_raw.offset() % 8 == 0) && (scales_raw.offset() % scale_align == 0) &&
       (biases_raw.offset() % bias_align == 0));

  // Shapeless compiled replay (or an env toggle / odd-offset runtime input)
  // can reach eval_gpu with an M or offset that plain `tiled_route` /
  // `lane_tiers_matmul` serves on a different kernel family or split count.
  // Mirror the exact plain path + `FusedSwigluStacked` on stream `s` so output
  // bits stay 0-ULP identical on any GPU stream.
  if (!runtime_offsets_ok ||
      !swiglu_stacked_direct_eligible(mode_, uniform, M, N_full, K, d)) {
    array combined({M, N_full}, bfloat16, nullptr, {});
    combined.set_data(allocator::malloc(combined.nbytes()));
    metal::get_command_encoder(s).add_temporary(combined);
    Operands o_combined{x_raw,
                        w_raw,
                        scales_raw,
                        biases_raw,
                        combined,
                        default_group_size(mode_),
                        default_bits(mode_),
                        mode_,
                        d,
                        s,
                        true};
    if (lane_tiers_ && lane_tier_fits(o_combined, M, N_full, K)) {
      lane_tiers_matmul(o_combined, M, N_full, K);
    } else {
      tiled_route(o_combined, M, N_full, K);
    }
    dispatch_swiglu_stacked_bf16_fallback(d, s, combined, out, M, N_full / 2);
    metal::get_command_encoder(s).add_temporary(combined);
    return;
  }

  auto &enc = metal::get_command_encoder(s);
  out.set_data(allocator::malloc(out.nbytes()));

  array x = x_raw;
  array w = ensure_aligned16_matrix(w_raw, s);
  array scales = uniform ? scales_raw : ensure_aligned16_matrix(scales_raw, s);
  array biases = ensure_aligned16_matrix(biases_raw, s);

  const int N_half = N_full / 2;
  const int tiles = N_half / 16;
  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uNHalf = static_cast<uint32_t>(N_half);

  if (M == 1 || M == 2) {
    x = ensure_aligned16_matrix(x, s);
    const int splits = (mode_ == Mode::A4G64 && M == 1)
        ? 1
        : q4k_matrix_splits(N_full, K, gpu_core_count(d));
    const std::string_view family = (mode_ == Mode::Q4K)
        ? (uniform ? "qmm_matrix_nax_t64_u_col_swiglu_stacked"
                   : "qmm_matrix_nax_t64_col_swiglu_stacked")
        : (mode_ == Mode::IQ3S ? "iq3s_matrix_nax_t64_col_swiglu_stacked"
                               : "a4g64_matrix_nax_t64_col_swiglu_stacked");
    const std::string kname = (mode_ == Mode::Q4K)
        ? kernels::q4k_col_swiglu_stacked_t64(M, uniform)
        : (mode_ == Mode::IQ3S ? kernels::iq3s_col_swiglu_stacked_t64(M)
                               : kernels::a4g64_col_swiglu_stacked_t64(M));
    if (bridge_testing::counting) {
      bridge_testing::record(
          (mode_ == Mode::Q4K)
              ? (uniform ? "qmm_matrix_nax_t64_u_swiglu_stacked"
                         : "qmm_matrix_nax_t64_swiglu_stacked")
              : (mode_ == Mode::IQ3S ? "iq3s_matrix_nax_t64_swiglu_stacked"
                                     : "a4g64_matrix_nax_t64_swiglu_stacked"));
      bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
    }
    auto kernel = get_kernel(d, family, kname, M, N_full, K);
    array partials = out;
    array counters = out;
    if (splits > 1) {
      partials = array({splits * M * N_full}, float32, nullptr, {});
      partials.set_data(allocator::malloc(partials.nbytes()));
      enc.add_temporary(partials);
      counters = m8_nax_counters(s, tiles);
    }
    const uint32_t uSplits = static_cast<uint32_t>(splits);
    enc.set_compute_pipeline_state(kernel);
    set_weights(enc, w, scales, biases);
    enc.set_input_array(x, 3);
    enc.set_output_array(out, 4);
    enc.set_output_array(partials, 5);
    enc.set_output_array(counters, 6);
    enc.set_bytes(uK, 7);
    enc.set_bytes(uNHalf, 8);
    enc.set_bytes(uSplits, 9);
    enc.dispatch_threadgroups(MTL::Size(tiles, splits, 1), MTL::Size(32, 8, 1));
    return;
  }

  x = (uniform || x.offset() % 8 != 0) ? ensure_aligned16_matrix(x, s) : x;
  const int height = kernels::m8_nax_rows(M);
  const int row_groups = static_cast<int>((M64 + height - 1) / height);
  const bool use_512 =
      (height == 8 || height == 32 || (mode_ == Mode::IQ3S && height == 16));
  const int dispatch_tiles = use_512 ? (N_half / 32) : (N_half / 16);
  const int splits =
      (height != 32 && row_groups == 1)
          ? q4k_matrix_splits(N_full, K, gpu_core_count(d))
          : 1;
  const std::string_view family = (mode_ == Mode::Q4K)
      ? (uniform ? "qmm_matrix_nax_t64_u_swiglu_stacked_mat"
                 : "qmm_matrix_nax_t64_swiglu_stacked_mat")
      : (mode_ == Mode::IQ3S ? "iq3s_matrix_nax_t64_swiglu_stacked_mat"
                             : "a4g64_matrix_nax_t64_swiglu_stacked_mat");
  const std::string kname = (mode_ == Mode::Q4K)
      ? kernels::q4k_matrix_nax_swiglu_stacked_t64(height, uniform)
      : (mode_ == Mode::IQ3S ? kernels::iq3s_matrix_nax_swiglu_stacked_t64(height)
                             : kernels::a4g64_matrix_nax_swiglu_stacked_t64(height));
  if (bridge_testing::counting) {
    bridge_testing::record(
        (mode_ == Mode::Q4K)
            ? (uniform ? "qmm_matrix_nax_t64_u_swiglu_stacked"
                       : "qmm_matrix_nax_t64_swiglu_stacked")
            : (mode_ == Mode::IQ3S ? "iq3s_matrix_nax_t64_swiglu_stacked"
                                   : "a4g64_matrix_nax_t64_swiglu_stacked"));
    bridge_testing::record("qmm_m8_nax_splits" + std::to_string(splits));
  }
  auto kernel = get_kernel(d, family, kname, M, N_full, K);
  array partials = out;
  array counters = out;
  if (splits > 1) {
    // Each float2 partial stores (gate, up) for one column of N_half, so
    // `splits * M * N_half` float2s == `splits * M * N_full` float32s.
    partials = array({splits * M * N_full}, float32, nullptr, {});
    partials.set_data(allocator::malloc(partials.nbytes()));
    enc.add_temporary(partials);
    counters = m8_nax_counters(s, dispatch_tiles * row_groups);
  }
  const uint32_t uSplits = static_cast<uint32_t>(splits);
  const uint32_t uM = static_cast<uint32_t>(M);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(out, 4);
  enc.set_output_array(partials, 5);
  enc.set_output_array(counters, 6);
  enc.set_bytes(uK, 7);
  enc.set_bytes(uNHalf, 8);
  enc.set_bytes(uSplits, 9);
  enc.set_bytes(uM, 10);
  enc.dispatch_threadgroups(MTL::Size(dispatch_tiles, splits, row_groups),
                            MTL::Size(32, use_512 ? 16 : 8, 1));
}

std::optional<array> quantized_matmul_q4k_f32(
    const array &x, const array &w, const array &scales, const array &biases,
    StreamOrDevice s) {
  if (detail::in_grad_tracing() || detail::in_dynamic_tracing()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu)) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!q4k_matrix_nax_device_ready(d)) {
    return std::nullopt;
  }
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      x.size() % static_cast<size_t>(K) != 0 || w.shape(1) != K / 8) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  const bool uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, biases);
  if (uniform) {
    if (M64 < 1 || M64 > kernels::kM8NaxMaxRows) {
      return std::nullopt;
    }
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N &&
           scales.shape(1) == K / 16))) {
      return std::nullopt;
    }
    if (biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  } else {
    const int64_t min_m = q4k_matrix_col_device_ready(d) ? 1 : 3;
    if (M64 < min_m || M64 > kernels::kM8NaxMaxRows) {
      return std::nullopt;
    }
    if (scales.dtype() != uint8 || scales.ndim() != 2 || scales.shape(0) != N ||
        scales.shape(1) != K / 16 || biases.dtype() != float16 ||
        biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  }
  Shape out_shape = x.shape();
  out_shape.back() = N;
  return array(std::move(out_shape), float32,
               std::make_shared<KQuantMatmulQ4KF32>(st),
               {x, w, scales, biases});
}

void KQuantMatmulQ4KF32::eval_gpu(const std::vector<array> &inputs,
                                  array &out) {
  if (inputs.size() < 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid operand ranks on GPU dispatch.");
  }
  const int64_t K64 = inputs[0].shape(-1);
  const int64_t N64 = inputs[1].shape(0);
  const int64_t w_cols = inputs[1].shape(1);
  if (K64 <= 0 || K64 % 256 != 0 || N64 <= 0 || N64 % kTileRows != 0 ||
      w_cols <= 0 || K64 != w_cols * 8 ||
      inputs[0].size() % static_cast<size_t>(K64) != 0) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid operand dimensions on GPU dispatch.");
  }
  const int64_t M64 =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K64));
  const bool uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, inputs[3]);
  auto &s = stream();
  auto &d = metal::device(s.device);
  const int64_t min_m =
      (uniform || q4k_matrix_col_device_ready(d)) ? 1 : 3;
  if (M64 < min_m || M64 > kernels::kM8NaxMaxRows) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Replayed row count out of supported range.");
  }
  if (inputs[3].ndim() != 2 || inputs[3].shape(0) != N64 ||
      inputs[3].shape(1) != K64 / 128) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid bias shape on GPU dispatch.");
  }
  if (uniform) {
    if (!((inputs[2].ndim() == 1 && inputs[2].shape(0) == 1) ||
          (inputs[2].ndim() == 2 && inputs[2].shape(0) == N64 &&
           inputs[2].shape(1) == K64 / 16))) {
      throw std::invalid_argument(
          "[quantized_matmul_q4k_f32] Invalid uniform scale shape on GPU dispatch.");
    }
  } else if (inputs[2].ndim() != 2 || inputs[2].shape(0) != N64 ||
             inputs[2].shape(1) != K64 / 16) {
    throw std::invalid_argument(
        "[quantized_matmul_q4k_f32] Invalid scale shape on GPU dispatch.");
  }

  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w = ensure_row_contiguous_matrix(inputs[1], s);
  array scales = ensure_row_contiguous(inputs[2], s);
  array biases = ensure_row_contiguous_matrix(inputs[3], s);
  const int K = static_cast<int>(K64);
  const int M = static_cast<int>(M64);
  const int N = static_cast<int>(N64);
  Operands o{x, w, scales, biases, out, 32, 4, Mode::Q4K, d, s, true};
  q4k_matrix_nax(o, M, N, K);
}

std::optional<array> quantized_matmul_q4k_argmax(
    const array &x, const array &w, const array &scales, const array &biases,
    float softcap, StreamOrDevice s) {
  if (detail::in_grad_tracing() || detail::in_dynamic_tracing() ||
      !std::isfinite(softcap) || softcap < 0.0f) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu)) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2) {
    return std::nullopt;
  }
  const bool uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, biases);
  if (uniform ? !q4k_matrix_argmax_device_ready(d)
              : !q4k_matrix_argmax_general_device_ready(d)) {
    return std::nullopt;
  }
  const int K = x.shape(-1);
  const int N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      x.size() % static_cast<size_t>(K) != 0 || w.shape(1) != K / 8) {
    return std::nullopt;
  }
  if (q4k_matrix_splits(N, K, gpu_core_count(d)) != 1) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  const int64_t min_m = q4k_matrix_argmax_col_device_ready(d, uniform) ? 1 : 3;
  if (M64 < min_m || M64 > kernels::kM8NaxMaxRows) {
    return std::nullopt;
  }
  if (uniform) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N &&
           scales.shape(1) == K / 16))) {
      return std::nullopt;
    }
    if (biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  } else {
    if (scales.dtype() != uint8 || scales.ndim() != 2 || scales.shape(0) != N ||
        scales.shape(1) != K / 16 || biases.dtype() != float16 ||
        biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return std::nullopt;
    }
  }
  const float normalized_softcap = (softcap <= 0.0f) ? 0.0f : softcap;
  return array(Shape{static_cast<int>(M64)}, int32,
               std::make_shared<KQuantMatmulQ4KArgmax>(st, normalized_softcap),
               {x, w, scales, biases});
}

void KQuantMatmulQ4KArgmax::eval_gpu(const std::vector<array> &inputs,
                                     array &out) {
  if (inputs.size() != 4 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Invalid input rank or count.");
  }
  const int K = inputs[0].shape(-1);
  const int N = inputs[1].shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      static_cast<int64_t>(K) != static_cast<int64_t>(inputs[1].shape(1)) * 8 ||
      inputs[0].size() % static_cast<size_t>(K) != 0) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Invalid K/N dimensions for Q4_K argmax.");
  }
  const int64_t M64 =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  const bool uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, inputs[3]);
  auto &s = stream();
  auto &d = metal::device(s.device);
  const int64_t min_m = q4k_matrix_argmax_col_device_ready(d, uniform) ? 1 : 3;
  if (M64 < min_m || M64 > kernels::kM8NaxMaxRows) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Q4_K argmax M out of supported range.");
  }
  const int M = static_cast<int>(M64);
  if (inputs[3].ndim() != 2 || inputs[3].shape(0) != N ||
      inputs[3].shape(1) != K / 128 || (!uniform && inputs[3].dtype() != float16)) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Invalid bias shape or dtype for Q4_K argmax.");
  }
  if (uniform) {
    if (inputs[2].dtype() != uint8 ||
        !((inputs[2].ndim() == 1 && inputs[2].shape(0) == 1) ||
          (inputs[2].ndim() == 2 && inputs[2].shape(0) == N &&
           inputs[2].shape(1) == K / 16))) {
      throw std::invalid_argument(
          "[kquant_matmul_q4k_argmax] Invalid uniform scale shape for Q4_K argmax.");
    }
  } else if (inputs[2].dtype() != uint8 || inputs[2].ndim() != 2 ||
             inputs[2].shape(0) != N || inputs[2].shape(1) != K / 16) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Invalid scale shape for Q4_K argmax.");
  }

  if (q4k_matrix_splits(N, K, gpu_core_count(d)) != 1) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_argmax] Q4_K argmax requires single-split K.");
  }
  auto &enc = metal::get_command_encoder(s);
  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[1], s), s);
  array scales = uniform
      ? ensure_row_contiguous(inputs[2], s)
      : ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[2], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);

  const int num_tiles = (N + 31) / 32;

  array partial_vals({num_tiles, M}, float32, nullptr, {});
  partial_vals.set_data(allocator::malloc(partial_vals.nbytes()));
  enc.add_temporary(partial_vals);

  array partial_ids({num_tiles, M}, int32, nullptr, {});
  partial_ids.set_data(allocator::malloc(partial_ids.nbytes()));
  enc.add_temporary(partial_ids);

  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uN = static_cast<uint32_t>(N);
  const uint32_t uM = static_cast<uint32_t>(M);
  const uint32_t uNumTiles = static_cast<uint32_t>(num_tiles);

  MTL::ComputePipelineState *p1 = nullptr;
  if (M <= 2) {
    p1 = get_kernel(
        d,
        uniform ? "qmm_matrix_nax_t64_u_col_argmax_p1"
                : "qmm_matrix_nax_t64_col_argmax_p1",
        kernels::q4k_col_argmax_p1_t64(M, uniform), M, N, K);
  } else {
    const int height = (M <= 16) ? 16 : 32;
    p1 = get_kernel(
        d,
        uniform ? "qmm_matrix_nax_t64_u_argmax_p1"
                : "qmm_matrix_nax_t64_argmax_p1",
        kernels::q4k_matrix_nax_argmax_p1_t64(height, uniform), M, N, K);
  }
  enc.set_compute_pipeline_state(p1);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(partial_vals, 4);
  enc.set_output_array(partial_ids, 5);
  enc.set_bytes(uK, 6);
  enc.set_bytes(uN, 7);
  enc.set_bytes(uM, 8);
  enc.set_bytes(softcap_, 9);
  enc.dispatch_threadgroups(MTL::Size(num_tiles, 1, 1), MTL::Size(32, 8, 1));

  enc.barrier();

  auto p2 = get_kernel(d, "qmm_matrix_nax_t64_u_argmax_p2",
                       kernels::q4k_matrix_nax_u_argmax_p2_t64(), M, N, K);
  enc.set_compute_pipeline_state(p2);
  enc.set_input_array(partial_vals, 0);
  enc.set_input_array(partial_ids, 1);
  enc.set_output_array(out, 2);
  enc.set_bytes(uNumTiles, 3);
  enc.set_bytes(uM, 4);
  enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(256, 1, 1));
}

namespace {
bool validate_q4k_head_operands(
    const array &x, const array &w, const array &scales, const array &biases,
    int &K, int &N, bool &uniform) {
  if (x.dtype() != bfloat16 || x.ndim() < 1 || x.size() == 0 ||
      w.dtype() != uint32 || w.ndim() != 2) {
    return false;
  }
  K = x.shape(-1);
  N = w.shape(0);
  if (K <= 0 || K % 256 != 0 || N <= 0 || N % kTileRows != 0 ||
      x.size() % static_cast<size_t>(K) != 0 || w.shape(1) != K / 8) {
    return false;
  }
  uniform = is_q4k_uniform(Mode::Q4K, Layout::Tiled64, biases);
  if (uniform) {
    if (scales.dtype() != uint8 ||
        !((scales.ndim() == 1 && scales.shape(0) == 1) ||
          (scales.ndim() == 2 && scales.shape(0) == N &&
           scales.shape(1) == K / 16))) {
      return false;
    }
    if (biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return false;
    }
  } else {
    if (scales.dtype() != uint8 || scales.ndim() != 2 || scales.shape(0) != N ||
        scales.shape(1) != K / 16 || biases.dtype() != float16 ||
        biases.ndim() != 2 || biases.shape(0) != N ||
        biases.shape(1) != K / 128) {
      return false;
    }
  }
  return true;
}
} // namespace

std::optional<std::tuple<array, array, array>> quantized_matmul_q4k_topk64(
    const array &x, const array &w, const array &scales, const array &biases,
    int valid_vocab, int top_k, float softcap, uint32_t suppressed_token,
    uint32_t flags, StreamOrDevice s) {
  if (detail::in_grad_tracing() || !std::isfinite(softcap) || softcap < 0.0f) {
    return std::nullopt;
  }
  if (top_k < 1 || top_k > 64 || (flags & ~kTopK64ValidFlagsMask) != 0u) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu)) {
    return std::nullopt;
  }
  int K = 0;
  int N = 0;
  bool uniform = false;
  if (!validate_q4k_head_operands(x, w, scales, biases, K, N, uniform)) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  if (!q4k_matrix_topk64_device_ready(d, uniform, flags)) {
    return std::nullopt;
  }
  if (q4k_matrix_splits(N, K, gpu_core_count(d)) != 1) {
    return std::nullopt;
  }
  const int eff_vocab = (valid_vocab > 0) ? valid_vocab : N;
  if (eff_vocab < 1 || eff_vocab > N) {
    return std::nullopt;
  }
  const int64_t M64 = static_cast<int64_t>(x.size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > kernels::kM8NaxMaxRows) {
    return std::nullopt;
  }
  const int M = static_cast<int>(M64);
  const float norm_softcap = (softcap <= 0.0f) ? 0.0f : softcap;
  const uint32_t norm_supp =
      (suppressed_token < static_cast<uint32_t>(eff_vocab))
          ? suppressed_token
          : 0xFFFFFFFFu;
  auto outs = array::make_arrays(
      {Shape{M, top_k}, Shape{M, top_k}, Shape{M, 3}},
      {int32, float32, uint32},
      std::make_shared<KQuantMatmulQ4KTopK64>(st, eff_vocab, top_k,
                                              norm_softcap, norm_supp, flags),
      {x, w, scales, biases});
  return std::make_tuple(std::move(outs[0]), std::move(outs[1]),
                         std::move(outs[2]));
}

void KQuantMatmulQ4KTopK64::eval_gpu(const std::vector<array> &inputs,
                                     std::vector<array> &outputs) {
  int K = 0;
  int N = 0;
  bool uniform = false;
  if (inputs.size() != 4 || outputs.size() != 3 ||
      !validate_q4k_head_operands(inputs[0], inputs[1], inputs[2], inputs[3],
                                  K, N, uniform)) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Invalid operands on GPU dispatch.");
  }
  const int eff_vocab = (valid_vocab_ > 0) ? valid_vocab_ : N;
  if (eff_vocab < 1 || eff_vocab > N || top_k_ < 1 || top_k_ > 64 ||
      (flags_ & ~kTopK64ValidFlagsMask) != 0u) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Invalid valid_vocab, top_k, or flags on GPU dispatch.");
  }
  const int64_t M64 =
      static_cast<int64_t>(inputs[0].size() / static_cast<size_t>(K));
  if (M64 < 1 || M64 > std::numeric_limits<int>::max() - 32) {
    throw std::invalid_argument(
        "[kquant_matmul_q4k_topk64] Invalid M on GPU dispatch.");
  }
  const int M = static_cast<int>(M64);

  auto &s = stream();
  auto &d = metal::device(s.device);
  if (!q4k_matrix_topk64_device_ready(d, uniform, flags_)) {
    throw std::runtime_error(
        "[kquant_matmul_q4k_topk64] Q4_K topk64 kernels unavailable.");
  }
  auto &enc = metal::get_command_encoder(s);
  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
  outputs[2].set_data(allocator::malloc(outputs[2].nbytes()));

  array x = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[1], s), s);
  array scales = uniform
      ? ensure_row_contiguous(inputs[2], s)
      : ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[2], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);

  constexpr int tiles_per_tg = 8;
  const int num_tiles = (eff_vocab + 31) / 32;
  const int num_groups = (num_tiles + tiles_per_tg - 1) / tiles_per_tg;
  const bool skip_mass = (flags_ & kTopK64FlagSkipMass) != 0u;
  const bool ascending = (flags_ & kTopK64FlagAscending) != 0u;

  array partial_vals({M, num_groups, top_k_}, float32, nullptr, {});
  partial_vals.set_data(allocator::malloc(partial_vals.nbytes()));
  enc.add_temporary(partial_vals);

  array partial_ids({M, num_groups, top_k_}, uint32, nullptr, {});
  partial_ids.set_data(allocator::malloc(partial_ids.nbytes()));
  enc.add_temporary(partial_ids);

  array partial_masses = skip_mass
      ? array({1, 3}, float32, nullptr, {})
      : array({M * num_groups, 3}, float32, nullptr, {});
  partial_masses.set_data(allocator::malloc(partial_masses.nbytes()));
  enc.add_temporary(partial_masses);

  const uint32_t uK = static_cast<uint32_t>(K);
  const uint32_t uVocab = static_cast<uint32_t>(eff_vocab);
  const uint32_t uM = static_cast<uint32_t>(M);
  const uint32_t uKOut = static_cast<uint32_t>(top_k_) |
      (skip_mass ? (1u << 31u) : 0u) |
      (ascending ? (1u << 30u) : 0u);
  const uint32_t uNumGroups = static_cast<uint32_t>(num_groups);

  MTL::ComputePipelineState *p1 = nullptr;
  int row_groups = 1;
  if (M <= 2) {
    p1 = get_kernel(
        d,
        uniform ? "qmm_matrix_nax_t64_u_col_topk64_p1"
                : "qmm_matrix_nax_t64_col_topk64_p1",
        kernels::q4k_col_topk64_p1_t64(M, uniform), M, N, K);
  } else {
    const int height = kernels::m8_nax_rows(M);
    row_groups = (M + height - 1) / height;
    p1 = get_kernel(
        d,
        uniform ? "qmm_matrix_nax_t64_u_topk64_p1"
                : "qmm_matrix_nax_t64_topk64_p1",
        kernels::q4k_matrix_nax_topk64_p1_t64(height, uniform), M, N, K);
  }
  enc.set_compute_pipeline_state(p1);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(x, 3);
  enc.set_output_array(partial_vals, 4);
  enc.set_output_array(partial_ids, 5);
  enc.set_output_array(partial_masses, 6);
  enc.set_bytes(uK, 7);
  enc.set_bytes(uVocab, 8);
  enc.set_bytes(uM, 9);
  enc.set_bytes(uKOut, 10);
  enc.set_bytes(softcap_, 11);
  enc.set_bytes(suppressed_token_, 12);
  enc.dispatch_threadgroups(MTL::Size(num_groups, 1, row_groups),
                            MTL::Size(32, 8, 1));

  enc.barrier();

  auto p2 = get_kernel(d, "qmm_matrix_nax_t64_topk64_p2",
                       kernels::q4k_matrix_nax_topk64_p2_t64(), M, N, K);
  enc.set_compute_pipeline_state(p2);
  enc.set_input_array(partial_vals, 0);
  enc.set_input_array(partial_ids, 1);
  enc.set_input_array(partial_masses, 2);
  enc.set_output_array(outputs[0], 3);
  enc.set_output_array(outputs[1], 4);
  enc.set_output_array(outputs[2], 5);
  enc.set_bytes(uNumGroups, 6);
  enc.set_bytes(uM, 7);
  enc.set_bytes(uKOut, 8);
  enc.dispatch_threadgroups(MTL::Size(M, 1, 1), MTL::Size(32, 8, 1));
}

std::optional<array> quantized_matmul_int8(
    const array &xq, const array &x_sa, const array &x_ysum, const array &w,
    const array &scales, const array &biases, const std::optional<array> &aux,
    const Shape &orig_shape, Mode mode, int epilogue, StreamOrDevice s) {
  if (detail::in_grad_tracing() || !is_int8_prefill_mode(mode) ||
      epilogue < 0 || epilogue > 2 || (epilogue != 0) != aux.has_value()) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu) || !metal::is_nax_available()) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  const auto caps = kquant_prefill_caps(d);
  if (!caps.has_int8) {
    return std::nullopt;
  }
  const bool q4k_u = is_q4k_uniform(mode, Layout::Tiled64, biases);
  if (q4k_u && !caps.has_int8_q4ku) {
    return std::nullopt;
  }
  if (mode == Mode::IQ3S && !caps.has_int8_iq3s_bm128) {
    return std::nullopt;
  }
  if (xq.dtype() != int8 || xq.ndim() != 2 || x_sa.dtype() != float32 ||
      x_sa.ndim() != 2 || x_ysum.dtype() != float32 || x_ysum.ndim() != 2 ||
      w.dtype() != uint32 || w.ndim() != 2 ||
      scales.dtype() != scales_dtype(mode) || biases.ndim() != 2 ||
      (!q4k_u && (scales.ndim() != 2 || biases.dtype() != biases_dtype(mode)))) {
    return std::nullopt;
  }
  const int bits = default_bits(mode);
  const int gs = default_group_size(mode);
  const int sr = super_ratio(mode);
  const int M_pad = xq.shape(0);
  const int K = xq.shape(1);
  const int N = w.shape(0);
  if (M_pad <= 0 || M_pad % 32 != 0 || K <= 0 || K % 256 != 0 || N <= 0 ||
      N % kTileRows != 0) {
    return std::nullopt;
  }
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  const int64_t expected_scale_cols =
      (static_cast<int64_t>(K) / gs) * scale_bytes_per_group(mode);
  const int64_t expected_bias_cols =
      (static_cast<int64_t>(K) / (static_cast<int64_t>(gs) * sr)) *
      bias_entries_per_super_block(mode);
  const bool scales_ok = q4k_u
      ? ((scales.ndim() == 1 && scales.shape(0) == 1) ||
         (scales.ndim() == 2 && scales.shape(0) == N &&
          static_cast<int64_t>(scales.shape(1)) == expected_scale_cols))
      : (scales.shape(0) == N &&
         static_cast<int64_t>(scales.shape(1)) == expected_scale_cols);
  if (static_cast<int64_t>(w.shape(1)) != expected_w_cols || !scales_ok ||
      biases.shape(0) != N ||
      static_cast<int64_t>(biases.shape(1)) != expected_bias_cols) {
    return std::nullopt;
  }
  const int64_t U_pad = (((static_cast<int64_t>(K) / 32) + 15) / 16) * 16;
  if (x_sa.shape(0) != K / 64 || x_sa.shape(1) != M_pad ||
      x_ysum.shape(0) != M_pad ||
      static_cast<int64_t>(x_ysum.shape(1)) != U_pad) {
    return std::nullopt;
  }
  if (orig_shape.size() < 2 || orig_shape.back() != K) {
    return std::nullopt;
  }
  int64_t M = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
    const int64_t dim = orig_shape[i];
    if (dim <= 0 || dim > static_cast<int64_t>(M_pad) / M) {
      return std::nullopt;
    }
    M *= dim;
  }
  if (M < 1 || ((M + 31) / 32) * 32 != static_cast<int64_t>(M_pad)) {
    return std::nullopt;
  }
  Shape out_shape = orig_shape;
  out_shape.back() = N;
  if (aux.has_value() &&
      (aux->dtype() != bfloat16 || aux->shape() != out_shape)) {
    return std::nullopt;
  }
  std::vector<array> inputs = {xq, x_sa, x_ysum, w, scales, biases};
  if (aux.has_value()) {
    inputs.push_back(*aux);
  }
  return array(out_shape, bfloat16,
               std::make_shared<KQuantMatmulInt8>(st, gs, bits, mode, epilogue,
                                                  out_shape),
               std::move(inputs));
}

void KQuantMatmulInt8::eval_gpu(const std::vector<array> &inputs, array &out) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  out.set_data(allocator::malloc(out.nbytes()));

  array xq = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array x_sa = ensure_aligned16_matrix(ensure_row_contiguous(inputs[1], s), s);
  array x_ysum =
      ensure_aligned16_matrix(ensure_row_contiguous(inputs[2], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);
  const bool q4k_u = is_q4k_uniform(mode_, Layout::Tiled64, inputs[5]);
  array scales = q4k_u
      ? ensure_row_contiguous(inputs[4], s)
      : ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[4], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[5], s), s);
  std::optional<array> aux;
  if (epilogue_ != 0) {
    aux = ensure_aligned16_matrix(ensure_row_contiguous(inputs[6], s), s);
  }

  const int M_pad = xq.shape(0);
  const int K = xq.shape(1);
  const int N = out.shape(-1);
  const int M = static_cast<int>(out.size() / N);

  const auto caps = kquant_prefill_caps(d);
  const bool use_q5k_bm128 = (mode_ == Mode::Q5K && caps.has_int8_q5k_bm128);
  const bool use_iq3s_bm128 = (mode_ == Mode::IQ3S && caps.has_int8_iq3s_bm128);
  if (mode_ == Mode::IQ3S && !use_iq3s_bm128) {
    throw std::runtime_error(
        "[kquant_matmul_int8] IQ3_S INT8 prefill requires BM128 metallib "
        "kernels.");
  }

  std::string_view family = epilogue_ == 0
      ? (q4k_u ? "qmm_t_nax_t64_i8_u" : "qmm_t_nax_t64_i8")
      : (epilogue_ == 1
             ? (q4k_u ? "qmm_t_nax_t64_i8_u_res" : "qmm_t_nax_t64_i8_res")
             : (q4k_u ? "qmm_t_nax_t64_i8_u_swiglu"
                      : "qmm_t_nax_t64_i8_swiglu"));
  std::string kname = q4k_u
      ? kernels::q4k_i8_u_bf16(epilogue_)
      : (use_q5k_bm128
             ? kernels::q5k_i8_bm128_bf16(epilogue_)
             : (use_iq3s_bm128
                    ? kernels::iq3s_i8_bm128_bf16(epilogue_)
                    : kernels::qmm_t_nax_t64_i8_bf16(mode_, epilogue_)));
  auto kernel = get_kernel(d, family, kname, M, N, K);
  auto &enc = metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(xq, 3);
  enc.set_input_array(x_sa, 4);
  enc.set_input_array(x_ysum, 5);
  enc.set_output_array(out, 6);
  enc.set_bytes(K, 7);
  enc.set_bytes(N, 8);
  enc.set_bytes(M, 9);
  enc.set_bytes(M_pad, 10);
  if (aux.has_value()) {
    enc.set_input_array(*aux, 11);
  }
  const bool is_bm128_bn32 = use_q5k_bm128 || use_iq3s_bm128;
  const bool is_bm64 = (mode_ == Mode::Q4K);
  const uint32_t bm = is_bm128_bn32 ? 128u : (is_bm64 ? 64u : 32u);
  const uint32_t bn = is_bm128_bn32 ? 32u : 64u;
  const uint32_t col_tiles = static_cast<uint32_t>(N) / bn;
  const uint32_t row_tiles = (static_cast<uint32_t>(M) + bm - 1u) / bm;
  const uint32_t total_tiles = col_tiles * row_tiles;
  const uint32_t tg_threads = (is_bm128_bn32 || is_bm64) ? 128u : 64u;
  enc.dispatch_threadgroups(MTL::Size(16, (total_tiles + 15u) / 16u, 1),
                            MTL::Size(tg_threads, 1, 1));
}

std::optional<std::tuple<array, array, array>>
quantized_matmul_int8_swiglu_i8out(
    const array &xq, const array &x_sa, const array &x_ysum, const array &w,
    const array &scales, const array &biases, const array &aux,
    const Shape &orig_shape, Mode mode, StreamOrDevice s) {
  if (detail::in_grad_tracing() || (mode != Mode::Q4K && mode != Mode::IQ3S)) {
    return std::nullopt;
  }
  auto st = to_stream(s);
  if (!(st.device == Device::gpu) || !metal::is_nax_available()) {
    return std::nullopt;
  }
  auto &d = metal::device(st.device);
  const auto caps = kquant_prefill_caps(d);
  const bool q4k_u = is_q4k_uniform(mode, Layout::Tiled64, biases);
  if (!caps.has_int8 ||
      (mode == Mode::IQ3S
           ? !caps.has_int8_iq3s_bm128
           : (q4k_u ? !caps.has_int8_q4ku : !caps.has_int8_q4k_i8out))) {
    return std::nullopt;
  }
  if (xq.dtype() != int8 || xq.ndim() != 2 || x_sa.dtype() != float32 ||
      x_sa.ndim() != 2 || x_ysum.dtype() != float32 || x_ysum.ndim() != 2 ||
      w.dtype() != uint32 || w.ndim() != 2 ||
      scales.dtype() != scales_dtype(mode) || biases.ndim() != 2 ||
      (!q4k_u &&
       (scales.ndim() != 2 || biases.dtype() != biases_dtype(mode)))) {
    return std::nullopt;
  }
  const int bits = default_bits(mode);
  const int gs = default_group_size(mode);
  const int sr = super_ratio(mode);
  const int M_pad = xq.shape(0);
  const int K = xq.shape(1);
  const int N = w.shape(0);
  if (M_pad <= 0 || M_pad % 32 != 0 || K <= 0 || K % 256 != 0 || N <= 0 ||
      N % kTileRows != 0) {
    return std::nullopt;
  }
  const int64_t expected_w_cols = (static_cast<int64_t>(K) * bits) / 32;
  const int64_t expected_scale_cols =
      (static_cast<int64_t>(K) / gs) * scale_bytes_per_group(mode);
  const int64_t expected_bias_cols =
      (static_cast<int64_t>(K) / (static_cast<int64_t>(gs) * sr)) *
      bias_entries_per_super_block(mode);
  const bool scales_ok = q4k_u
      ? ((scales.ndim() == 1 && scales.shape(0) == 1) ||
         (scales.ndim() == 2 && scales.shape(0) == N &&
          static_cast<int64_t>(scales.shape(1)) == expected_scale_cols))
      : (scales.shape(0) == N &&
         static_cast<int64_t>(scales.shape(1)) == expected_scale_cols);
  if (static_cast<int64_t>(w.shape(1)) != expected_w_cols || !scales_ok ||
      biases.shape(0) != N ||
      static_cast<int64_t>(biases.shape(1)) != expected_bias_cols) {
    return std::nullopt;
  }
  const int64_t U_pad = (((static_cast<int64_t>(K) / 32) + 15) / 16) * 16;
  if (x_sa.shape(0) != K / 64 || x_sa.shape(1) != M_pad ||
      x_ysum.shape(0) != M_pad ||
      static_cast<int64_t>(x_ysum.shape(1)) != U_pad) {
    return std::nullopt;
  }
  if (orig_shape.size() < 2 || orig_shape.back() != K) {
    return std::nullopt;
  }
  int64_t M64 = 1;
  for (size_t i = 0; i + 1 < orig_shape.size(); ++i) {
    const int64_t dim = orig_shape[i];
    if (dim <= 0 || dim > static_cast<int64_t>(M_pad) / M64) {
      return std::nullopt;
    }
    M64 *= dim;
  }
  if (M64 < 1 || ((M64 + 31) / 32) * 32 != static_cast<int64_t>(M_pad)) {
    return std::nullopt;
  }
  Shape out_shape = orig_shape;
  out_shape.back() = N;
  if (aux.dtype() != bfloat16 || aux.shape() != out_shape) {
    return std::nullopt;
  }
  const int M = static_cast<int>(M64);
  const int U_pad_out = (((N / 32) + 15) / 16) * 16;
  auto outputs = array::make_arrays(
      {Shape{M_pad, N}, Shape{N / 64, M_pad}, Shape{M_pad, U_pad_out}},
      {int8, float32, float32},
      std::make_shared<KQuantMatmulInt8SwigluI8Out>(st, mode, M, N),
      {xq, x_sa, x_ysum, w, scales, biases, aux});
  return std::make_tuple(std::move(outputs[0]), std::move(outputs[1]),
                         std::move(outputs[2]));
}

void KQuantMatmulInt8SwigluI8Out::eval_gpu(const std::vector<array> &inputs,
                                           std::vector<array> &outputs) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  const auto caps = kquant_prefill_caps(d);
  if (mode_ == Mode::IQ3S && !caps.has_int8_iq3s_bm128) {
    throw std::runtime_error(
        "[kquant_matmul_int8_swiglu_i8out] IQ3_S swiglu_i8out requires BM128 "
        "metallib kernels.");
  }

  array xq = ensure_aligned16_matrix(ensure_row_contiguous(inputs[0], s), s);
  array x_sa = ensure_aligned16_matrix(ensure_row_contiguous(inputs[1], s), s);
  array x_ysum =
      ensure_aligned16_matrix(ensure_row_contiguous(inputs[2], s), s);
  array w =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[3], s), s);
  const bool q4k_u = is_q4k_uniform(mode_, Layout::Tiled64, inputs[5]);
  array scales = q4k_u
      ? ensure_row_contiguous(inputs[4], s)
      : ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[4], s), s);
  array biases =
      ensure_aligned16_matrix(ensure_row_contiguous_matrix(inputs[5], s), s);
  array aux = ensure_aligned16_matrix(ensure_row_contiguous(inputs[6], s), s);

  outputs[0].set_data(allocator::malloc(outputs[0].nbytes()));
  outputs[1].set_data(allocator::malloc(outputs[1].nbytes()));
  outputs[2].set_data(allocator::malloc(outputs[2].nbytes()));

  const int M_pad = xq.shape(0);
  const int K = xq.shape(1);
  const int N = N_;
  const int M = M_;

  const bool is_iq3s = (mode_ == Mode::IQ3S);
  std::string_view family = is_iq3s
      ? "qmm_t_nax_t64_i8_bm128_swiglu_i8out"
      : (q4k_u ? "qmm_t_nax_t64_i8_u_swiglu_i8out"
               : "qmm_t_nax_t64_i8_swiglu_i8out");
  std::string kname = is_iq3s
      ? kernels::iq3s_i8_bm128_swiglu_i8out_bf16()
      : kernels::q4k_i8_swiglu_i8out_bf16(q4k_u);
  auto kernel = get_kernel(d, family, kname, M, N, K);
  auto &enc = metal::get_command_encoder(s);
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_input_array(xq, 3);
  enc.set_input_array(x_sa, 4);
  enc.set_input_array(x_ysum, 5);
  enc.set_output_array(outputs[0], 6);
  enc.set_output_array(outputs[1], 7);
  enc.set_output_array(outputs[2], 8);
  enc.set_bytes(K, 9);
  enc.set_bytes(N, 10);
  enc.set_bytes(M, 11);
  enc.set_bytes(M_pad, 12);
  enc.set_input_array(aux, 13);

  const uint32_t bm = is_iq3s ? 128u : 64u;
  const uint32_t tg_threads = is_iq3s ? 256u : 128u;
  const uint32_t col_tiles = static_cast<uint32_t>(N / 64);
  const uint32_t row_tiles = (static_cast<uint32_t>(M) + bm - 1u) / bm;
  const uint32_t total_tiles = col_tiles * row_tiles;
  enc.dispatch_threadgroups(MTL::Size(16, (total_tiles + 15u) / 16u, 1),
                            MTL::Size(tg_threads, 1, 1));
}

void KQuantGatherQMM::eval_gpu(const std::vector<array> &inputs, array &out) {
  if (is_affine(mode_)) {
    throw std::runtime_error(std::string("[gather_qmm] The ") +
                             mode_name(mode_) +
                             " mode has no Metal gather kernels.");
  }
  auto &s = stream();
  auto &d = metal::device(s.device);
  out.set_data(allocator::malloc(out.nbytes()));

  array x = ensure_row_contiguous_matrix(inputs[0], s);
  array w = ensure_row_contiguous_matrix(inputs[1], s);
  array scales = ensure_row_contiguous_matrix(inputs[2], s);
  array biases = ensure_row_contiguous_matrix(inputs[3], s);
  const array &lhs_indices = inputs[4];
  const array &rhs_indices = inputs[5];

  int K = x.shape(-1);
  int M = x.shape(-2);
  int N = out.shape(-1);
  int B = out.size() / M / N;
  int E = w.size() / w.shape(-1) / w.shape(-2);
  int vector_limit = transpose_ ? get_qmv_batch_limit(K, N, d) : 4;

  // x and w are both walked in order, so the matmuls batch up and reuse the
  // loads of each expert's weights.
  if (M == 1 && right_sorted_ && (rhs_any_rows_ || (B >= 16 && B / E >= 4))) {
    gather_qmm_rhs(x, w, scales, biases, rhs_indices, out, transpose_, mode_,
                   x.size() / K, N, K, rhs_any_rows_, allow_tf32_,
                   max_y_tiles_, max_group_, d, s);
    return;
  }

  Operands o{x, w, scales, biases, out, group_size_, bits_, mode_, d, s};
  if (M >= vector_limit) {
    gather_qmm(o, lhs_indices, rhs_indices, transpose_, M, N, K);
    return;
  }
  if (transpose_) {
    gather_qmv(o, lhs_indices, rhs_indices, M, N, K);
    return;
  }
  gather_qvm(o, lhs_indices, rhs_indices, M, N, K);
}

void KQuantDequantize::eval_gpu(const std::vector<array> &inputs, array &out) {
  auto &s = stream();
  auto &d = metal::device(s.device);
  out.set_data(allocator::malloc(out.nbytes()));
  auto &enc = metal::get_command_encoder(s);

  auto w = ensure_row_contiguous(inputs[0], s);
  auto scales = ensure_row_contiguous(inputs[1], s);
  auto biases = ensure_row_contiguous(inputs[2], s);

  auto kernel =
      get_kernel(d, "dequantize", kernels::dequantize(mode_, out.dtype()));
  enc.set_compute_pipeline_state(kernel);
  set_weights(enc, w, scales, biases);
  enc.set_output_array(out, 3);

  constexpr int uint8_per_uint32 = 4;
  // Values one thread decodes: a pack of the affine stream, or an 8-value
  // chunk of a grid unit (kquant_dequantize's KQ_GRID arm).
  int packs_per_int = is_grid(mode_)             ? 8
                      : (bits_ == 3 || bits_ == 5) ? 8
                      : bits_ == 6               ? 4
                                                 : 8 / bits_;
  size_t nthreads = out.size() / packs_per_int;
  NS::UInteger thread_group_size = kernel->maxTotalThreadsPerThreadgroup();
  if (thread_group_size > nthreads) {
    thread_group_size = nthreads;
  }
  auto group_dims = MTL::Size(thread_group_size, 1, 1);
  bool use_2d = nthreads > UINT_MAX;
  auto grid_shape = w.shape();
  grid_shape.back() *= uint8_per_uint32;
  MTL::Size grid_dims = use_2d ? get_2d_grid_dims(grid_shape, w.strides())
                               : MTL::Size(nthreads, 1, 1);
  enc.dispatch_threads(grid_dims, group_dims);
}

} // namespace mlx::core::kquant

extern "C" int mlx_gpu_core_count() {
  using namespace mlx::core;
  return is_available(Device::gpu)
      ? kquant::gpu_core_count(metal::device(Device::gpu))
      : 0;
}

extern "C" int mlx_gpu_reported_core_count() {
  using namespace mlx::core;
  return is_available(Device::gpu)
      ? kquant::gpu_reported_core_count(metal::device(Device::gpu))
      : 0;
}

// K splits of a K-quant Tiled64 call of an [n, k] weight on `cores` GPU cores: the same law at 8, 16, 24 and 32 rows
// and for every K-quant mode. 0 without Metal.
extern "C" int mlx_kquant_tiled_splits(int n, int k, int cores) {
  return mlx::core::kquant::kquant_tiled_splits(n, k, cores);
}

#else

#include <cstdint>
#include <stdexcept>

struct mlx_array;

extern "C" int mlx_gpu_core_count() { return 0; }
extern "C" int mlx_gpu_reported_core_count() { return 0; }
extern "C" int mlx_kquant_tiled_splits(int, int, int) { return 0; }

// Non-Metal stubs for the Qwen3.5 paged-prefill fusion FFI symbols (defined in
// `mlx_paged_ops.cpp` when Metal is enabled; `mlx_paged_ops.cpp` is excluded
// under `MLX_DISABLE_METAL=1`). Keeping them here ensures CPU-only macOS builds
// link cleanly and decline fusion without touching `mlx_paged_stubs.cpp`.
extern "C" bool mlx_paged_prefill_scope_arm(
    mlx_array *, mlx_array *, int, int, int, int, int) {
  return false;
}
extern "C" bool mlx_paged_prefill_scope_arm_with_q_offset(
    mlx_array *, mlx_array *, int, int, int, int, int, int) {
  return false;
}
extern "C" int32_t mlx_paged_prefill_scope_disarm() { return 0; }
extern "C" bool mlx_qwen35_paged_qkv_prep_forward(
    mlx_array *, mlx_array *, mlx_array *, mlx_array *, mlx_array *,
    mlx_array *, mlx_array *, mlx_array *, mlx_array *, mlx_array *,
    int, int, int, int, int, int, float, float, float, uint32_t,
    mlx_array **out_q_staged, mlx_array **out_k_pool, mlx_array **out_v_pool,
    mlx_array **out_k_scale, mlx_array **out_v_scale) {
  if (out_q_staged) *out_q_staged = nullptr;
  if (out_k_pool) *out_k_pool = nullptr;
  if (out_v_pool) *out_v_pool = nullptr;
  if (out_k_scale) *out_k_scale = nullptr;
  if (out_v_scale) *out_v_scale = nullptr;
  return false;
}

namespace mlx::core::kquant {

int tiled_qmv_vector_limit(int, int) { return 0; }
int tiled_projection_splits(int, int) { return 1; }
bool tiled_projection_spread(const Stream&) { return false; }
bool tiled_tensor_op_tier(int, int, int, int, bool) { return false; }
bool lane_tier_available(Mode, int, int) { return false; }

bool store_epilogue_route(Mode, int, int, int) { return false; }

std::optional<array> quantized_matmul_epilogue(const array &, const array &,
                                               const array &, const array &,
                                               const array &, Mode,
                                               StoreEpilogue) {
  return std::nullopt;
}

void KQuantMatmulEpilogue::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[quantized_matmul] The K-quant store epilogue needs Metal.");
}

std::optional<array> quantized_matmul_lora_epilogue(
    const array &, const array &, const array &, const array &,
    const std::optional<array> &, const array &, const array &, Mode, bool,
    StreamOrDevice) {
  return std::nullopt;
}

std::optional<std::tuple<std::optional<array>, array, array>>
quantized_matmul_gelu_i8out(const array &, const array &, const array &,
                            const array &, const std::optional<array> &,
                            const std::optional<array> &,
                            const std::optional<array> &, Mode, bool,
                            StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulLoraEpilogue::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_lora_epilogue] Fused LoRA epilogue needs Metal.");
}

void KQuantMatmulGeluI8Out::eval_gpu(const std::vector<array> &,
                                     std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_gelu_i8out] Fused GELU INT8 emission needs Metal.");
}

std::optional<std::tuple<array, array, array>>
quantize_prefill_int8(const array &, StreamOrDevice) {
  return std::nullopt;
}

std::optional<array> quantized_matmul_int8(
    const array &, const array &, const array &, const array &, const array &,
    const array &, const std::optional<array> &, const Shape &, Mode, int,
    StreamOrDevice) {
  return std::nullopt;
}

void KQuantQuantizePrefillInt8::eval_gpu(const std::vector<array> &,
                                         std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_quantize_prefill_int8] INT8 prefill quantization needs Metal.");
}

void KQuantMatmulInt8::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_int8] INT8 prefill matmul needs Metal.");
}

bool q4k_matrix_nax_supported() { return false; }

bool matrix_nax_swiglu_supported(Mode) { return false; }

bool matrix_nax_swiglu_stacked_supported(Mode) { return false; }

std::optional<array> quantized_matmul_swiglu_stacked(
    const array &, const array &, const array &, const array &, Mode, bool,
    StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulSwigluStacked::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_swiglu_stacked] Fused stacked gate|up SwiGLU matmul "
      "needs Metal.");
}

std::optional<array> quantized_matmul_dual_matrix(
    const array &, const array &, const array &, const array &, Mode,
    const array &, const array &, const array &, Mode, StreamOrDevice) {
  return std::nullopt;
}

void KQuantDualMatmulMatrix::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_dual_matrix_matmul] Fused dual-quant matrix matmul needs "
      "Metal.");
}

std::optional<array> quantized_matmul_q4k_f32(
    const array &, const array &, const array &, const array &,
    StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulQ4KF32::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_f32] Q4_K FP32 matrix matmul needs Metal.");
}

std::optional<array> quantized_matmul_q4k_argmax(
    const array &, const array &, const array &, const array &, float,
    StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulQ4KArgmax::eval_gpu(const std::vector<array> &, array &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_argmax] Q4_K argmax matrix matmul needs Metal.");
}

std::optional<std::tuple<array, array, array>> quantized_matmul_q4k_topk64(
    const array &, const array &, const array &, const array &, int, int, float,
    uint32_t, uint32_t, StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulQ4KTopK64::eval_gpu(const std::vector<array> &,
                                     std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_q4k_topk64] Q4_K topk64 matrix matmul needs Metal.");
}

std::optional<std::tuple<array, array, array>>
quantized_matmul_int8_swiglu_i8out(
    const array &, const array &, const array &, const array &, const array &,
    const array &, const array &, const Shape &, Mode, StreamOrDevice) {
  return std::nullopt;
}

void KQuantMatmulInt8SwigluI8Out::eval_gpu(const std::vector<array> &,
                                           std::vector<array> &) {
  throw std::runtime_error(
      "[kquant_matmul_int8_swiglu_i8out] Fused SwiGLU INT8 emission needs "
      "Metal.");
}

} // namespace mlx::core::kquant

#endif
