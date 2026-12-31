#include "mlx_common.h"
#include "mlx_kquant.h"
#include "mlx_qwen4_precision.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#ifdef MLX_NODE_METAL_ENABLED
#include "metal/common/native_activations.h"
#include "metal/common/quantized.h"
#include "mlx/allocator.h"
#include "mlx/backend/gpu/copy.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/jit/includes.h"
#include "mlx/fast_primitives.h"
#include "mlx/primitives.h"
#include "mlx_metal_helpers.h"
#include "mlx_paged_metallib.h"
#endif

extern "C" int mlx_gpu_core_count();

namespace {

thread_local int qsa_failing_probes = 0;

#ifdef MLX_NODE_METAL_ENABLED
// A Flash Next page (Splash `QwenHybridLayout::kvLayout`, `SelectedBlocks`):
// K and V token-major, `[blocks, heads, block_size, dim]` (Splash
// `splash_kv_key_element`; `splash_kv_value_index` under `ValuesTokenMajor`),
// int8 with one f32 scale per (block, head, token) for each. The gathers
// return `bfloat16_t(float(q) * scale)` for int8, the bits of
// `dequantize_kv_rows`: an int8 page is defined over BF16 rows (Splash
// `splash_sparse_attention_tile` applies the scales inside attention).
bool token_major_page(const mlx::core::array &k, const mlx::core::array &v,
                      int heads, int dim, int block_size) {
  return k.ndim() == 4 && k.shape() == v.shape() && k.shape(1) == heads &&
         k.shape(2) == block_size && k.shape(3) == dim;
}

bool int8_page_scales_valid(const mlx::core::array &k,
                            const mlx::core::array &ks,
                            const mlx::core::array &vs, int dim) {
  return ks.dtype() == mlx::core::float32 &&
         vs.dtype() == mlx::core::float32 && ks.shape() == vs.shape() &&
         ks.size() * size_t(dim) == k.size();
}

// `load_vector` as upstream MLX computes it since ml-explore/mlx f8aaf49d4
// (#4516): the activation sum that folds the affine bias is accumulated in
// `U` (float), element by element for 8 bits and per group of eight for
// 5 bits, instead of adding the `T` (half) inputs together first. The
// vendored `kquant.h` keeps the older half-precision sum because the K-quant
// kernels and their goldens are built on it; this kernel must track MLX's
// own gather_qmv bit for bit, so it carries the current form.
static const char *kAffineLoadVectorFsum = R"(
template <typename T, typename U, int values_per_thread, int bits>
inline U load_vector_fsum(const device T* x, thread U* x_thread) {
  static_assert(bits == 5 || bits == 8, "affine expert GEMV supports 5 and 8 bits");
  U sum = 0;
  if (bits == 5) {
    for (int i = 0; i < values_per_thread; i += 8) {
      sum += U(x[i]) + U(x[i + 1]) + U(x[i + 2]) + U(x[i + 3]) + U(x[i + 4]) +
          U(x[i + 5]) + U(x[i + 6]) + U(x[i + 7]);
      x_thread[i] = x[i];
      x_thread[i + 1] = x[i + 1] / 32.0f;
      x_thread[i + 2] = x[i + 2] / 4.0f;
      x_thread[i + 3] = x[i + 3] / 128.0f;
      x_thread[i + 4] = x[i + 4] / 16.0f;
      x_thread[i + 5] = x[i + 5] / 2.0f;
      x_thread[i + 6] = x[i + 6] / 64.0f;
      x_thread[i + 7] = x[i + 7] / 8.0f;
    }
  } else {
    for (int i = 0; i < values_per_thread; i++) {
      sum += x[i];
      x_thread[i] = x[i];
    }
  }
  return sum;
}
)";

// mlx-vlm's indexed sparse attention (qsa_kernel.py). `selected` rows are
// sorted block ids with -1 for unused picks; each row also attends its
// incomplete block up to `query_ends`. Q_LEN and the key length are runtime
// shapes so chunk length and context never select a new Metal library.
//
// The threadgroup is 32 SIMD groups of 32 lanes: lane j owns dims 8j..8j+7
// and SIMD group g walks keys g, g + 32, ...; a pipeline that cannot hold it
// cannot run the kernel.
constexpr int kQsaThreads = 1024;
constexpr int kQsaSimdWidth = 32;

bool qsa_inputs_valid(const array &q, const array &k, const array &v,
                      const array &sel, const array &ends, int block_size) {
  // One SIMD group per incomplete-block token, 32 per threadgroup.
  return block_size > 0 && block_size <= 33 && q.ndim() == 4 &&
         k.ndim() == 4 && k.shape() == v.shape() &&
         (q.dtype() == mlx::core::bfloat16 ||
          q.dtype() == mlx::core::float16) &&
         k.dtype() == q.dtype() && v.dtype() == q.dtype() &&
         k.shape(0) == q.shape(0) && k.shape(3) == q.shape(3) &&
         q.shape(3) % 32 == 0 && k.shape(1) > 0 &&
         q.shape(1) % k.shape(1) == 0 && sel.ndim() == 3 &&
         sel.dtype() == mlx::core::int32 && sel.shape(0) == q.shape(0) &&
         sel.shape(1) == q.shape(2) && sel.shape(2) > 0 && ends.ndim() == 2 &&
         ends.dtype() == mlx::core::int32 && ends.shape(0) == q.shape(0) &&
         ends.shape(1) == q.shape(2);
}

array qsa_kernel_output(const array &q, const array &k, const array &v,
                        const array &sel, const array &ends, float scale,
                        int block_size, int heads_per_group) {
  const int heads = q.shape(1), kv_heads = k.shape(1), topk = sel.shape(2);
  const int gqa = heads / kv_heads;
  const int head_groups = (gqa + heads_per_group - 1) / heads_per_group;
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_qsa_attention",
      {"queries", "keys", "values", "block_indices", "query_ends", "scale"},
      {"out"},
#include "metal/qwen4/qsa_attention.metal.inc"
  );
  return kernel(
      {q, k, v, sel, ends, array(scale, mlx::core::float32)}, {q.shape()},
      {q.dtype()},
      {kQsaThreads, int(q.shape(0)) * kv_heads * head_groups * int(q.shape(2)),
       1},
      {kQsaThreads, 1, 1},
      {{"T", q.dtype()},
       {"D_SIZE", int(q.shape(3))},
       {"NUM_Q_HEADS", heads},
       {"NUM_KV_HEADS", kv_heads},
       {"GQA_FACTOR", gqa},
       {"BLOCK_SIZE", block_size},
       {"TOPK_BLOCKS", topk},
       {"SELECTED_LENGTH", topk * block_size},
       {"HEADS", heads_per_group}},
      std::nullopt, false,
      mlx::core::default_stream(mlx::core::Device::gpu))[0];
}

// maxTotalThreadsPerThreadgroup of the exact pipeline CustomKernel::eval_gpu
// runs for `output` (same library key, so the compile is shared), built
// without evaluating anything; 0 when it cannot be built or its SIMD width
// is not 32. The key covers dtype, head dim, every template constant and the
// input address spaces, so one inspected pipeline serves every later call of
// a geometry.
int qsa_pipeline_threads(const array &output) {
  static std::mutex mutex;
  static std::unordered_map<std::string, int> cache;
  if (!output.has_primitive())
    return 0;
  auto *custom =
      dynamic_cast<mlx::core::fast::CustomKernel *>(&output.primitive());
  if (!custom)
    return 0;
  const auto state = custom->state();
  const auto &name = std::get<0>(state);
  const auto &source = std::get<1>(state);
  const auto source_hash = std::get<2>(state);
  const auto compile_options = std::get<11>(state);
  char key_suffix[48];
  std::snprintf(key_suffix, sizeof(key_suffix), "_%zx_%d", source_hash,
                compile_options);
  const std::string key = name + key_suffix;
  std::lock_guard<std::mutex> lock(mutex);
  if (auto found = cache.find(key); found != cache.end())
    return found->second;
  int threads = 0;
  try {
    if (qsa_failing_probes > 0) {
      --qsa_failing_probes;
      throw std::runtime_error("injected pipeline probe failure");
    }
    auto &device = mlx::core::metal::device(custom->stream().device);
    auto *library = device.get_library(
        key, mlx::core::fast::CompileOptions(compile_options),
        [&source] { return mlx::core::metal::utils() + source; });
    auto *pipeline = device.get_kernel(name, library);
    if (pipeline->threadExecutionWidth() == kQsaSimdWidth &&
        pipeline->staticThreadgroupMemoryLength() <=
            device.mtl_device()->maxThreadgroupMemoryLength())
      threads = int(pipeline->maxTotalThreadsPerThreadgroup());
  } catch (const std::exception &e) {
    // Not cached: a failed compile must not disable the kernel until restart.
    std::cerr << "Qwen4 sparse attention: pipeline " << key << ": "
              << e.what() << std::endl;
    return 0;
  }
  if (threads < kQsaThreads)
    std::cerr << "Qwen4 sparse attention: pipeline " << key << " holds "
              << threads << " threads per threadgroup, needs " << kQsaThreads
              << std::endl;
  cache.emplace(key, threads);
  return threads;
}

// Port of mlxfast TrackFastKernels2.gatedRMSSource (8981cef5). Retain our
// checkpoint's F32 norm scale and single BF16 rounding after normalization.
std::vector<array> qwen4_gdn_norm_port(const std::vector<array> &a) {
  static auto kernel = mlx::core::fast::metal_kernel(
      "qwen4_prefill_gdn_norm", {"y", "proj", "w", "eps"}, {"out"}, R"(
    constexpr int N_READS = 4;
    const uint lid = thread_position_in_threadgroup.x;
    const uint hv = thread_position_in_grid.y;
    const uint row = thread_position_in_grid.z;
    const uint base = (row * HV + hv) * 128;
    float thread_x[N_READS];
    float acc = 0.0f;
    for (int i = 0; i < N_READS; ++i) {
      thread_x[i] = float(T(y[base + lid * N_READS + i]));
      // The unfused source rounds square before the sum; prevent an FMA.
      volatile float squared = thread_x[i] * thread_x[i];
      acc = squared + acc;
    }
    acc = simd_sum(acc);
    const float denom = metal::precise::sqrt(acc / 128.0f + eps);
    for (int i = 0; i < N_READS; ++i) {
      const uint d = lid * N_READS + i;
      T n = T((thread_x[i] / denom) * w[d]);
      const float z = float(proj[base + d]);
      const auto s = 1 / (1 + metal::exp(metal::abs(z)));
      const float g = z < 0 ? s : 1 - s;
      out[base + d] = T(g * float(n));
    }
  )");
  return kernel(a, {a[0].shape()}, {mlx::core::bfloat16},
                {32, a[0].shape(2), a[0].shape(1)}, {32, 1, 1},
                {{"T", mlx::core::bfloat16}, {"HV", a[0].shape(2)}},
                std::nullopt, false,
                mlx::core::default_stream(mlx::core::Device::gpu));
}
// Shared router kernel source for singleton (MULTI_ROW=false) and prefill
// (MULTI_ROW=true) dispatch.
static const char *kQwen4RoutesSource =
#include "metal/qwen4/routes.metal.inc"
    ;

// Flat enum-indexed prebuilt pipeline & metallib capability cache for Qwen4 AOT
// Metal kernels (zero per-dispatch std::string, unordered_map, mutex, or ObjC calls).
enum class Qwen4AotKernel : uint8_t {
  // Decode ops
  InjectNormBf16 = 0,
  HcDownActQ8SplitkSimd,
  HcDownInjectTiled64Nax,
  HcDownInjectTiled64,
  HcDownInjectTiled64C4,
  HcDownInjectRowmajor,
  InjectNormHcDownInjectTiled64,
  InjectNormHcDownInjectTiled64C4,
  InjectNormHcDownInjectRowmajor,
  HcInjectScaleBf16,
  HcPrefillPrologueBf16,
  SmallDenseBf16OutF32,
  SmallDenseBf16OutBf16,
  GdnAbProjF32,
  MoeRouterProjF32,
  MoeRouterProjF32M16,
  MoeRouterProjF32M24,
  MoeRouteSelectE256,
  MoeRouteSelectE512,
  StreamMeanBf16,
  // LM head
  LmHeadQ8Stage1Simd,
  LmHeadQ8Stage1NaxM8,
  LmHeadQ8Stage1Nax,
  LmHeadQ8Stage1NaxM24,
  LmHeadQ8Stage1NaxM32,
  LmHeadQ6kStage1Simd,
  LmHeadQ6kStage1Nax,
  LmHeadArgmaxStage2,
  // Paged indexer
  PagedIndexerScoreNax,
  PagedIndexerScoreNaxM16,
  PagedIndexerScoreNaxQres,
  PagedIndexerScoreNaxM16Qres,
  PagedIndexerScoreNaxM16QresV2,
  PagedIndexerScoreSimd,
  PagedIndexerScoreNaxFp8,
  PagedIndexerScoreNaxM16Fp8,
  PagedIndexerScoreNaxQresFp8,
  PagedIndexerScoreNaxM16QresFp8,
  PagedIndexerScoreNaxM16QresFp8V2,
  PagedIndexerScoreSimdFp8,
  PagedIndexerScoreSimdResident,
  PagedIndexerScoreSimdResidentFp8,
  PagedIndexerScoreNaxResident,
  PagedIndexerScoreNaxResidentFp8,
  PagedIndexerSelectRadix11,
  PagedIndexerSelectRadix11Scores,
  PagedIndexerSelectRadix11Part,
  PagedIndexerSelectRadix11Merge,
  PagedIndexerSelectRadix11Resident,
  PagedIndexerSelectRadix11ResidentPart,
  PagedIndexerSelectRadix11ResidentMerge,
  PagedIndexerBiasResidentScores,
  MergeSparseTreeTopk,
  // Paged QSA split-K & reduce
  PagedQsaSplitkD128H2Bf16,
  PagedQsaSplitkD128H2Bf16Gated,
  PagedQsaSplitkD128H2Q8,
  PagedQsaSplitkD128H2Q8Gated,
  PagedQsaSplitkH2Bf16,
  PagedQsaSplitkH2Bf16Gated,
  PagedQsaSplitkH2Q8,
  PagedQsaSplitkH2Q8Gated,
  PagedQsaSplitkH4Bf16,
  PagedQsaSplitkH4Bf16Gated,
  PagedQsaSplitkH4Q8,
  PagedQsaSplitkH4Q8Gated,
  PagedQsaReduce,
  PagedQsaReduceGated,
  // Paged QSA 32-SG
  PagedQsaD128Bf16H1,
  PagedQsaD128Bf16H1Gated,
  PagedQsaD128Bf16H2,
  PagedQsaD128Bf16H2Gated,
  PagedQsaD128Int8H1,
  PagedQsaD128Int8H1Gated,
  PagedQsaD128Int8H2,
  PagedQsaD128Int8H2Gated,
  PagedQsaD256Bf16H1,
  PagedQsaD256Bf16H1Gated,
  PagedQsaD256Bf16H2,
  PagedQsaD256Bf16H2Gated,
  PagedQsaD256Int8H1,
  PagedQsaD256Int8H1Gated,
  PagedQsaD256Int8H2,
  PagedQsaD256Int8H2Gated,
  Count,
};

constexpr const char *qwen4_aot_kernel_symbol(Qwen4AotKernel k) {
  switch (k) {
    case Qwen4AotKernel::InjectNormBf16: return "qwen4_inject_norm_bf16";
    case Qwen4AotKernel::HcDownActQ8SplitkSimd: return "qwen4_hc_down_act_q8_splitk_simd";
    case Qwen4AotKernel::HcDownInjectTiled64Nax: return "qwen4_hc_down_inject_tiled64_nax";
    case Qwen4AotKernel::HcDownInjectTiled64: return "qwen4_hc_down_inject_tiled64";
    case Qwen4AotKernel::HcDownInjectTiled64C4: return "qwen4_hc_down_inject_tiled64_c4";
    case Qwen4AotKernel::HcDownInjectRowmajor: return "qwen4_hc_down_inject_rowmajor";
    case Qwen4AotKernel::InjectNormHcDownInjectTiled64: return "qwen4_inject_norm_hc_down_inject_tiled64";
    case Qwen4AotKernel::InjectNormHcDownInjectTiled64C4: return "qwen4_inject_norm_hc_down_inject_tiled64_c4";
    case Qwen4AotKernel::InjectNormHcDownInjectRowmajor: return "qwen4_inject_norm_hc_down_inject_rowmajor";
    case Qwen4AotKernel::HcInjectScaleBf16: return "qwen4_hc_inject_scale_bf16";
    case Qwen4AotKernel::HcPrefillPrologueBf16: return "qwen4_hc_prefill_prologue_bf16";
    case Qwen4AotKernel::SmallDenseBf16OutF32: return "qwen4_small_dense_bf16_out_f32";
    case Qwen4AotKernel::SmallDenseBf16OutBf16: return "qwen4_small_dense_bf16_out_bf16";
    case Qwen4AotKernel::GdnAbProjF32: return "qwen4_gdn_ab_proj_f32";
    case Qwen4AotKernel::MoeRouterProjF32: return "qwen4_moe_router_proj_f32";
    case Qwen4AotKernel::MoeRouterProjF32M16: return "qwen4_moe_router_proj_f32_m16";
    case Qwen4AotKernel::MoeRouterProjF32M24: return "qwen4_moe_router_proj_f32_m24";
    case Qwen4AotKernel::MoeRouteSelectE256: return "qwen4_moe_route_select_e256";
    case Qwen4AotKernel::MoeRouteSelectE512: return "qwen4_moe_route_select_e512";
    case Qwen4AotKernel::StreamMeanBf16: return "qwen4_stream_mean_bf16";
    case Qwen4AotKernel::LmHeadQ8Stage1Simd: return "qwen4_lm_head_q8_argmax_stage1_simd";
    case Qwen4AotKernel::LmHeadQ8Stage1NaxM8: return "qwen4_lm_head_q8_argmax_stage1_nax_m8";
    case Qwen4AotKernel::LmHeadQ8Stage1Nax: return "qwen4_lm_head_q8_argmax_stage1_nax";
    case Qwen4AotKernel::LmHeadQ8Stage1NaxM24: return "qwen4_lm_head_q8_argmax_stage1_nax_m24";
    case Qwen4AotKernel::LmHeadQ8Stage1NaxM32: return "qwen4_lm_head_q8_argmax_stage1_nax_m32";
    case Qwen4AotKernel::LmHeadQ6kStage1Simd: return "qwen4_lm_head_q6k_t64_argmax_stage1_simd";
    case Qwen4AotKernel::LmHeadQ6kStage1Nax: return "qwen4_lm_head_q6k_t64_argmax_stage1_nax";
    case Qwen4AotKernel::LmHeadArgmaxStage2: return "qwen4_lm_head_argmax_stage2";
    case Qwen4AotKernel::PagedIndexerScoreNax: return "qwen4_paged_indexer_score_nax";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16: return "qwen4_paged_indexer_score_nax_m16";
    case Qwen4AotKernel::PagedIndexerScoreNaxQres: return "qwen4_paged_indexer_score_nax_qres";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16Qres: return "qwen4_paged_indexer_score_nax_m16_qres";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16QresV2: return "qwen4_paged_indexer_score_nax_m16_qres_v2";
    case Qwen4AotKernel::PagedIndexerScoreSimd: return "qwen4_paged_indexer_score_simd";
    case Qwen4AotKernel::PagedIndexerScoreNaxFp8: return "qwen4_paged_indexer_score_nax_fp8";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16Fp8: return "qwen4_paged_indexer_score_nax_m16_fp8";
    case Qwen4AotKernel::PagedIndexerScoreNaxQresFp8: return "qwen4_paged_indexer_score_nax_qres_fp8";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8: return "qwen4_paged_indexer_score_nax_m16_qres_fp8";
    case Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8V2: return "qwen4_paged_indexer_score_nax_m16_qres_fp8_v2";
    case Qwen4AotKernel::PagedIndexerScoreSimdFp8: return "qwen4_paged_indexer_score_simd_fp8";
    case Qwen4AotKernel::PagedIndexerScoreSimdResident: return "qwen4_paged_indexer_score_simd_resident";
    case Qwen4AotKernel::PagedIndexerScoreSimdResidentFp8: return "qwen4_paged_indexer_score_simd_resident_fp8";
    case Qwen4AotKernel::PagedIndexerScoreNaxResident: return "qwen4_paged_indexer_score_nax_resident";
    case Qwen4AotKernel::PagedIndexerScoreNaxResidentFp8: return "qwen4_paged_indexer_score_nax_resident_fp8";
    case Qwen4AotKernel::PagedIndexerSelectRadix11: return "qwen4_paged_indexer_select_radix11";
    case Qwen4AotKernel::PagedIndexerSelectRadix11Scores: return "qwen4_paged_indexer_select_radix11_scores";
    case Qwen4AotKernel::PagedIndexerSelectRadix11Part: return "qwen4_paged_indexer_select_radix11_part";
    case Qwen4AotKernel::PagedIndexerSelectRadix11Merge: return "qwen4_paged_indexer_select_radix11_merge";
    case Qwen4AotKernel::PagedIndexerSelectRadix11Resident: return "qwen4_paged_indexer_select_radix11_resident";
    case Qwen4AotKernel::PagedIndexerSelectRadix11ResidentPart: return "qwen4_paged_indexer_select_radix11_resident_part";
    case Qwen4AotKernel::PagedIndexerSelectRadix11ResidentMerge: return "qwen4_paged_indexer_select_radix11_resident_merge";
    case Qwen4AotKernel::PagedIndexerBiasResidentScores: return "qwen4_paged_indexer_bias_resident_scores";
    case Qwen4AotKernel::MergeSparseTreeTopk: return "qwen4_merge_sparse_tree_topk";
    case Qwen4AotKernel::PagedQsaSplitkD128H2Bf16: return "qwen4_paged_qsa_attn_splitk_d128_h2_bf16";
    case Qwen4AotKernel::PagedQsaSplitkD128H2Bf16Gated: return "qwen4_paged_qsa_attn_splitk_d128_h2_bf16_gated";
    case Qwen4AotKernel::PagedQsaSplitkD128H2Q8: return "qwen4_paged_qsa_attn_splitk_d128_h2_q8";
    case Qwen4AotKernel::PagedQsaSplitkD128H2Q8Gated: return "qwen4_paged_qsa_attn_splitk_d128_h2_q8_gated";
    case Qwen4AotKernel::PagedQsaSplitkH2Bf16: return "qwen4_paged_qsa_attn_splitk_h2_bf16";
    case Qwen4AotKernel::PagedQsaSplitkH2Bf16Gated: return "qwen4_paged_qsa_attn_splitk_h2_bf16_gated";
    case Qwen4AotKernel::PagedQsaSplitkH2Q8: return "qwen4_paged_qsa_attn_splitk_h2_q8";
    case Qwen4AotKernel::PagedQsaSplitkH2Q8Gated: return "qwen4_paged_qsa_attn_splitk_h2_q8_gated";
    case Qwen4AotKernel::PagedQsaSplitkH4Bf16: return "qwen4_paged_qsa_attn_splitk_h4_bf16";
    case Qwen4AotKernel::PagedQsaSplitkH4Bf16Gated: return "qwen4_paged_qsa_attn_splitk_h4_bf16_gated";
    case Qwen4AotKernel::PagedQsaSplitkH4Q8: return "qwen4_paged_qsa_attn_splitk_h4_q8";
    case Qwen4AotKernel::PagedQsaSplitkH4Q8Gated: return "qwen4_paged_qsa_attn_splitk_h4_q8_gated";
    case Qwen4AotKernel::PagedQsaReduce: return "qwen4_paged_qsa_attn_reduce";
    case Qwen4AotKernel::PagedQsaReduceGated: return "qwen4_paged_qsa_attn_reduce_gated";
    case Qwen4AotKernel::PagedQsaD128Bf16H1: return "qwen4_paged_qsa_attn_d128_bf16_h1";
    case Qwen4AotKernel::PagedQsaD128Bf16H1Gated: return "qwen4_paged_qsa_attn_d128_bf16_h1_gated";
    case Qwen4AotKernel::PagedQsaD128Bf16H2: return "qwen4_paged_qsa_attn_d128_bf16_h2";
    case Qwen4AotKernel::PagedQsaD128Bf16H2Gated: return "qwen4_paged_qsa_attn_d128_bf16_h2_gated";
    case Qwen4AotKernel::PagedQsaD128Int8H1: return "qwen4_paged_qsa_attn_d128_int8_h1";
    case Qwen4AotKernel::PagedQsaD128Int8H1Gated: return "qwen4_paged_qsa_attn_d128_int8_h1_gated";
    case Qwen4AotKernel::PagedQsaD128Int8H2: return "qwen4_paged_qsa_attn_d128_int8_h2";
    case Qwen4AotKernel::PagedQsaD128Int8H2Gated: return "qwen4_paged_qsa_attn_d128_int8_h2_gated";
    case Qwen4AotKernel::PagedQsaD256Bf16H1: return "qwen4_paged_qsa_attn_d256_bf16_h1";
    case Qwen4AotKernel::PagedQsaD256Bf16H1Gated: return "qwen4_paged_qsa_attn_d256_bf16_h1_gated";
    case Qwen4AotKernel::PagedQsaD256Bf16H2: return "qwen4_paged_qsa_attn_d256_bf16_h2";
    case Qwen4AotKernel::PagedQsaD256Bf16H2Gated: return "qwen4_paged_qsa_attn_d256_bf16_h2_gated";
    case Qwen4AotKernel::PagedQsaD256Int8H1: return "qwen4_paged_qsa_attn_d256_int8_h1";
    case Qwen4AotKernel::PagedQsaD256Int8H1Gated: return "qwen4_paged_qsa_attn_d256_int8_h1_gated";
    case Qwen4AotKernel::PagedQsaD256Int8H2: return "qwen4_paged_qsa_attn_d256_int8_h2";
    case Qwen4AotKernel::PagedQsaD256Int8H2Gated: return "qwen4_paged_qsa_attn_d256_int8_h2_gated";
    case Qwen4AotKernel::Count: return "";
  }
  return "";
}

constexpr const char *qwen4_aot_kernel_family(Qwen4AotKernel k) {
  const uint8_t v = static_cast<uint8_t>(k);
  if (v <= static_cast<uint8_t>(Qwen4AotKernel::StreamMeanBf16)) {
    return "decode_ops";
  }
  if (v <= static_cast<uint8_t>(Qwen4AotKernel::LmHeadArgmaxStage2)) {
    return "lm_head";
  }
  if (v <= static_cast<uint8_t>(Qwen4AotKernel::MergeSparseTreeTopk)) {
    return "paged_indexer";
  }
  return "paged_qsa";
}

struct Qwen4AotCaps {
  static constexpr size_t kCount = static_cast<size_t>(Qwen4AotKernel::Count);
  std::array<bool, kCount> has_kernel{};
  bool nax_hw = false;
  bool apple10 = false;

  bool has(Qwen4AotKernel k) const {
    return has_kernel[static_cast<size_t>(k)];
  }
};

const Qwen4AotCaps &get_qwen4_aot_caps(mlx::core::metal::Device &d) {
  thread_local const MTL::Library *cached_lib = nullptr;
  thread_local const void *cached_dev = nullptr;
  thread_local Qwen4AotCaps caps{};
  MTL::Library *lib = nullptr;
  try {
    lib = mlx::core::fast::paged::get_paged_attn_library(d);
  } catch (const std::exception &) {
    lib = nullptr;
  }
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_lib == lib && cached_dev == cur_dev) {
    return caps;
  }
  caps = {};
  caps.nax_hw = mlx::core::metal::is_nax_available() && d.get_architecture_gen() >= 17;
  caps.apple10 = mlx::core::metal_helpers::supports_apple10_cached(d);
  if (lib) {
    if (auto *names = lib->functionNames()) {
      for (NS::UInteger i = 0; i < names->count(); ++i) {
        auto *name = names->object<NS::String>(i);
        if (!name) continue;
        const char *s = name->utf8String();
        for (size_t k = 0; k < Qwen4AotCaps::kCount; ++k) {
          if (!caps.has_kernel[k] &&
              std::strcmp(s, qwen4_aot_kernel_symbol(static_cast<Qwen4AotKernel>(k))) == 0) {
            caps.has_kernel[k] = true;
            break;
          }
        }
      }
    }
  }
  cached_lib = lib;
  cached_dev = cur_dev;
  return caps;
}

struct Qwen4AotPipeEntry {
  MTL::ComputePipelineState *pipe = nullptr;
  uint32_t max_tg_threads = 0u;
  uint32_t simd_width = 0u;
  bool initialized = false;
};

const Qwen4AotPipeEntry &get_qwen4_aot_pipe_entry(
    mlx::core::metal::Device &d, Qwen4AotKernel k) {
  static constexpr size_t kCount = static_cast<size_t>(Qwen4AotKernel::Count);
  thread_local const void *cached_dev = nullptr;
  thread_local std::array<Qwen4AotPipeEntry, kCount> cache{};
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto &entry = cache[static_cast<size_t>(k)];
  if (!entry.initialized) {
    auto *pipe = mlx::core::fast::paged::get_prebuilt_kernel(
        d, "qwen4_aot", qwen4_aot_kernel_family(k), qwen4_aot_kernel_symbol(k));
    entry.pipe = pipe;
    if (pipe) {
      entry.max_tg_threads =
          static_cast<uint32_t>(pipe->maxTotalThreadsPerThreadgroup());
      entry.simd_width = static_cast<uint32_t>(pipe->threadExecutionWidth());
    }
    entry.initialized = true;
  }
  return entry;
}

const Qwen4AotPipeEntry &try_get_qwen4_aot_pipe_entry(
    mlx::core::metal::Device &d, Qwen4AotKernel k) noexcept {
  static constexpr size_t kCount = static_cast<size_t>(Qwen4AotKernel::Count);
  thread_local const void *cached_dev = nullptr;
  thread_local std::array<Qwen4AotPipeEntry, kCount> cache{};
  const void *cur_dev = static_cast<const void *>(d.mtl_device());
  if (cached_dev != cur_dev) {
    cache = {};
    cached_dev = cur_dev;
  }
  auto &entry = cache[static_cast<size_t>(k)];
  if (entry.initialized) {
    return entry;
  }
  if (!get_qwen4_aot_caps(d).has(k)) {
    entry.pipe = nullptr;
    entry.initialized = true;
    return entry;
  }
  try {
    entry = get_qwen4_aot_pipe_entry(d, k);
  } catch (const std::exception &) {
    entry.pipe = nullptr;
    entry.initialized = true;
  }
  return entry;
}

inline uint32_t floor_pow2_u32(size_t n) {
  if (n < 32u) return 32u;
  uint32_t p = 32u;
  while (size_t(p) * 2u <= n && p < 1024u) {
    p *= 2u;
  }
  return p;
}

inline bool qwen4_nax_hw_enabled(mlx::core::metal::Device &d) {
  return get_qwen4_aot_caps(d).nax_hw;
}

inline bool qwen4_nax_enabled(mlx::core::metal::Device &d) {
  return !mlx::core::qwen4_precision::nax_disabled() &&
         qwen4_nax_hw_enabled(d);
}

inline mlx::core::array zero_budget_alias(const mlx::core::array &arr) {
  mlx::core::array view(mlx::core::Shape{0}, arr.dtype(), nullptr, {});
  view.copy_shared_buffer(arr, mlx::core::Strides{1}, arr.flags(),
                          /*data_size=*/0, /*offset=*/0);
  return view;
}

struct Qwen4InjectNormParams {
  uint32_t rows;
  uint32_t hidden;
  uint32_t hc;
  uint32_t num_sgs;
  float eps;
  uint32_t has_branch;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Qwen4InjectNormParams) == 32, "Qwen4InjectNormParams ABI");

class Qwen4InjectNorm final : public mlx::core::fast::Custom {
public:
  Qwen4InjectNorm(mlx::core::Stream s, float eps, bool has_branch = true)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Qwen4InjectNorm has no fallback");
               }),
        eps_(eps),
        has_branch_(has_branch) {}

  DEFINE_NAME(Qwen4InjectNorm)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4InjectNorm &>(other);
    return eps_ == o.eps_ && has_branch_ == o.has_branch_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    if (has_branch_) {
      return {inputs[0].shape(), inputs[0].shape()};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4InjectNorm requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4InjectNorm is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }
    const uint32_t rows = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t hc = 4u;
    const uint32_t hidden = static_cast<uint32_t>(bound[0].shape(2)) / hc;
    const uint32_t num_slices = (hidden + 127u) / 128u;
    const auto &pipe_entry =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::InjectNormBf16);
    const uint32_t max_sgs = std::max<uint32_t>(1u, pipe_entry.max_tg_threads / 32u);
    const uint32_t desired_sgs = (rows <= 8u)
        ? std::min(num_slices, 20u)
        : (rows <= 16u ? std::min(num_slices, 16u) : std::min(num_slices, 4u));
    const uint32_t num_sgs = std::min(desired_sgs, max_sgs);
    const Qwen4InjectNormParams params{
        rows, hidden, hc, num_sgs, eps_, has_branch_ ? 1u : 0u, 0u, 0u};
    const uint32_t dummy_u32 = 0u;
    enc.set_compute_pipeline_state(pipe_entry.pipe);
    enc.set_input_array(bound[0], 0);
    if (has_branch_) {
      enc.set_input_array(bound[1], 1);
      enc.set_input_array(bound[2], 2);
      enc.set_input_array(zero_budget_alias(bound[3]), 3);
      enc.set_output_array(outputs[0], 4);
      enc.set_output_array(outputs[1], 5);
    } else {
      enc.set_bytes(dummy_u32, 1);
      enc.set_bytes(dummy_u32, 2);
      enc.set_input_array(zero_budget_alias(bound[1]), 3);
      enc.set_bytes(dummy_u32, 4);
      enc.set_output_array(outputs[0], 5);
    }
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size(1u, hc, rows),
                              MTL::Size(size_t(num_sgs) * 32u, 1u, 1u));
  }

private:
  float eps_;
  bool has_branch_;
};

// AOT norm-only path (zero JIT) retaining exact `group_rms_norm.metal.inc`
// bit-for-bit arithmetic and existing row-window admission rules.
mlx_array *qwen4_hyper_norm(mlx_array *x, mlx_array *w, double eps,
                            bool decode) {
  try {
    if (!x || !w || !std::isfinite(eps) || eps <= 0)
      return nullptr;
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu))
      return nullptr;
    const auto &input = *reinterpret_cast<array *>(x);
    const auto &weight = *reinterpret_cast<array *>(w);
    if (input.ndim() != 3 || input.shape(0) != 1 ||
        input.shape(1) < (decode ? 1 : 9) ||
        input.shape(1) > (decode ? 8 : 4096) ||
        input.dtype() != mlx::core::bfloat16 ||
        weight.dtype() != mlx::core::float32)
      return nullptr;
    const int width = input.shape(2);
    if (width <= 0 || width > 16384 || (width % 512) != 0 ||
        weight.size() != static_cast<size_t>(width))
      return nullptr;
    auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4InjectNorm>(
        gpu_stream, float(eps), /*has_branch=*/false);
    auto res = array::make_arrays(
        {input.shape()}, {mlx::core::bfloat16}, prim,
        {input, reshape(weight, {width})});
    return reinterpret_cast<mlx_array *>(new array(std::move(res[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 AOT prefill normalization: " << e.what() << std::endl;
  }
  return nullptr;
}
#endif

}  // namespace

namespace mlx_node_internal {

std::optional<mlx::core::array>
qwen4_gdn_norm_port_metal(const std::vector<mlx::core::array> &a) {
#ifdef MLX_NODE_METAL_ENABLED
  static auto port = mlx::core::compile(qwen4_gdn_norm_port);
  return port(a)[0];
#else
  (void)a;
  return std::nullopt;
#endif
}

}  // namespace mlx_node_internal

extern "C" {

// Singleton only: wider reductions use a different operation schedule.
bool mlx_qwen4_singleton_routes(mlx_array *logits, mlx_array **ids,
                                mlx_array **scores) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!logits || !ids || !scores)
      return false;
    const auto &x = *reinterpret_cast<array *>(logits);
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) != 1 ||
        (x.shape(2) != 512 && x.shape(2) != 256) ||
        (x.dtype() != mlx::core::bfloat16 && x.dtype() != mlx::core::float32))
      return false;
    static auto graph = [](const std::vector<array> &in) {
        const auto &x = in[0];
        const int e = x.shape(2);
        const int top_k = (e == 256) ? 8 : 10;
        static auto kernel = mlx::core::fast::metal_kernel(
            "qwen4_singleton_routes", {"logits"}, {"ids", "scores"},
            kQwen4RoutesSource);
        return kernel({x}, {{1, 1, top_k}, {1, 1, top_k}},
                      {mlx::core::uint32, x.dtype()}, {128, 1, 1}, {128, 1, 1},
                      {{"T", x.dtype()},
                       {"MULTI_ROW", false},
                       {"E", e},
                       {"TOP_K", top_k}},
                      std::nullopt, false,
                      mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result = compiled({x});
    auto i = std::make_unique<array>(std::move(result[0]));
    auto p = std::make_unique<array>(std::move(result[1]));
    *ids = reinterpret_cast<mlx_array *>(i.release());
    *scores = reinterpret_cast<mlx_array *>(p.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 singleton routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)logits;
  (void)ids;
  (void)scores;
  return false;
#endif
}

// TrackFastMoE.route: one independent threadgroup per row, from a single
// verify row up to a prefill window. Preserve this checkpoint's
// probability-first selection and normalization.
bool mlx_qwen4_prefill_routes(mlx_array *logits, mlx_array **ids,
                              mlx_array **scores) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!logits || !ids || !scores)
      return false;
    const auto &x = *reinterpret_cast<array *>(logits);
    if ((x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
         x.shape(1) > 4096 || (x.shape(2) != 512 && x.shape(2) != 256)) ||
        (x.dtype() != mlx::core::bfloat16 && x.dtype() != mlx::core::float32))
      return false;
    static auto graph = [](const std::vector<array> &in) {
        const auto &x = in[0];
        static auto kernel = mlx::core::fast::metal_kernel(
            "qwen4_prefill_routes", {"logits"}, {"ids", "scores"},
            kQwen4RoutesSource);
        const int rows = x.shape(1);
        const int e = x.shape(2);
        const int top_k = (e == 256) ? 8 : 10;
        return kernel({x}, {{1, rows, top_k}, {1, rows, top_k}},
                      {mlx::core::uint32, x.dtype()}, {128, rows, 1}, {128, 1, 1},
                      {{"T", x.dtype()},
                       {"MULTI_ROW", true},
                       {"E", e},
                       {"TOP_K", top_k}},
                      std::nullopt, false,
                      mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto result = compiled({x});
    auto i = std::make_unique<array>(std::move(result[0]));
    auto p = std::make_unique<array>(std::move(result[1]));
    *ids = reinterpret_cast<mlx_array *>(i.release());
    *scores = reinterpret_cast<mlx_array *>(p.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 prefill routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)logits;
  (void)ids;
  (void)scores;
  return false;
#endif
}

// TrackFastPLE.convSource, adapted to the local F32 tap products and BF16
// boundary. Keep SiLU/residual in their existing graph to preserve rounding.
mlx_array *mlx_qwen4_prefill_ple_conv(mlx_array *full, mlx_array *weight) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!full || !weight)
      return nullptr;
    const auto &x = *reinterpret_cast<array *>(full);
    const auto &w = *reinterpret_cast<array *>(weight);
    if (x.ndim() != 2 || x.shape(0) < 18 || x.shape(0) > 4105 ||
        x.dtype() != mlx::core::bfloat16 ||
        w.dtype() != mlx::core::float32)
      return nullptr;
    const int width = x.shape(1);
    if (width <= 0 || width > 16384 || (width % 256) != 0 ||
        w.shape() != mlx::core::Shape{width, 4})
      return nullptr;
    static auto graph = [](const std::vector<array> &a) {
      int rows = a[0].shape(0) - 9;
      int w_dim = a[0].shape(1);
      static auto kernel = mlx::core::fast::metal_kernel(
          "qwen4_prefill_ple_conv", {"full", "weight"}, {"out"},
          R"(
          const uint c=thread_position_in_grid.x;
          const uint t=thread_position_in_grid.y;
          if(c>=W) return;
          float acc=0.0f;
          for(int j=0;j<4;++j) {
            volatile float product=float(full[size_t(t+j*3)*W+c])*weight[c*4+j];
            acc=product+acc;
          }
          out[size_t(t)*W+c]=T(acc);
        )");
      return kernel(a, {{1, rows, w_dim}}, {mlx::core::bfloat16},
                    {w_dim, rows, 1}, {256, 1, 1},
                    {{"T", mlx::core::bfloat16}, {"W", w_dim}},
                    std::nullopt, false,
                    mlx::core::default_stream(mlx::core::Device::gpu));
    };
    static auto compiled = mlx::core::compile(graph);
    auto out = compiled({x, w});
    return reinterpret_cast<mlx_array *>(new array(std::move(out[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 reference PLE convolution: " << e.what() << std::endl;
  }
#else
  (void)full;
  (void)weight;
#endif
  return nullptr;
}

// Affine expert GEMV keeps the half precision scale/bias banks in place. The
// generic gather promotes entire banks when BF16 activations meet F16 scales.
// Promote only the small activation, and preserve MLX's per-row accumulation.
mlx_array *mlx_qwen4_affine_expert_gemv(mlx_array *x, mlx_array *ids,
                                        mlx_array *weight, mlx_array *scales,
                                        mlx_array *biases, int experts,
                                        int group, int bits) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!x || !ids || !weight || !scales || !biases || experts <= 0 ||
        group != 32 || (bits != 5 && bits != 8))
      return nullptr;
    auto input = *reinterpret_cast<array *>(x),
         selected = *reinterpret_cast<array *>(ids);
    auto w = *reinterpret_cast<array *>(weight),
         s = *reinterpret_cast<array *>(scales),
         b = *reinterpret_cast<array *>(biases);
    if (input.ndim() != 3 || input.shape(1) != 1 ||
        selected.dtype() != mlx::core::uint32 || w.ndim() != 2 ||
        w.shape(0) % experts || w.dtype() != mlx::core::uint32 ||
        s.ndim() != 2 || s.dtype() != mlx::core::float16 ||
        b.dtype() != s.dtype() || b.shape() != s.shape())
      return nullptr;
    int rows = input.shape(0), k = input.shape(2), n = w.shape(0) / experts;
    if (rows <= 0 || rows > 80 || selected.size() != rows || k <= 0 ||
        k % group || n <= 0 || w.shape(1) != k * bits / 32 ||
        s.shape(0) != w.shape(0) || s.shape(1) != k / group)
      return nullptr;
    auto compute_type = mlx::core::promote_types(input.dtype(), s.dtype());
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_affine_expert_gemv", {"x", "ids", "w", "scales", "biases"},
        {"out"}, R"(
      constexpr int VP = get_pack_factor<BITS,32>();
      constexpr int BP = get_bytes_per_pack<BITS,32>();
      constexpr int BLOCK = VP * 32;
      uint assignment = threadgroup_position_in_grid.z;
      uint expert = ids[assignment];
      uint lane = thread_index_in_simdgroup;
      uint first = threadgroup_position_in_grid.y * 4 + simdgroup_index_in_threadgroup * 2;
      float result[2] = {0,0};
      if (first >= N) return;
      if (expert < E) {
        for (int base = 0; base < K; base += BLOCK) {
          int col = base + lane * VP;
          if (col < K) {
            float values[VP];
            float sum = load_vector_fsum<C,float,VP,BITS>(x + size_t(assignment)*K + col,values);
            for (int r = 0; r < 2 && first+r < N; ++r) {
              size_t row = size_t(expert)*N + first+r;
              auto codes = (const device uint8_t*)w + row*(K*BP/VP) + col*BP/VP;
              size_t side = row*(K/GS) + col/GS;
              result[r] += qdot<float,VP,BITS,false>(codes,values,float(scales[side]),float(biases[side]),sum);
            }
          }
        }
      }
      for (int r = 0; r < 2 && first+r < N; ++r) {
        float value = simd_sum(result[r]);
        if (lane == 0) out[size_t(assignment)*N + first+r] = T(C(value));
      }
    )",
        std::string(mlx::core::quantized_preamble::gemm()) +
            mlx::core::quantized_preamble::quantized_utils() +
            mlx::core::quantized_preamble::kquant() + kAffineLoadVectorFsum);
    auto result = kernel(
        {astype(input, compute_type), selected, w, s, b}, {{rows, 1, n}},
        {input.dtype()}, {32, ((n + 3) / 4) * 2, rows}, {32, 2, 1},
        {{"C", compute_type},
         {"T", input.dtype()},
         {"K", k},
         {"N", n},
         {"E", experts},
         {"GS", group},
         {"BITS", bits}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 affine expert GEMV: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)ids;
  (void)weight;
  (void)scales;
  (void)biases;
  (void)experts;
  (void)group;
  (void)bits;
  return nullptr;
#endif
}

mlx_array *mlx_qwen4_expert_gemv(mlx_array *x, mlx_array *ids,
                                 mlx_array *weight, mlx_array *scales,
                                 mlx_array *biases, int experts, int group,
                                 int bits, const char *mode) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!x || !ids || !weight || !scales || !biases || !mode || experts <= 0)
      return nullptr;
    auto input = *reinterpret_cast<array *>(x),
         selected = *reinterpret_cast<array *>(ids);
    auto w = *reinterpret_cast<array *>(weight),
         s = *reinterpret_cast<array *>(scales),
         b = *reinterpret_cast<array *>(biases);
    auto quant = mlx::core::kquant::parse_mode(mode);
    if (!quant)
      return nullptr;
    // ("iq3s", bits 8) is the legacy expanded import (mlx_kquant.h).
    quant = mlx::core::kquant::resolve_mode(*quant, bits);
    int ratio = mlx::core::kquant::super_ratio(*quant);
    if ( input.ndim() != 3 || input.shape(1) != 1 ||
        selected.dtype() != mlx::core::uint32 || w.ndim() != 2 ||
        w.shape(0) % experts || b.dtype() != mlx::core::float16)
      return nullptr;
    int rows = input.shape(0), k = input.shape(2), n = w.shape(0) / experts;
    if (rows > 80 || selected.size() != rows || k % group || n <= 0)
      return nullptr;
    static auto kernel = [] {
      // Reuse the vendored MLX arithmetic. Only dimension arguments change
      // from constant-buffer references to values for template specialization.
      std::string header = std::string(mlx::core::quantized_preamble::gemm()) +
                           mlx::core::quantized_preamble::quantized_utils() +
                           mlx::core::quantized_preamble::kquant();
      for (const char *name : {"kquant_qmv_fast_impl", "kquant_qmv_impl"}) {
        auto start = header.find(std::string("METAL_FUNC void ") + name);
        auto end = header.find('{', start);
        auto signature = header.substr(start, end - start);
        for (size_t p = 0; (p = signature.find("const constant int&", p)) !=
                           std::string::npos;)
          signature.replace(p, std::string("const constant int&").size(),
                            "const int");
        header.replace(start, end - start, signature);
      }
      return mlx::core::fast::metal_kernel(
          "qwen4_expert_gemv", {"x", "ids", "w", "scales", "biases"}, {"out"},
          R"(
        uint row = threadgroup_position_in_grid.z;
        uint expert = ids[row];
        if (expert >= E) return;
        const device uint32_t* weights = w + size_t(expert) * WS;
        auto scale = KQScales<float,BITS,SR,HM,KIND,SHIFT>((const device uint8_t*)scales + size_t(expert)*SS,
          biases + size_t(expert)*BS);
        auto input = x + size_t(row)*K;
        auto output = out + size_t(row)*N;
        uint3 tile = uint3(0,threadgroup_position_in_grid.y,0);
        if (FAST) kquant_qmv_fast_impl<T,GS,BITS,SR,HM,KIND,SHIFT>(weights,scale,input,output,K,N,tile,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
        else kquant_qmv_impl<T,GS,BITS,SR,HM,KIND,SHIFT>(weights,scale,input,output,K,N,tile,simdgroup_index_in_threadgroup,thread_index_in_simdgroup);
      )",
          header);
    }();
    auto result = kernel(
        {input, selected, w, s, b}, {{rows, 1, n}}, {input.dtype()},
        {32, ((n + 7) / 8) * 2, rows}, {32, 2, 1},
        {{"T", input.dtype()},
         {"K", k},
         {"N", n},
         {"E", experts},
         {"GS", group},
         {"BITS", bits},
         {"SR", ratio},
         {"HM", mlx::core::kquant::has_sub_min(*quant)},
         {"KIND", static_cast<int>(mlx::core::kquant::kind(*quant))},
         {"SHIFT", mlx::core::kquant::scale_shift(*quant)},
         {"FAST", n % 8 == 0 && k % 512 == 0},
         {"WS", int(w.size() / experts)},
         {"SS", int(s.nbytes() / experts)},
         {"BS", int(b.size() / experts)}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    return reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 expert GEMV: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)ids;
  (void)weight;
  (void)scales;
  (void)biases;
  (void)experts;
  (void)group;
  (void)bits;
  (void)mode;
  return nullptr;
#endif
}

bool mlx_qwen4_gather_window(mlx_array *keys, mlx_array *values,
                             mlx_array *key_scales, mlx_array *value_scales,
                             mlx_array *table, mlx_array *tokens,
                             mlx_array *fresh_k, mlx_array *fresh_v, int base,
                             int block_size, mlx_array **out_k,
                             mlx_array **out_v) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!keys || !values || !key_scales || !value_scales || !table ||
        !tokens || !fresh_k || !fresh_v || !out_k || !out_v || base < 0 ||
        block_size <= 0)
      return false;
    auto k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto ks = *reinterpret_cast<array *>(key_scales),
         vs = *reinterpret_cast<array *>(value_scales);
    auto blocks = *reinterpret_cast<array *>(table),
         ids = *reinterpret_cast<array *>(tokens);
    auto fk = *reinterpret_cast<array *>(fresh_k),
         fv = *reinterpret_cast<array *>(fresh_v);
    if (fk.ndim() != 4 || fk.shape() != fv.shape() ||
        fk.dtype() != fv.dtype() || ids.ndim() != 1 ||
        ids.dtype() != mlx::core::int32 || blocks.dtype() != mlx::core::int32 ||
        k.dtype() != v.dtype() || fk.shape(0) != 1)
      return false;
    int heads = fk.shape(1), dim = fk.shape(3), count = ids.size();
    if (!token_major_page(k, v, heads, dim, block_size))
      return false;
    if (k.dtype() == mlx::core::int8) {
      if (!int8_page_scales_valid(k, ks, vs, dim))
        return false;
      // Sizes that change per row or decode step are runtime arguments.
      static auto q8 = mlx::core::fast::metal_kernel(
          "qwen4_gather_window_q8",
          {"keys", "values", "key_scales", "value_scales", "blocks", "ids", "fk",
           "fv", "base"},
          {"ko", "vo"},
          R"(
      const int N = ids_shape[0], FRESH = fk_shape[2], POOL = keys_shape[0];
      uint i = thread_position_in_grid.x;
      if (i >= H * N * D) return;
      uint d = i % D, t = (i / D) % N, h = i / (D * N);
      int token = ids[t];
      if (token < 0 || token >= base + FRESH) { ko[i] = 0; vo[i] = 0; return; }
      if (token >= base) {
        size_t src = (size_t(h) * FRESH + uint(token - base)) * D + d;
        ko[i] = fk[src]; vo[i] = fv[src];
      } else {
        int block = blocks[token / BS];
        if (block < 0 || block >= POOL) { ko[i] = 0; vo[i] = 0; return; }
        uint offset = token % BS;
        size_t si = (size_t(block) * H + h) * BS + offset;
        size_t ki = si * D + d;
        ko[i] = static_cast<T>(float(bfloat16_t(float(keys[ki]) * key_scales[si])));
        vo[i] = static_cast<T>(float(bfloat16_t(float(values[ki]) * value_scales[si])));
      }
    )");
      auto result = q8(
          {k, v, ks, vs, blocks, ids, fk, fv, array(base, mlx::core::int32)},
          {{1, heads, count, dim}, {1, heads, count, dim}},
          {fk.dtype(), fk.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
          {{"T", fk.dtype()},
           {"H", heads},
           {"D", dim},
           {"BS", block_size}},
          std::nullopt, false,
          mlx::core::default_stream(mlx::core::Device::gpu));
      *out_k = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
      *out_v = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
      return true;
    }
    // Sizes that change per row or decode step are runtime arguments: each
    // distinct template tuple compiles a Metal library that is never evicted.
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_gather_window",
        {"keys", "values", "blocks", "ids", "fk", "fv", "base"}, {"ko", "vo"},
        R"(
      const int N = ids_shape[0], FRESH = fk_shape[2], POOL = keys_shape[0];
      uint i = thread_position_in_grid.x;
      if (i >= H * N * D) return;
      uint d = i % D, t = (i / D) % N, h = i / (D * N);
      int token = ids[t];
      if (token < 0 || token >= base + FRESH) { ko[i] = 0; vo[i] = 0; return; }
      if (token >= base) {
        size_t src = (size_t(h) * FRESH + uint(token - base)) * D + d;
        ko[i] = fk[src]; vo[i] = fv[src];
      } else {
        int block = blocks[token / BS];
        if (block < 0 || block >= POOL) { ko[i] = 0; vo[i] = 0; return; }
        uint offset = token % BS;
        size_t ki = ((size_t(block) * H + h) * BS + offset) * D + d;
        ko[i] = keys[ki]; vo[i] = values[ki];
      }
    )");
    auto result = kernel(
        {k, v, blocks, ids, fk, fv, array(base, mlx::core::int32)},
        {{1, heads, count, dim}, {1, heads, count, dim}},
        {fk.dtype(), fk.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
        {{"H", heads},
         {"D", dim},
         {"BS", block_size}},
        std::nullopt, false,
        mlx::core::default_stream(mlx::core::Device::gpu));
    *out_k = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *out_v = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged window: " << e.what() << std::endl;
    return false;
  }
#else
  (void)keys;
  (void)values;
  (void)key_scales;
  (void)value_scales;
  (void)table;
  (void)tokens;
  (void)fresh_k;
  (void)fresh_v;
  (void)base;
  (void)block_size;
  (void)out_k;
  (void)out_v;
  return false;
#endif
}

// `heads_per_group` 0 runs the paired kernel when its pipeline holds the
// threadgroup and the single-head kernel otherwise; both write the same bits.
// 1 or 2 insists on that kernel. Returns how many heads each K/V row read of
// the dispatched kernel serves (1 or 2), 0 when the arrays do not fit the
// kernel or no pipeline can run it.
int mlx_qwen4_qsa_attention(mlx_array *queries, mlx_array *keys,
                            mlx_array *values, mlx_array *selected,
                            mlx_array *query_ends, float scale, int block_size,
                            int heads_per_group, mlx_array **out) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!queries || !keys || !values || !selected || !query_ends || !out ||
        !std::isfinite(scale) || heads_per_group < 0 || heads_per_group > 2)
      return 0;
    auto q = *reinterpret_cast<array *>(queries),
         k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto sel = *reinterpret_cast<array *>(selected),
         ends = *reinterpret_cast<array *>(query_ends);
    if (!qsa_inputs_valid(q, k, v, sel, ends, block_size))
      return 0;
    // Two heads share each K/V row read. Three or more spill the per-head
    // fp32 accumulators at 1024 threads per threadgroup and run slower
    // (M5 Max, D 256: 1.72 ms for 2 heads vs 2.0 / 2.75 / 3.4 ms for 1 / 3 / 4).
    const int gqa = int(q.shape(1) / k.shape(1));
    const int first = heads_per_group ? heads_per_group : std::min(2, gqa);
    const int last = heads_per_group ? heads_per_group : 1;
    for (int heads = first; heads >= last; --heads) {
      auto result =
          qsa_kernel_output(q, k, v, sel, ends, scale, block_size, heads);
      if (qsa_pipeline_threads(result) >= kQsaThreads) {
        *out = reinterpret_cast<mlx_array *>(new array(std::move(result)));
        return heads;
      }
    }
    std::cerr << "Qwen4 sparse attention: no pipeline holds " << kQsaThreads
              << " threads per threadgroup" << std::endl;
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 sparse attention: " << e.what() << std::endl;
    return 0;
  }
#else
  (void)queries;
  (void)keys;
  (void)values;
  (void)selected;
  (void)query_ends;
  (void)scale;
  (void)block_size;
  (void)heads_per_group;
  (void)out;
  return 0;
#endif
}

// maxTotalThreadsPerThreadgroup of the single-head (1) or paired (2) kernel's
// pipeline for these arrays; 0 when it cannot be built.
int mlx_qwen4_qsa_attention_pipeline_threads(
    mlx_array *queries, mlx_array *keys, mlx_array *values,
    mlx_array *selected, mlx_array *query_ends, int block_size,
    int heads_per_group) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!queries || !keys || !values || !selected || !query_ends ||
        heads_per_group < 1 || heads_per_group > 2)
      return 0;
    auto q = *reinterpret_cast<array *>(queries),
         k = *reinterpret_cast<array *>(keys),
         v = *reinterpret_cast<array *>(values);
    auto sel = *reinterpret_cast<array *>(selected),
         ends = *reinterpret_cast<array *>(query_ends);
    if (!qsa_inputs_valid(q, k, v, sel, ends, block_size))
      return 0;
    return qsa_pipeline_threads(qsa_kernel_output(q, k, v, sel, ends, 1.0f,
                                                  block_size, heads_per_group));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 sparse attention: " << e.what() << std::endl;
    return 0;
  }
#else
  (void)queries;
  (void)keys;
  (void)values;
  (void)selected;
  (void)query_ends;
  (void)block_size;
  (void)heads_per_group;
  return 0;
#endif
}

// TEST-ONLY: the calling thread's next `count` pipeline probes that miss the
// cache throw as a failed Metal compile would. Returns the count armed before.
int mlx_test_qwen4_qsa_fail_probes(int count) {
  const int armed = qsa_failing_probes;
  qsa_failing_probes = std::max(count, 0);
  return armed;
}

mlx_array *mlx_qwen4_prefill_norm(mlx_array *x, mlx_array *w, double eps) {
#ifdef MLX_NODE_METAL_ENABLED
  return qwen4_hyper_norm(x, w, eps, false);
#else
  (void)x;
  (void)w;
  (void)eps;
  return nullptr;
#endif
}

mlx_array *mlx_qwen4_decode_norm(mlx_array *x, mlx_array *w, double eps) {
#ifdef MLX_NODE_METAL_ENABLED
  return qwen4_hyper_norm(x, w, eps, true);
#else
  (void)x;
  (void)w;
  (void)eps;
  return nullptr;
#endif
}

bool mlx_qwen4_inject_norm(mlx_array *x, mlx_array *y, mlx_array *g,
                           mlx_array *w, double eps, mlx_array **stream,
                           mlx_array **normed) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (stream)
      *stream = nullptr;
    if (normed)
      *normed = nullptr;
    if (!normed || !x || !w || !std::isfinite(eps) || eps <= 0)
      return false;
    const bool has_branch = (y != nullptr || g != nullptr);
    if (has_branch && (!y || !g || !stream))
      return false;
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu))
      return false;
    const auto &input = *reinterpret_cast<array *>(x);
    const auto &weight = *reinterpret_cast<array *>(w);
    if (input.ndim() != 3 || input.shape(0) != 1 || input.shape(1) < 1 ||
        input.shape(1) > 65535 || input.dtype() != mlx::core::bfloat16 ||
        weight.dtype() != mlx::core::float32)
      return false;
    const int width = input.shape(2);
    if (width <= 0 || width > 16384 || (width % 512) != 0 ||
        weight.size() != static_cast<size_t>(width))
      return false;
    const int hidden = width / 4;
    auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    if (has_branch) {
      const auto &branch = *reinterpret_cast<array *>(y);
      const auto &gate = *reinterpret_cast<array *>(g);
      if (branch.dtype() != input.dtype() || gate.dtype() != input.dtype() ||
          branch.shape() != Shape{1, input.shape(1), hidden} ||
          gate.shape() != Shape{1, input.shape(1), 4})
        return false;
      auto prim = std::make_shared<Qwen4InjectNorm>(
          gpu_stream, float(eps), /*has_branch=*/true);
      auto res = array::make_arrays(
          {input.shape(), input.shape()},
          {mlx::core::bfloat16, mlx::core::bfloat16},
          prim, {input, branch, gate, reshape(weight, {width})});
      auto a = std::make_unique<array>(std::move(res[0]));
      auto b = std::make_unique<array>(std::move(res[1]));
      *stream = reinterpret_cast<mlx_array *>(a.release());
      *normed = reinterpret_cast<mlx_array *>(b.release());
    } else {
      auto prim = std::make_shared<Qwen4InjectNorm>(
          gpu_stream, float(eps), /*has_branch=*/false);
      auto res = array::make_arrays(
          {input.shape()}, {mlx::core::bfloat16}, prim,
          {input, reshape(weight, {width})});
      auto b = std::make_unique<array>(std::move(res[0]));
      if (stream) {
        auto a = std::make_unique<array>(input);
        *stream = reinterpret_cast<mlx_array *>(a.release());
      }
      *normed = reinterpret_cast<mlx_array *>(b.release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 AOT injection and normalization: " << e.what()
              << std::endl;
  }
#else
  (void)x;
  (void)y;
  (void)g;
  (void)w;
  (void)eps;
  (void)stream;
  (void)normed;
#endif
  return false;
}

// Stable bucket ordering inspired by mlxfast's TrackPrefillSort. Equal expert
// ids retain assignment order, and inverse is written during the scatter.
bool mlx_qwen4_route_sort(mlx_array *ids, int experts, mlx_array **order,
                          mlx_array **inverse, mlx_array **sorted_ids) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!ids || !order || !inverse || !sorted_ids || experts <= 0 ||
        experts > 1024)
      return false;
    auto input = *reinterpret_cast<array *>(ids);
    if (input.ndim() != 1 || input.dtype() != mlx::core::uint32 ||
        input.size() < 1 || input.size() > 65536)
      return false;
    const int rows = input.size(), blocks = (rows + 255) / 256;
    static auto count =
        mlx::core::fast::metal_kernel("qwen4_route_counts", {"ids"}, {"counts"},
#include "metal/common/route_counts.metal.inc"
        );
    static auto scatter =
        mlx::core::fast::metal_kernel("qwen4_route_scatter", {"ids", "counts"},
                                      {"order", "inverse", "sorted_ids"}, R"(
      threadgroup uint tile[256], prefix[E], scratch[E], earlier[E];
      const int R = ids_shape[0], NB = (R + 255) / 256;
      uint lane = thread_position_in_threadgroup.x, block = threadgroup_position_in_grid.x;
      uint row = block * 256 + lane;
      tile[lane] = row < R ? ids[row] : E;
      for (uint expert = lane; expert < E; expert += 256) {
        uint total = 0, before = 0;
        for (uint b = 0; b < NB; ++b) {
          uint n = counts[b * E + expert]; total += n; if (b < block) before += n;
        }
        prefix[expert] = total; earlier[expert] = before;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint stride = 1; stride < E; stride *= 2) {
        for (uint e = lane; e < E; e += 256) scratch[e] = prefix[e] + (e >= stride ? prefix[e - stride] : 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < E; e += 256) prefix[e] = scratch[e];
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      if (row >= R) return;
      uint expert = tile[lane];
      if (expert >= E) return; // ids are generated by the bounded router.
      uint rank = earlier[expert] + (expert > 0 ? prefix[expert - 1] : 0);
      for (uint j = 0; j < lane; ++j) rank += tile[j] == expert;
      order[rank] = row; inverse[row] = rank; sorted_ids[rank] = expert;
    )");
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto counts =
        count({input}, {{blocks * experts}}, {mlx::core::uint32},
              {blocks * 256, 1, 1}, {256, 1, 1},
              {{"E", experts},
               {"BALLOT", experts > 256 && experts <= 512}},
              std::nullopt, false, stream);
    auto result =
        scatter({input, counts[0]}, {{rows}, {rows}, {rows}},
                {mlx::core::uint32, mlx::core::uint32, mlx::core::uint32},
                {blocks * 256, 1, 1}, {256, 1, 1}, {{"E", experts}},
                std::nullopt, false, stream);
    *order = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *inverse = reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    *sorted_ids =
        reinterpret_cast<mlx_array *>(new array(std::move(result[2])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 routing: " << e.what() << std::endl;
    return false;
  }
#else
  (void)ids;
  (void)experts;
  (void)order;
  (void)inverse;
  (void)sorted_ids;
  return false;
#endif
}

bool mlx_qwen4_gather_pages(mlx_array *keys, mlx_array *values,
                            mlx_array *key_scales, mlx_array *value_scales,
                            mlx_array *slots, int heads, int dim,
                            int block_size, mlx_array **out_keys,
                            mlx_array **out_values) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!keys || !values || !key_scales || !value_scales || !slots ||
        !out_keys || !out_values || heads <= 0 || dim <= 0 || block_size <= 0)
      return false;
    auto &k = *reinterpret_cast<array *>(keys);
    auto &v = *reinterpret_cast<array *>(values);
    auto &ks = *reinterpret_cast<array *>(key_scales);
    auto &vs = *reinterpret_cast<array *>(value_scales);
    auto &indices = *reinterpret_cast<array *>(slots);
    if (indices.ndim() != 1 || indices.dtype() != mlx::core::int32 ||
        k.dtype() != v.dtype() || !token_major_page(k, v, heads, dim, block_size))
      return false;
    const int count = indices.size();
    if (k.dtype() == mlx::core::int8) {
      if (!int8_page_scales_valid(k, ks, vs, dim))
        return false;
      static auto q8 = mlx::core::fast::metal_kernel(
          "qwen4_gather_pages_q8",
          {"keys", "values", "key_scales", "value_scales", "slots"},
          {"ko", "vo"}, R"(
      const uint TC = slots_shape[0];
      const uint j = thread_position_in_grid.x;
      if (j >= HC * TC * DC) return;
      const uint d = j % DC;
      const uint t = (j / DC) % TC;
      const uint h = j / (DC * TC);
      const uint slot = slots[t];
      const uint block = slot / BS, offset = slot % BS;
      const size_t si = (size_t(block) * HC + h) * BS + offset;
      const size_t ki = si * DC + d;
      ko[j] = bfloat16_t(float(keys[ki]) * key_scales[si]);
      vo[j] = bfloat16_t(float(values[ki]) * value_scales[si]);
    )");
      auto result = q8(
          {k, v, ks, vs, indices},
          {{1, heads, count, dim}, {1, heads, count, dim}},
          {mlx::core::bfloat16, mlx::core::bfloat16},
          {heads * count * dim, 1, 1}, {256, 1, 1},
          {{"HC", heads},
           {"DC", dim},
           {"BS", block_size}},
          std::nullopt, false,
          mlx::core::default_stream(mlx::core::Device::gpu));
      *out_keys = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
      *out_values =
          reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
      return true;
    }
    static auto kernel = mlx::core::fast::metal_kernel(
        "qwen4_gather_pages", {"keys", "values", "slots"}, {"ko", "vo"}, R"(
      const uint TC = slots_shape[0];
      const uint j = thread_position_in_grid.x;
      if (j >= HC * TC * DC) return;
      const uint d = j % DC;
      const uint t = (j / DC) % TC;
      const uint h = j / (DC * TC);
      const uint slot = slots[t];
      const uint block = slot / BS, offset = slot % BS;
      const size_t ki = ((size_t(block) * HC + h) * BS + offset) * DC + d;
      ko[j] = keys[ki]; vo[j] = values[ki];
    )");
    auto result = kernel(
        {k, v, indices}, {{1, heads, count, dim}, {1, heads, count, dim}},
        {k.dtype(), k.dtype()}, {heads * count * dim, 1, 1}, {256, 1, 1},
        {{"HC", heads},
         {"DC", dim},
         {"BS", block_size}},
        std::nullopt, false, mlx::core::default_stream(mlx::core::Device::gpu));
    *out_keys = reinterpret_cast<mlx_array *>(new array(std::move(result[0])));
    *out_values =
        reinterpret_cast<mlx_array *>(new array(std::move(result[1])));
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 page gather: " << e.what() << std::endl;
    return false;
  }
#else
  (void)keys;
  (void)values;
  (void)key_scales;
  (void)value_scales;
  (void)slots;
  (void)heads;
  (void)dim;
  (void)block_size;
  (void)out_keys;
  (void)out_values;
  return false;
#endif
}

}  // extern "C"

namespace {

#ifdef MLX_NODE_METAL_ENABLED
struct PagedQsaParams {
  uint32_t total_rows;
  uint32_t num_q_heads;
  uint32_t num_kv_heads;
  uint32_t gqa_factor;
  uint32_t head_groups;
  uint32_t page_size;
  uint32_t pool_blocks;
  uint32_t max_pages;
  uint32_t block_size;
  uint32_t topk_blocks;
  float scale;
  uint32_t k_splits;
  uint32_t has_tree_mask;
  uint32_t head_dim;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(PagedQsaParams) == 64, "PagedQsaParams ABI");

constexpr uint32_t kQsaSplitKThreads = 256u;

inline array make_temp_array(const Shape &shape, mlx::core::Dtype dtype,
                             mlx::core::metal::CommandEncoder &enc) {
  array tmp(shape, dtype, nullptr, {});
  tmp.set_data(mlx::core::allocator::malloc(tmp.nbytes()));
  enc.add_temporary(tmp);
  return tmp;
}

inline const array &ensure_paged_qsa_contiguous_ref(
    const array &input,
    std::optional<array> &copy_slot,
    mlx::core::Stream s,
    mlx::core::metal::CommandEncoder &enc) {
  if (input.flags().row_contiguous) {
    return input;
  }
  copy_slot.emplace(input.shape(), input.dtype(), nullptr, std::vector<array>{});
  mlx::core::copy_gpu(
      input, *copy_slot,
      input.ndim() == 0 ? mlx::core::CopyType::Scalar
                        : mlx::core::CopyType::General,
      s);
  enc.add_temporary(*copy_slot);
  return *copy_slot;
}

// Zero-copy strided gate view resolver for `Qwen4PagedQsaAttentionBatch`:
//   - `gate_mode == 0`: interleaved `qg` (`[M, H*2*D]`, `[1, M, H*2*D]`, `[M, H, 2, D]`, `[1, M, H, 2, D]`)
//   - `gate_mode == 1`: packed `gate` (`[M, H*D]`, `[1, M, H*D]`, `[M, H, D]`, `[1, M, H, D]`)
//                       OR zero-copy sliced gate `qg[..., D:2*D]` (`strides(-1)==1, strides(-2)==2*D`),
//                       mapped to shader mode `_pad1 = 2`!
inline const array &ensure_paged_qsa_gate_ref(
    const array &input,
    uint32_t total_rows,
    uint32_t num_q_heads,
    uint32_t head_dim,
    uint32_t req_gate_mode,
    std::optional<array> &copy_slot,
    mlx::core::Stream s,
    mlx::core::metal::CommandEncoder &enc,
    uint32_t &out_gate_stride,
    uint32_t &out_gate_mode) {
  const uint32_t packed_row_elems = num_q_heads * head_dim;
  const uint32_t qg_row_elems = packed_row_elems * 2u;
  if (req_gate_mode == 0u) {
    uint32_t stride = qg_row_elems;
    if (mlx::core::metal_helpers::try_row_strided_view(
            input, total_rows, qg_row_elems, 2u, stride)) {
      out_gate_stride = stride;
      out_gate_mode = 0u;
      return input;
    }
    out_gate_stride = 0u;
    out_gate_mode = 0u;
    return ensure_paged_qsa_contiguous_ref(input, copy_slot, s, enc);
  }
  // req_gate_mode == 1u: first check packed/row-strided `[M, H, D]` or `[M, H*D]`.
  uint32_t stride = packed_row_elems;
  if (mlx::core::metal_helpers::try_row_strided_view(
          input, total_rows, packed_row_elems, 2u, stride)) {
    out_gate_stride = stride;
    out_gate_mode = 1u;
    return input;
  }
  // Next check zero-copy sliced gate `qg[..., D:2*D]` with shape `[M, H, D]` or `[1, M, H, D]`.
  const bool rank_ok =
      (input.ndim() == 3 &&
       static_cast<uint32_t>(input.shape(0)) == total_rows &&
       static_cast<uint32_t>(input.shape(1)) == num_q_heads &&
       static_cast<uint32_t>(input.shape(2)) == head_dim) ||
      (input.ndim() == 4 && input.shape(0) == 1 &&
       static_cast<uint32_t>(input.shape(1)) == total_rows &&
       static_cast<uint32_t>(input.shape(2)) == num_q_heads &&
       static_cast<uint32_t>(input.shape(3)) == head_dim);
  if (rank_ok && (input.offset() % 2u) == 0u) {
    const int d_ax = input.ndim() - 1;
    const int h_ax = input.ndim() - 2;
    const int r_ax = input.ndim() - 3;
    if (input.strides(d_ax) == 1 &&
        (num_q_heads <= 1u || input.strides(h_ax) == static_cast<int64_t>(2u * head_dim))) {
      const int64_t rs = (total_rows <= 1u)
          ? static_cast<int64_t>(qg_row_elems)
          : input.strides(r_ax);
      if (rs >= static_cast<int64_t>(qg_row_elems) &&
          rs <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max())) {
        out_gate_stride = static_cast<uint32_t>(rs);
        out_gate_mode = 2u;
        return input;
      }
    }
  }
  out_gate_stride = 0u;
  out_gate_mode = 1u;
  return ensure_paged_qsa_contiguous_ref(input, copy_slot, s, enc);
}

constexpr Qwen4AotKernel paged_qsa_splitk_kernel(int head_dim, bool is_int8,
                                                 int heads = 2,
                                                 bool has_gate = false) {
  if (head_dim == 128) {
    if (is_int8) {
      return has_gate ? Qwen4AotKernel::PagedQsaSplitkD128H2Q8Gated
                      : Qwen4AotKernel::PagedQsaSplitkD128H2Q8;
    }
    return has_gate ? Qwen4AotKernel::PagedQsaSplitkD128H2Bf16Gated
                    : Qwen4AotKernel::PagedQsaSplitkD128H2Bf16;
  }
  if (heads == 4) {
    if (is_int8) {
      return has_gate ? Qwen4AotKernel::PagedQsaSplitkH4Q8Gated
                      : Qwen4AotKernel::PagedQsaSplitkH4Q8;
    }
    return has_gate ? Qwen4AotKernel::PagedQsaSplitkH4Bf16Gated
                    : Qwen4AotKernel::PagedQsaSplitkH4Bf16;
  }
  if (is_int8) {
    return has_gate ? Qwen4AotKernel::PagedQsaSplitkH2Q8Gated
                    : Qwen4AotKernel::PagedQsaSplitkH2Q8;
  }
  return has_gate ? Qwen4AotKernel::PagedQsaSplitkH2Bf16Gated
                  : Qwen4AotKernel::PagedQsaSplitkH2Bf16;
}

constexpr Qwen4AotKernel paged_qsa_32sg_kernel(int head_dim, bool is_int8,
                                               int heads,
                                               bool has_gate = false) {
  const uint8_t base = static_cast<uint8_t>(Qwen4AotKernel::PagedQsaD128Bf16H1);
  const uint8_t off =
      (head_dim == 256 ? 8u : 0u) +
      (is_int8 ? 4u : 0u) +
      (heads == 2 ? 2u : 0u) +
      (has_gate ? 1u : 0u);
  return static_cast<Qwen4AotKernel>(base + off);
}

inline uint32_t choose_qsa_k_splits(uint32_t total_rows,
                                    uint32_t num_kv_heads,
                                    uint32_t head_groups,
                                    uint32_t max_active_tokens,
                                    uint32_t cores) {
  // Keep M = 1..=4 on the exact same k_splits schedule so 1L SPEC and 2..4-lane
  // decode match 1L AR bit-for-bit at every context length.
  const uint32_t eff_rows = (total_rows <= 4u) ? 1u : total_rows;
  const uint32_t base_tgs = eff_rows * num_kv_heads * head_groups;
  const uint32_t min_tokens_per_split = (max_active_tokens >= 1024u) ? 128u : 256u;
  const uint32_t max_by_kv =
      std::max<uint32_t>(1u, max_active_tokens / min_tokens_per_split);
  const uint32_t target_tgs = 4u * std::max<uint32_t>(cores, 1u);
  uint32_t splits = 1u;
  while (splits * 2u <= std::min<uint32_t>(max_by_kv, 16u) &&
         base_tgs * splits < target_tgs) {
    splits *= 2u;
  }
  return splits;
}

inline void bind_paged_qsa_pool_plane(
    mlx::core::metal::CommandEncoder &enc,
    const array &bound,
    const array &raw,
    int idx) {
  // Zero-charge pool binding via zero-size alias when uncopied:
  // the persistent KV/index pool is indexed via block_tables, so using
  // `zero_budget_alias` prevents multi-tile / dual-pipe re-bindings from
  // triggering MLX's `restore_input_budget` on the entire pool.
  if (bound.buffer().ptr() == raw.buffer().ptr()) {
    enc.set_input_array(zero_budget_alias(bound), idx);
  } else {
    enc.set_input_array(bound, idx);
  }
}

class Qwen4PagedQsaAttentionBatch final : public mlx::core::UnaryPrimitive {
public:
  Qwen4PagedQsaAttentionBatch(mlx::core::Stream s, float scale, int page_size,
                              int block_size, bool is_int8, int head_dim,
                              bool has_tree_mask, int max_active_tokens,
                              bool has_gate = false, uint32_t gate_mode = 0u,
                              int logical_max_pages = 0)
      : UnaryPrimitive(s), scale_(scale), page_size_(page_size),
        block_size_(block_size), is_int8_(is_int8), head_dim_(head_dim),
        has_tree_mask_(has_tree_mask), max_active_tokens_(max_active_tokens),
        has_gate_(has_gate), gate_mode_(gate_mode),
        logical_max_pages_(logical_max_pages) {}

  DEFINE_NAME(Qwen4PagedQsaAttentionBatch)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) {
      return false;
    }
    const auto &o = static_cast<const Qwen4PagedQsaAttentionBatch &>(other);
    return scale_ == o.scale_ && page_size_ == o.page_size_ &&
           block_size_ == o.block_size_ && is_int8_ == o.is_int8_ &&
           head_dim_ == o.head_dim_ && has_tree_mask_ == o.has_tree_mask_ &&
           max_active_tokens_ == o.max_active_tokens_ &&
           has_gate_ == o.has_gate_ && gate_mode_ == o.gate_mode_ &&
           logical_max_pages_ == o.logical_max_pages_;
  }

  std::vector<Shape>
  output_shapes(const std::vector<array> &inputs) override {
    if (has_gate_) {
      return {Shape{1, inputs[0].shape(2),
                    inputs[0].shape(1) * inputs[0].shape(3)}};
    }
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4PagedQsaAttentionBatch requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    const uint32_t num_q_heads = static_cast<uint32_t>(inputs[0].shape(1));
    const uint32_t total_rows = static_cast<uint32_t>(inputs[0].shape(2));

    // Normalize all inputs (12 ungated, 13 gated with zero-copy strided gate_buf
    // at inputs[12]) BEFORE binding pipeline/buffers.
    std::array<const array *, 13> bound{};
    std::array<std::optional<array>, 13> copies{};
    uint32_t gate_stride = 0u;
    uint32_t eff_gate_mode = has_gate_ ? gate_mode_ : 0u;
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (has_gate_ && i == 12u) {
        bound[i] = &ensure_paged_qsa_gate_ref(
            inputs[i], total_rows, num_q_heads, static_cast<uint32_t>(head_dim_),
            gate_mode_, copies[i], s, enc, gate_stride, eff_gate_mode);
      } else {
        bound[i] = &ensure_paged_qsa_contiguous_ref(inputs[i], copies[i], s, enc);
      }
    }

    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const uint32_t pool_blocks = static_cast<uint32_t>(bound[1]->shape(0));
    const uint32_t num_kv_heads = static_cast<uint32_t>(bound[1]->shape(1));
    const uint32_t gqa = num_q_heads / num_kv_heads;
    uint32_t splitk_heads = 2u;
    MTL::ComputePipelineState *h4_ungated_pipe = nullptr;
    MTL::ComputePipelineState *h4_gated_pipe = nullptr;
    if (head_dim_ == 256 && gqa >= 4u && (gqa % 4u) == 0u) {
      const auto &h4u = try_get_qwen4_aot_pipe_entry(
          d, paged_qsa_splitk_kernel(head_dim_, is_int8_, 4, /*has_gate=*/false));
      const bool ungated_ok =
          h4u.pipe && h4u.simd_width == kQsaSimdWidth &&
          h4u.max_tg_threads >= kQsaSplitKThreads;
      bool gated_ok = true;
      if (ungated_ok) {
        h4_ungated_pipe = h4u.pipe;
        if (has_gate_) {
          const auto &h4g = try_get_qwen4_aot_pipe_entry(
              d, paged_qsa_splitk_kernel(head_dim_, is_int8_, 4, /*has_gate=*/true));
          gated_ok =
              h4g.pipe && h4g.simd_width == kQsaSimdWidth &&
              h4g.max_tg_threads >= kQsaSplitKThreads;
          if (gated_ok) {
            h4_gated_pipe = h4g.pipe;
          }
        }
      }
      if (ungated_ok && gated_ok) {
        splitk_heads = 4u;
      }
    }
    const uint32_t head_groups = (gqa + splitk_heads - 1u) / splitk_heads;
    const uint32_t max_pages = static_cast<uint32_t>(bound[5]->shape(1));
    const uint32_t logical_pages =
        (logical_max_pages_ > 0)
            ? std::min<uint32_t>(static_cast<uint32_t>(logical_max_pages_),
                                 max_pages)
            : max_pages;
    const uint32_t topk_blocks = static_cast<uint32_t>(bound[8]->shape(1));

    const uint32_t est_active =
        (max_active_tokens_ > 0)
            ? static_cast<uint32_t>(max_active_tokens_)
            : std::min<uint32_t>(
                  logical_pages * static_cast<uint32_t>(page_size_),
                  std::max<uint32_t>(
                      topk_blocks * static_cast<uint32_t>(block_size_), 2048u));
    const uint32_t cores =
        static_cast<uint32_t>(std::max(1, mlx_gpu_core_count()));
    const uint32_t k_splits =
        choose_qsa_k_splits(total_rows, num_kv_heads, head_groups, est_active, cores);

    const PagedQsaParams params{
        total_rows,
        num_q_heads,
        num_kv_heads,
        gqa,
        head_groups,
        static_cast<uint32_t>(page_size_),
        pool_blocks,
        max_pages,
        static_cast<uint32_t>(block_size_),
        topk_blocks,
        scale_,
        k_splits,
        has_tree_mask_ ? 1u : 0u,
        static_cast<uint32_t>(head_dim_),
        has_gate_ ? gate_stride : 0u,
        has_gate_ ? eff_gate_mode : 0u,
    };

    // When k_splits == 1 and no tree mask is active, prefer the 1024-thread
    // (32-SG) vectorized paged kernel when the pipeline supports 1024 threads:
    // 4x more SIMD groups per TG, zero dummy temp buffers, and 0-ULP bit-exact
    // reduction parity with single-row `qwen4_qsa_attention`.
    if (k_splits == 1u && !has_tree_mask_) {
      for (int h = std::min<int>(2, static_cast<int>(gqa)); h >= 1; --h) {
        const auto &e32 = try_get_qwen4_aot_pipe_entry(
            d, paged_qsa_32sg_kernel(head_dim_, is_int8_, h, has_gate_));
        if (e32.pipe && e32.simd_width == kQsaSimdWidth &&
            e32.max_tg_threads >= kQsaThreads) {
          const uint32_t hg32 =
              (gqa + static_cast<uint32_t>(h) - 1u) / static_cast<uint32_t>(h);
          PagedQsaParams p32 = params;
          p32.head_groups = hg32;
          enc.set_compute_pipeline_state(e32.pipe);
          enc.set_input_array(*bound[0], 0);
          bind_paged_qsa_pool_plane(enc, *bound[1], inputs[1], 1);
          bind_paged_qsa_pool_plane(enc, *bound[2], inputs[2], 2);
          if (is_int8_) {
            bind_paged_qsa_pool_plane(enc, *bound[3], inputs[3], 3);
            bind_paged_qsa_pool_plane(enc, *bound[4], inputs[4], 4);
          } else {
            enc.set_input_array(*bound[3], 3);
            enc.set_input_array(*bound[4], 4);
          }
          for (int i = 5; i < 10; ++i) {
            enc.set_input_array(*bound[i], i);
          }
          enc.set_output_array(out, 10);
          enc.set_bytes(p32, 11);
          if (has_gate_) {
            enc.set_input_array(*bound[12], 12);
          }
          enc.dispatch_threadgroups(
              MTL::Size(total_rows, num_kv_heads, hg32),
              MTL::Size(kQsaThreads, 1u, 1u));
          return;
        }
      }
    }

    const bool stage1_gated = (k_splits == 1u) && has_gate_;
    auto *stage1_pipe =
        (splitk_heads == 4u)
            ? (stage1_gated ? h4_gated_pipe : h4_ungated_pipe)
            : get_qwen4_aot_pipe_entry(
                  d, paged_qsa_splitk_kernel(
                         head_dim_, is_int8_, 2, stage1_gated))
                  .pipe;
    enc.set_compute_pipeline_state(stage1_pipe);
    enc.set_input_array(*bound[0], 0);
    bind_paged_qsa_pool_plane(enc, *bound[1], inputs[1], 1);
    bind_paged_qsa_pool_plane(enc, *bound[2], inputs[2], 2);
    if (is_int8_) {
      bind_paged_qsa_pool_plane(enc, *bound[3], inputs[3], 3);
      bind_paged_qsa_pool_plane(enc, *bound[4], inputs[4], 4);
    } else {
      enc.set_input_array(*bound[3], 3);
      enc.set_input_array(*bound[4], 4);
    }
    for (int i = 5; i < 12; ++i) {
      enc.set_input_array(*bound[i], i);
    }

    if (k_splits == 1u) {
      auto dummy_o = make_temp_array({1}, mlx::core::float32, enc);
      auto dummy_ml = make_temp_array({1}, mlx::core::float32, enc);
      enc.set_output_array(out, 12);
      enc.set_input_array(dummy_o, 13);
      enc.set_input_array(dummy_ml, 14);
      enc.set_bytes(params, 15);
      if (has_gate_) {
        enc.set_input_array(*bound[12], 16);
      }
      enc.dispatch_threadgroups(
          MTL::Size(total_rows, num_kv_heads * head_groups, 1u),
          MTL::Size(kQsaSplitKThreads, 1u, 1u));
      return;
    }

    // Bucket only the outer row dimension of `partial_o` / `partial_ml` for
    // small decode/verify batches so MLX BufferCache reuses a single size class
    // across fluctuating row counts. Safe because row is outermost and both
    // split-K and reduce kernels stride strictly by
    // `num_q_heads * k_splits * {D, 2}` with exact `params.total_rows` and
    // `grid.x = total_rows`.
    const uint32_t partial_alloc_rows =
        (total_rows <= 8u) ? 8u
        : (total_rows <= 16u) ? 16u
        : (total_rows <= 32u) ? 32u
        : total_rows;
    auto dummy_out = make_temp_array({1}, mlx::core::bfloat16, enc);
    auto partial_o = make_temp_array(
        {static_cast<int>(partial_alloc_rows), static_cast<int>(num_q_heads),
         static_cast<int>(k_splits), static_cast<int>(head_dim_)},
        mlx::core::float32, enc);
    auto partial_ml = make_temp_array(
        {static_cast<int>(partial_alloc_rows), static_cast<int>(num_q_heads),
         static_cast<int>(k_splits), 2},
        mlx::core::float32, enc);
    enc.set_input_array(dummy_out, 12);
    enc.set_output_array(partial_o, 13);
    enc.set_output_array(partial_ml, 14);
    enc.set_bytes(params, 15);
    enc.dispatch_threadgroups(
        MTL::Size(total_rows, num_kv_heads * head_groups, k_splits),
        MTL::Size(kQsaSplitKThreads, 1u, 1u));

    auto *reduce_pipe =
        get_qwen4_aot_pipe_entry(
            d, has_gate_ ? Qwen4AotKernel::PagedQsaReduceGated
                         : Qwen4AotKernel::PagedQsaReduce)
            .pipe;
    enc.set_compute_pipeline_state(reduce_pipe);
    enc.set_input_array(partial_o, 0);
    enc.set_input_array(partial_ml, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    if (has_gate_) {
      enc.set_input_array(*bound[12], 4);
    }
    enc.dispatch_threadgroups(
        MTL::Size(total_rows, num_q_heads, 1u),
        MTL::Size(static_cast<size_t>(head_dim_), 1u, 1u));
  }

private:
  float scale_;
  int page_size_;
  int block_size_;
  bool is_int8_;
  int head_dim_;
  bool has_tree_mask_;
  int max_active_tokens_;
  bool has_gate_;
  uint32_t gate_mode_;
  int logical_max_pages_;
};

mlx_array *paged_qsa_attention_batch_impl(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, mlx_array *tree_ancestors, mlx_array *tree_anchors,
    float scale, int page_size, int block_size, int max_active_tokens,
    mlx_array *gate_buf = nullptr, int32_t gate_mode = 0,
    int logical_max_pages = 0) {
  if (!mlx::core::metal::is_available() ||
      !(mlx::core::default_device() == mlx::core::Device::gpu)) {
    return nullptr;
  }
  if (!queries || !k_pool || !v_pool || !k_scales || !v_scales ||
      !block_tables || !row_to_lane || !query_ends || !selected_blocks ||
      !dense_mode || !std::isfinite(scale) || page_size <= 0 ||
      block_size <= 0) {
    return nullptr;
  }
  if ((tree_ancestors == nullptr) != (tree_anchors == nullptr)) {
    return nullptr;
  }
  const bool has_gate = (gate_buf != nullptr);
  if (has_gate && gate_mode != 0 && gate_mode != 1) {
    return nullptr;
  }
  const auto &q = *reinterpret_cast<array *>(queries);
  const auto &kp = *reinterpret_cast<array *>(k_pool);
  const auto &vp = *reinterpret_cast<array *>(v_pool);
  const auto &ks_in = *reinterpret_cast<array *>(k_scales);
  const auto &vs_in = *reinterpret_cast<array *>(v_scales);
  const auto &bt = *reinterpret_cast<array *>(block_tables);
  const auto &r2l = *reinterpret_cast<array *>(row_to_lane);
  const auto &qends = *reinterpret_cast<array *>(query_ends);
  const auto &sel = *reinterpret_cast<array *>(selected_blocks);
  const auto &dense = *reinterpret_cast<array *>(dense_mode);

  if (q.ndim() != 4 || q.shape(0) != 1 || q.dtype() != mlx::core::bfloat16) {
    return nullptr;
  }
  const int num_q_heads = q.shape(1);
  const int total_rows = q.shape(2);
  const int head_dim = q.shape(3);
  if (total_rows < 1 || (head_dim != 128 && head_dim != 256)) {
    return nullptr;
  }
  if (kp.ndim() != 4 || kp.shape() != vp.shape() || kp.dtype() != vp.dtype()) {
    return nullptr;
  }
  const int num_kv_heads = kp.shape(1);
  if (num_kv_heads <= 0 || num_q_heads % num_kv_heads != 0 ||
      !token_major_page(kp, vp, num_kv_heads, head_dim, page_size)) {
    return nullptr;
  }
  const bool is_int8 = (kp.dtype() == mlx::core::int8);
  if (!is_int8 && kp.dtype() != mlx::core::bfloat16) {
    return nullptr;
  }
  array ks = ks_in;
  array vs = vs_in;
  if (is_int8) {
    if (!int8_page_scales_valid(kp, ks, vs, head_dim)) {
      return nullptr;
    }
  } else {
    if (ks.size() == 0 || ks.dtype() != mlx::core::float32) {
      ks = array({1.0f}, mlx::core::float32);
    }
    if (vs.size() == 0 || vs.dtype() != mlx::core::float32) {
      vs = array({1.0f}, mlx::core::float32);
    }
  }
  if (bt.ndim() != 2 || bt.dtype() != mlx::core::int32 || bt.shape(0) < 1 ||
      bt.shape(1) < 1 || r2l.shape() != Shape{total_rows} ||
      r2l.dtype() != mlx::core::int32 ||
      qends.shape() != Shape{total_rows} ||
      qends.dtype() != mlx::core::int32 || sel.ndim() != 2 ||
      sel.shape(0) != total_rows || sel.shape(1) < 1 ||
      sel.dtype() != mlx::core::int32 ||
      dense.shape() != Shape{total_rows} ||
      dense.dtype() != mlx::core::int32) {
    return nullptr;
  }

  const bool has_tree_mask = (tree_ancestors != nullptr);
  array anc = has_tree_mask ? *reinterpret_cast<array *>(tree_ancestors)
                            : array({0u}, mlx::core::uint32);
  array anchors = has_tree_mask ? *reinterpret_cast<array *>(tree_anchors)
                                : array({0}, mlx::core::int32);
  if (has_tree_mask) {
    if (anc.shape() != Shape{total_rows} || anc.dtype() != mlx::core::uint32 ||
        anchors.shape() != Shape{total_rows} ||
        anchors.dtype() != mlx::core::int32) {
      return nullptr;
    }
  }

  if (has_gate) {
    const auto &gb = *reinterpret_cast<array *>(gate_buf);
    const size_t expected_gate_elems =
        static_cast<size_t>(total_rows) * static_cast<size_t>(num_q_heads) *
        static_cast<size_t>(head_dim) * (gate_mode == 0 ? 2u : 1u);
    if (gb.dtype() != mlx::core::bfloat16 ||
        gb.size() != expected_gate_elems) {
      return nullptr;
    }
  }

  auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
  auto &dev = mlx::core::metal::device(stream.device);
  const auto &stage1_e = try_get_qwen4_aot_pipe_entry(
      dev, paged_qsa_splitk_kernel(head_dim, is_int8, 2, /*has_gate=*/false));
  const auto &reduce_e = try_get_qwen4_aot_pipe_entry(
      dev, has_gate ? Qwen4AotKernel::PagedQsaReduceGated
                    : Qwen4AotKernel::PagedQsaReduce);
  if (!stage1_e.pipe || !reduce_e.pipe ||
      stage1_e.simd_width != kQsaSimdWidth ||
      stage1_e.max_tg_threads < kQsaSplitKThreads ||
      reduce_e.max_tg_threads < static_cast<uint32_t>(head_dim)) {
    return nullptr;
  }
  if (has_gate) {
    const auto &stage1_gated_e = try_get_qwen4_aot_pipe_entry(
        dev, paged_qsa_splitk_kernel(head_dim, is_int8, 2, /*has_gate=*/true));
    if (!stage1_gated_e.pipe ||
        stage1_gated_e.simd_width != kQsaSimdWidth ||
        stage1_gated_e.max_tg_threads < kQsaSplitKThreads) {
      return nullptr;
    }
  }

  auto prim = std::make_shared<Qwen4PagedQsaAttentionBatch>(
      stream, scale, page_size, block_size, is_int8, head_dim, has_tree_mask,
      max_active_tokens, has_gate, static_cast<uint32_t>(gate_mode),
      logical_max_pages);
  std::vector<array> inputs{q,  kp,    vp,  std::move(ks), std::move(vs), bt,
                            r2l, qends, sel, dense,         std::move(anc),
                            std::move(anchors)};
  if (has_gate) {
    inputs.push_back(*reinterpret_cast<array *>(gate_buf));
  }
  Shape out_shape = has_gate
                        ? Shape{1, total_rows, num_q_heads * head_dim}
                        : q.shape();
  array out(std::move(out_shape), q.dtype(), prim, std::move(inputs));
  return reinterpret_cast<mlx_array *>(new array(std::move(out)));
}

// ============================================================================
// Fused Paged QSA Indexer Score + 11-Bit Radix Top-K Select
// ============================================================================

struct PagedIndexerParams {
  uint32_t total_rows;
  uint32_t num_lanes;
  uint32_t head_dim;
  uint32_t topk;
  uint32_t max_blocks;
  uint32_t max_pages_per_lane;
  uint32_t index_rows_per_page;
  uint32_t score_stride;
  uint32_t row_offset;
  float scale;
  uint32_t num_pages;
  uint32_t tg_threads;
  uint32_t num_inline_tiles;
  uint32_t emit_scores;
  uint32_t num_parts;
  uint32_t tile_stride;
  uint32_t tile_spans[16];
};
static_assert(sizeof(PagedIndexerParams) == 128, "PagedIndexerParams ABI");

struct PagedIndexerResidencyParams {
  uint32_t res_words;       // words per lane (or total words in 1D mode)
  float bonus_scale;        // >= 0.0f (used by bias_resident_scores; 0.0f elsewhere)
  uint32_t lane_res_words;  // 0 = 1D shared resident_bits[res_words]; >0 = 2D [num_lanes, lane_res_words]
  uint32_t num_lanes;       // bounds check for 2D mode (0 in 1D mode)
};
static_assert(sizeof(PagedIndexerResidencyParams) == 16,
              "PagedIndexerResidencyParams ABI");

class Qwen4PagedIndexerSelect final : public mlx::core::fast::Custom {
public:
  Qwen4PagedIndexerSelect(
      mlx::core::Stream s, int topk, int max_blocks,
      std::vector<uint32_t> inline_tiles = {},
      uint32_t max_span_len = 0u,
      bool emit_scores = false,
      bool allow_nax = !mlx::core::qwen4_precision::nax_disabled(),
      std::vector<uint32_t> row_nb = {},
      bool dual_resident = false,
      float residency_bonus = 0.0f,
      bool resident_only = false)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4PagedIndexerSelect has no fallback");
               }),
        topk_(topk),
        max_blocks_(max_blocks),
        inline_tiles_(std::move(inline_tiles)),
        max_span_len_(max_span_len),
        emit_scores_(emit_scores),
        allow_nax_(allow_nax),
        row_nb_(std::move(row_nb)),
        dual_resident_(dual_resident),
        residency_bonus_(residency_bonus),
        resident_only_(resident_only) {}

  DEFINE_NAME(Qwen4PagedIndexerSelect)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4PagedIndexerSelect &>(other);
    return topk_ == o.topk_ && max_blocks_ == o.max_blocks_ &&
           max_span_len_ == o.max_span_len_ &&
           emit_scores_ == o.emit_scores_ &&
           allow_nax_ == o.allow_nax_ &&
           dual_resident_ == o.dual_resident_ &&
           residency_bonus_ == o.residency_bonus_ &&
           resident_only_ == o.resident_only_ &&
           inline_tiles_ == o.inline_tiles_ &&
           row_nb_ == o.row_nb_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    if (emit_scores_ || dual_resident_) {
      return {Shape{inputs[0].shape(0), topk_},
              Shape{inputs[0].shape(0), topk_}};
    }
    return {Shape{inputs[0].shape(0), topk_}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4PagedIndexerSelect requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4PagedIndexerSelect is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [iq_rot, plane, block_tables, row_to_lane, nb_per_row]
    //         (+ [resident_bits] when dual_resident_ || resident_only_)
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const bool has_resident = dual_resident_ || resident_only_;
    const bool plane_is_fp8 = (bound[1].dtype() == mlx::core::uint8);
    const uint32_t total_rows = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t head_dim = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t num_pages = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t index_rows_per_page = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t bt_num_lanes = static_cast<uint32_t>(bound[2].shape(0));
    const uint32_t max_pages_per_lane = static_cast<uint32_t>(bound[2].shape(1));
    const uint32_t topk = static_cast<uint32_t>(topk_);
    const uint32_t max_blocks = static_cast<uint32_t>(std::max(0, max_blocks_));
    const float scale =
        (1.0f / std::sqrt(static_cast<float>(head_dim))) *
        (plane_is_fp8 ? 256.0f : 1.0f);
    const uint32_t emit_flag = emit_scores_ ? 1u : 0u;

    uint32_t res_words = 0u;
    uint32_t lane_res_words = 0u;
    uint32_t num_lanes = 0u;
    if (has_resident) {
      if (bound[5].ndim() == 2) {
        const uint32_t nl = static_cast<uint32_t>(bound[5].shape(0));
        const uint32_t lrw = static_cast<uint32_t>(bound[5].shape(1));
        if (nl > 0u && lrw > 0u) {
          res_words = lrw;
          lane_res_words = lrw;
          num_lanes = nl;
        }
      } else {
        res_words = static_cast<uint32_t>(bound[5].shape(0));
      }
    }
    const PagedIndexerResidencyParams res_params{
        res_words, 0.0f, lane_res_words, num_lanes};
    const uint32_t dummy_res_word = 0u;
    auto bind_resident_bits = [&](int slot) {
      if (res_words > 0u) {
        enc.set_input_array(bound[5], slot);
      } else {
        enc.set_bytes(dummy_res_word, slot);
      }
    };

    const Qwen4AotPipeEntry *select_entry_ptr = nullptr;
    uint32_t tg_threads = 32u;
    if (!resident_only_) {
      select_entry_ptr = &get_qwen4_aot_pipe_entry(
          d, emit_scores_ ? Qwen4AotKernel::PagedIndexerSelectRadix11Scores
                          : Qwen4AotKernel::PagedIndexerSelectRadix11);
      tg_threads = std::min<uint32_t>(
          1024u, floor_pow2_u32(select_entry_ptr->max_tg_threads));
    }

    const Qwen4AotPipeEntry *select_res_entry_ptr = nullptr;
    uint32_t res_tg_threads = 32u;
    if (has_resident) {
      select_res_entry_ptr = &get_qwen4_aot_pipe_entry(
          d, Qwen4AotKernel::PagedIndexerSelectRadix11Resident);
      res_tg_threads = std::min<uint32_t>(
          1024u, floor_pow2_u32(select_res_entry_ptr->max_tg_threads));
    }

    const Qwen4AotPipeEntry *bias_entry_ptr = nullptr;
    uint32_t bias_tg_threads = 32u;
    if (dual_resident_ && residency_bonus_ > 0.0f) {
      bias_entry_ptr = &get_qwen4_aot_pipe_entry(
          d, Qwen4AotKernel::PagedIndexerBiasResidentScores);
      bias_tg_threads = std::min<uint32_t>(
          1024u, floor_pow2_u32(bias_entry_ptr->max_tg_threads));
    }

    // Fast path: when !emit_scores and all rows have nb <= topk (or when
    // emit_scores and max_blocks == 0, or resident_only with empty bitmap),
    // skip scoring and emit directly.
    if ((!emit_scores_ && max_blocks <= topk) ||
        (emit_scores_ && max_blocks == 0u) ||
        (resident_only_ && res_words == 0u)) {
      auto dummy_scores = make_temp_array({1}, mlx::core::float32, enc);
      if (has_resident) {
        const PagedIndexerParams res_sel_params{
            total_rows, bt_num_lanes, head_dim, topk, max_blocks,
            max_pages_per_lane, index_rows_per_page, 1u, 0u,
            scale, num_pages, res_tg_threads, 0u, 0u, 0u, 1u, {}};
        enc.set_compute_pipeline_state(select_res_entry_ptr->pipe);
        enc.set_input_array(dummy_scores, 0);
        enc.set_input_array(bound[4], 1);
        bind_resident_bits(2);
        enc.set_output_array(outputs[0], 3);
        enc.set_bytes(res_sel_params, 4);
        enc.set_bytes(res_params, 5);
        enc.set_input_array(bound[3], 6);
        enc.dispatch_threadgroups(MTL::Size(total_rows, 1u, 1u),
                                  MTL::Size(res_tg_threads, 1u, 1u));
      }
      if (!resident_only_) {
        const PagedIndexerParams params{
            total_rows, bt_num_lanes, head_dim, topk, max_blocks,
            max_pages_per_lane, index_rows_per_page, 1u, 0u,
            scale, num_pages, tg_threads, 0u, emit_flag, 0u, 1u, {}};
        array &all_out = dual_resident_ ? outputs[1] : outputs[0];
        enc.set_compute_pipeline_state(select_entry_ptr->pipe);
        enc.set_input_array(dummy_scores, 0);
        enc.set_input_array(bound[4], 1);
        enc.set_output_array(all_out, 2);
        enc.set_bytes(params, 3);
        if (emit_scores_) {
          enc.set_output_array(outputs[1], 4);
        }
        enc.dispatch_threadgroups(MTL::Size(total_rows, 1u, 1u),
                                  MTL::Size(tg_threads, 1u, 1u));
      }
      return;
    }

    const bool nax_avail = allow_nax_ && qwen4_nax_hw_enabled(d);
    MTL::ComputePipelineState *score_nax_pipe = nullptr;
    uint32_t nax_chunk_rows = 8u;
    bool score_nax_has_qres = false;
    // Only set when the loaded metallib exports a kernel proven to walk
    // `tile_begin..tile_end` (`p.tile_stride`) on 9..16-row spans (`*_v2` or
    // `*_resident*`); legacy `m16_qres` stays fail-closed on `<= 8` rows.
    bool score_nax_m16_multi_k = false;
    if (nax_avail) {
      if (resident_only_) {
        const auto &nax_res_e = try_get_qwen4_aot_pipe_entry(
            d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxResidentFp8
                            : Qwen4AotKernel::PagedIndexerScoreNaxResident);
        if (nax_res_e.pipe && nax_res_e.max_tg_threads >= 256u) {
          score_nax_pipe = nax_res_e.pipe;
          nax_chunk_rows = 16u;
          score_nax_has_qres = true;
          score_nax_m16_multi_k = true;
        }
      } else {
        const auto &nax_m16_qres_v2_e = try_get_qwen4_aot_pipe_entry(
            d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8V2
                            : Qwen4AotKernel::PagedIndexerScoreNaxM16QresV2);
        if (nax_m16_qres_v2_e.pipe && nax_m16_qres_v2_e.max_tg_threads >= 256u) {
          score_nax_pipe = nax_m16_qres_v2_e.pipe;
          nax_chunk_rows = 16u;
          score_nax_has_qres = true;
          score_nax_m16_multi_k = true;
        } else {
          const auto &nax_m16_qres_e = try_get_qwen4_aot_pipe_entry(
              d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8
                              : Qwen4AotKernel::PagedIndexerScoreNaxM16Qres);
          if (nax_m16_qres_e.pipe && nax_m16_qres_e.max_tg_threads >= 256u) {
            score_nax_pipe = nax_m16_qres_e.pipe;
            nax_chunk_rows = 16u;
            score_nax_has_qres = true;
          } else {
            const auto &nax_m16_e = try_get_qwen4_aot_pipe_entry(
                d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16Fp8
                                : Qwen4AotKernel::PagedIndexerScoreNaxM16);
            if (nax_m16_e.pipe && nax_m16_e.max_tg_threads >= 256u) {
              score_nax_pipe = nax_m16_e.pipe;
              nax_chunk_rows = 16u;
            } else {
              const auto &nax_m8_qres_e = try_get_qwen4_aot_pipe_entry(
                  d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxQresFp8
                                  : Qwen4AotKernel::PagedIndexerScoreNaxQres);
              if (nax_m8_qres_e.pipe && nax_m8_qres_e.max_tg_threads >= 256u) {
                score_nax_pipe = nax_m8_qres_e.pipe;
                score_nax_has_qres = true;
              } else {
                const auto &nax_m8_e = try_get_qwen4_aot_pipe_entry(
                    d, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxFp8
                                    : Qwen4AotKernel::PagedIndexerScoreNax);
                if (nax_m8_e.pipe && nax_m8_e.max_tg_threads >= 256u) {
                  score_nax_pipe = nax_m8_e.pipe;
                }
              }
            }
          }
        }
      }
    }
    const Qwen4AotKernel simd_k = resident_only_
        ? (plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreSimdResidentFp8
                        : Qwen4AotKernel::PagedIndexerScoreSimdResident)
        : (plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreSimdFp8
                        : Qwen4AotKernel::PagedIndexerScoreSimd);
    auto *score_simd_pipe = get_qwen4_aot_pipe_entry(d, simd_k).pipe;

    const bool eligible_2stage_geom =
        (max_blocks > 2048u && max_blocks >= 4u * topk && topk <= 2048u);
    const bool want_2stage_pipes = !resident_only_ && eligible_2stage_geom;
    const Qwen4AotPipeEntry part_entry = want_2stage_pipes
        ? try_get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::PagedIndexerSelectRadix11Part)
        : Qwen4AotPipeEntry{};
    const Qwen4AotPipeEntry merge_entry = (part_entry.pipe && part_entry.max_tg_threads >= 32u)
        ? try_get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::PagedIndexerSelectRadix11Merge)
        : Qwen4AotPipeEntry{};
    const bool can_2stage =
        (part_entry.pipe != nullptr && part_entry.max_tg_threads >= 32u &&
         merge_entry.pipe != nullptr && merge_entry.max_tg_threads >= 32u);

    const bool want_2stage_res_pipes =
        has_resident && res_words > 0u && eligible_2stage_geom;
    const Qwen4AotPipeEntry select_res_part_entry = want_2stage_res_pipes
        ? try_get_qwen4_aot_pipe_entry(
              d, Qwen4AotKernel::PagedIndexerSelectRadix11ResidentPart)
        : Qwen4AotPipeEntry{};
    const Qwen4AotPipeEntry select_res_merge_entry =
        (select_res_part_entry.pipe && select_res_part_entry.max_tg_threads >= 32u)
        ? try_get_qwen4_aot_pipe_entry(
              d, Qwen4AotKernel::PagedIndexerSelectRadix11ResidentMerge)
        : Qwen4AotPipeEntry{};
    const bool can_2stage_res_pipes =
        (select_res_part_entry.pipe != nullptr &&
         select_res_part_entry.max_tg_threads >= 32u &&
         select_res_merge_entry.pipe != nullptr &&
         select_res_merge_entry.max_tg_threads >= 32u);
    const uint32_t cores =
        static_cast<uint32_t>(std::max(1, mlx_gpu_core_count()));

    // Raised score buffer budget (32M floats = 128 MiB) & lifted 1024-row cap,
    // with per-tile ragged `tile_max_blocks` when host `nb_per_row` was captured.
    constexpr uint32_t kMaxTileRows = 65535u;
    constexpr uint64_t kMaxScoreFloats = 32ull * 1024ull * 1024ull; // 128 MiB cap
    auto round_up_32 = [](uint32_t n) -> uint32_t {
      const uint64_t r =
          ((static_cast<uint64_t>(std::max<uint32_t>(n, 1u)) + 31ull) / 32ull) * 32ull;
      if (r > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        throw std::runtime_error("Qwen4PagedIndexerSelect: score_stride overflow");
      }
      return static_cast<uint32_t>(r);
    };
    struct TilePlan {
      uint32_t r0;
      uint32_t rows;
      uint32_t max_blocks;
      uint32_t score_stride;
    };
    std::vector<TilePlan> tiles;
    uint64_t max_scratch_floats = 1ull;
    const bool has_row_nb = (row_nb_.size() == static_cast<size_t>(total_rows));
    if (has_row_nb) {
      uint32_t r0 = 0u;
      while (r0 < total_rows) {
        uint32_t cur_max_nb = 0u;
        uint32_t r_end = r0;
        while (r_end < total_rows && (r_end - r0) < kMaxTileRows) {
          const uint32_t cand_max_nb = std::max(cur_max_nb, row_nb_[r_end]);
          const uint32_t cand_stride = round_up_32(cand_max_nb);
          const uint64_t cand_floats =
              static_cast<uint64_t>(r_end - r0 + 1u) * static_cast<uint64_t>(cand_stride);
          if (r_end > r0 && cand_floats > kMaxScoreFloats) {
            break;
          }
          cur_max_nb = cand_max_nb;
          ++r_end;
        }
        uint32_t tile_rows = r_end - r0;
        if (r_end < total_rows && tile_rows > nax_chunk_rows) {
          tile_rows = (tile_rows / nax_chunk_rows) * nax_chunk_rows;
          cur_max_nb = 0u;
          for (uint32_t i = 0u; i < tile_rows; ++i) {
            cur_max_nb = std::max(cur_max_nb, row_nb_[r0 + i]);
          }
        }
        const uint32_t tile_stride = round_up_32(cur_max_nb);
        const uint64_t tile_floats = std::max<uint64_t>(
            1ull, static_cast<uint64_t>(tile_rows) * static_cast<uint64_t>(tile_stride));
        max_scratch_floats = std::max(max_scratch_floats, tile_floats);
        tiles.push_back(TilePlan{r0, tile_rows, cur_max_nb, tile_stride});
        r0 += tile_rows;
      }
    } else {
      const uint32_t score_stride = round_up_32(max_blocks);
      const uint64_t raw_budget_rows = kMaxScoreFloats / static_cast<uint64_t>(score_stride);
      const uint32_t budgeted_rows = (raw_budget_rows >= nax_chunk_rows)
          ? static_cast<uint32_t>(
                std::min<uint64_t>(
                    kMaxTileRows, (raw_budget_rows / nax_chunk_rows) * nax_chunk_rows))
          : static_cast<uint32_t>(std::max<uint64_t>(1ull, raw_budget_rows));
      const uint32_t tile_cap = std::min(kMaxTileRows, budgeted_rows);
      for (uint32_t r0 = 0u; r0 < total_rows; r0 += tile_cap) {
        const uint32_t tile_rows = std::min(tile_cap, total_rows - r0);
        const uint64_t tile_floats = std::max<uint64_t>(
            1ull, static_cast<uint64_t>(tile_rows) * static_cast<uint64_t>(score_stride));
        max_scratch_floats = std::max(max_scratch_floats, tile_floats);
        tiles.push_back(TilePlan{r0, tile_rows, max_blocks, score_stride});
      }
    }

    // On single-tile decode / multi-lane decode (`total_rows <= 32`), active
    // row count T fluctuates across cycles (e.g. 1..32 across speculative tree
    // widths and concurrent lanes) while `max_blocks` grows every 32 tokens.
    // Without bucketing, each `(T, max_blocks)` hits a distinct 6.25% MLX
    // BufferCache size class, triggering `device->newBuffer` +
    // `MTLResidencySet::commit` churn on `"mlx-model"` across all 10 QSA
    // layers. Bucket only the backing allocation size (`PagedIndexerParams`
    // keeps the exact `tile_rows` and `tile_score_stride`).
    uint64_t alloc_scratch_floats = max_scratch_floats;
    if (tiles.size() == 1u && total_rows <= 32u && max_scratch_floats > 1ull) {
      const uint32_t alloc_rows =
          (total_rows <= 8u) ? 8u : ((total_rows <= 16u) ? 16u : 32u);
      const uint64_t stride_bucket =
          ((static_cast<uint64_t>(tiles[0].score_stride) + 4095ull) / 4096ull) * 4096ull;
      const uint64_t bucketed = static_cast<uint64_t>(alloc_rows) * stride_bucket;
      alloc_scratch_floats = std::max<uint64_t>(
          max_scratch_floats, std::min<uint64_t>(kMaxScoreFloats, bucketed));
    }
    if (alloc_scratch_floats > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
      throw std::runtime_error(
          "Qwen4PagedIndexerSelect: score scratch buffer exceeds int32 shape limit");
    }
    auto scores = make_temp_array(
        {static_cast<int>(alloc_scratch_floats)}, mlx::core::float32, enc);

    // Precompute 2-stage chunked radix11 plan across all tiles so we can hoist
    // and bucket one `(cand_ids, cand_scores)` scratch pair (reused across
    // tiles and across resident Step A / all-blocks Step B):
    //   - Decode/verify (`tile_rows <= 32`): active from > 8K ctx (> 2048 blocks),
    //     balancing Stage 1 vs Stage 2 (`sqrt(N / K)`) while keeping >= 2:1
    //     Stage-1 reduction (`tile_max_blocks / (2 * topk)`).
    //   - Prefill (`tile_rows > 32`): active past 32K ctx (> 8192 blocks) so each
    //     partition fits in register pass1 cache (`<= 16 * tg_part`), eliminating
    //     the 3-4x DRAM re-read cliff at 64K/128K context.
    constexpr uint64_t kMaxCandElems = 16ull * 1024ull * 1024ull; // 128 MiB cap
    struct Tile2StagePlan {
      bool skip_score = false;
      bool use_2stage_res = false;
      bool use_2stage = false;
      uint32_t num_parts = 1u;
      uint32_t tg_part = 512u;
      uint32_t tg_merge = 1024u;
      uint32_t tg_res_part = 512u;
      uint32_t tg_res_merge = 1024u;
    };
    std::vector<Tile2StagePlan> tile_plans;
    tile_plans.reserve(tiles.size());
    uint64_t max_cand_elems = 0ull;
    for (const auto &tile : tiles) {
      Tile2StagePlan plan{};
      const uint32_t tile_rows = tile.rows;
      const uint32_t tile_max_blocks = tile.max_blocks;
      plan.skip_score =
          (!emit_scores_ && tile_max_blocks <= topk) ||
          (emit_scores_ && tile_max_blocks == 0u);
      const bool is_decode_tile = (tile_rows <= 32u);
      const bool tile_2stage_geom =
          !plan.skip_score &&
          tile_max_blocks >= 4u * topk &&
          topk <= 2048u &&
          (is_decode_tile ? (tile_max_blocks > 2048u)
                          : (tile_max_blocks > 8192u));
      plan.use_2stage_res =
          tile_2stage_geom && has_resident && res_words > 0u && can_2stage_res_pipes;
      plan.use_2stage =
          tile_2stage_geom && !resident_only_ && can_2stage;
      if (plan.use_2stage_res || plan.use_2stage) {
        if (plan.use_2stage) {
          plan.tg_part = std::min<uint32_t>(
              512u, floor_pow2_u32(part_entry.max_tg_threads));
          plan.tg_merge = std::min<uint32_t>(
              1024u, floor_pow2_u32(merge_entry.max_tg_threads));
        }
        if (plan.use_2stage_res) {
          plan.tg_res_part = std::min<uint32_t>(
              512u, floor_pow2_u32(select_res_part_entry.max_tg_threads));
          plan.tg_res_merge = std::min<uint32_t>(
              1024u, floor_pow2_u32(select_res_merge_entry.max_tg_threads));
        }
        const uint32_t eff_tg_part =
            (plan.use_2stage_res && plan.use_2stage)
                ? std::min(plan.tg_part, plan.tg_res_part)
                : (plan.use_2stage_res ? plan.tg_res_part : plan.tg_part);
        const uint32_t eff_tg_merge =
            (plan.use_2stage_res && plan.use_2stage)
                ? std::min(plan.tg_merge, plan.tg_res_merge)
                : (plan.use_2stage_res ? plan.tg_res_merge : plan.tg_merge);
        const uint32_t part_cache_cap = 16u * eff_tg_part;
        const uint32_t merge_cache_cap = 16u * eff_tg_merge;
        const uint32_t max_p = std::min<uint32_t>(
            32u, std::min<uint32_t>(
                     merge_cache_cap / topk, tile_max_blocks / (2u * topk)));
        const uint32_t cache_p =
            (tile_max_blocks + part_cache_cap - 1u) / part_cache_cap;
        if (is_decode_tile) {
          const uint32_t target_tgs = std::max<uint32_t>(32u, cores);
          const uint32_t occ_p = (target_tgs + tile_rows - 1u) / tile_rows;
          const uint32_t balanced_p = std::max<uint32_t>(
              2u,
              static_cast<uint32_t>(std::ceil(
                  std::sqrt(static_cast<double>(tile_max_blocks) /
                            static_cast<double>(topk)))));
          const uint32_t want_p = std::max<uint32_t>(
              2u, std::max(cache_p, std::min(occ_p, balanced_p)));
          plan.num_parts = std::min(max_p, want_p);
        } else {
          const uint32_t want_p = std::max<uint32_t>(2u, cache_p);
          plan.num_parts = std::min(max_p, want_p);
        }
        const uint64_t raw_cand =
            static_cast<uint64_t>(tile_rows) *
            static_cast<uint64_t>(plan.num_parts) *
            static_cast<uint64_t>(topk);
        if (plan.num_parts < 2u || raw_cand > kMaxCandElems) {
          plan.use_2stage_res = false;
          plan.use_2stage = false;
          plan.num_parts = 1u;
        } else {
          uint64_t tile_cand = raw_cand;
          if (is_decode_tile) {
            const uint32_t alloc_cand_rows =
                (tile_rows <= 8u) ? 8u : ((tile_rows <= 16u) ? 16u : 32u);
            const uint32_t alloc_cand_parts =
                (plan.num_parts <= 4u) ? 4u
                : (plan.num_parts <= 8u) ? 8u
                : (plan.num_parts <= 16u) ? 16u
                : 32u;
            const uint64_t bucketed_cand =
                static_cast<uint64_t>(alloc_cand_rows) *
                static_cast<uint64_t>(alloc_cand_parts) *
                static_cast<uint64_t>(topk);
            tile_cand = std::max<uint64_t>(
                raw_cand, std::min<uint64_t>(kMaxCandElems, bucketed_cand));
          }
          max_cand_elems = std::max(max_cand_elems, tile_cand);
        }
      }
      tile_plans.push_back(plan);
    }

    std::optional<array> cand_ids_opt;
    std::optional<array> cand_scores_opt;
    if (max_cand_elems > 0ull) {
      if (max_cand_elems >
          static_cast<uint64_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(
            "Qwen4PagedIndexerSelect: candidate scratch buffer exceeds int32 shape limit");
      }
      cand_ids_opt.emplace(make_temp_array(
          {static_cast<int>(max_cand_elems)}, mlx::core::int32, enc));
      cand_scores_opt.emplace(make_temp_array(
          {static_cast<int>(max_cand_elems)}, mlx::core::float32, enc));
    }

    for (size_t ti = 0; ti < tiles.size(); ++ti) {
      const auto &tile = tiles[ti];
      const auto &plan = tile_plans[ti];
      const uint32_t r0 = tile.r0;
      const uint32_t tile_rows = tile.rows;
      const uint32_t tile_max_blocks = tile.max_blocks;
      const uint32_t tile_score_stride = tile.score_stride;
      const bool skip_score = plan.skip_score;
      const bool use_inline = !inline_tiles_.empty() &&
                              tile_rows == total_rows && r0 == 0u &&
                              max_span_len_ <= nax_chunk_rows;
      const bool use_nax = (score_nax_pipe != nullptr) &&
          (use_inline ? (max_span_len_ >= 4u) : (tile_rows >= 4u));
      PagedIndexerParams params{
          tile_rows, bt_num_lanes, head_dim, topk, tile_max_blocks,
          max_pages_per_lane, index_rows_per_page, tile_score_stride, r0,
          scale, num_pages, tg_threads,
          (use_nax && use_inline) ? static_cast<uint32_t>(inline_tiles_.size()) : 0u,
          emit_flag, 0u, 1u, {}};
      if (use_nax && use_inline) {
        for (size_t i = 0; i < inline_tiles_.size(); ++i) {
          params.tile_spans[i] = inline_tiles_[i];
        }
      }

      if (!skip_score) {
        const uint32_t tile_block_groups = (tile_max_blocks + 31u) / 32u;
        const uint32_t grid_q = use_nax
            ? (use_inline ? static_cast<uint32_t>(inline_tiles_.size())
                          : ((tile_rows + nax_chunk_rows - 1u) / nax_chunk_rows))
            : tile_rows;
        uint32_t score_grid_y = tile_block_groups;
        if (use_nax) {
          // Both `<= 8` and `9..16` direct-device Q paths in `paged_indexer.metal`
          // support multi-K-tile software prefetch via `p.tile_stride` once the
          // metallib exports `*_v2` or `*_resident*` (`score_nax_m16_multi_k`).
          // Legacy `m16_qres` metallibs stay restricted to `<= 8`-row spans so
          // their single-tile `9..16` branch never leaves K tiles unwritten.
          const bool allow_multi_k =
              score_nax_m16_multi_k ||
              (score_nax_has_qres &&
               (use_inline ? (max_span_len_ <= 8u) : (tile_rows <= 8u)));
          if (allow_multi_k && tile_block_groups > 1u) {
            const uint32_t min_y = std::max<uint32_t>(
                1u, (2u * cores + grid_q - 1u) / grid_q);
            const uint32_t target_tiles = (grid_q >= 2u * cores) ? 8u : 4u;
            const uint32_t reduced_y =
                (tile_block_groups + target_tiles - 1u) / target_tiles;
            if (reduced_y >= min_y) {
              score_grid_y = reduced_y;
            } else if (target_tiles > 4u) {
              const uint32_t quarter = (tile_block_groups + 3u) / 4u;
              if (quarter >= min_y) {
                score_grid_y = quarter;
              }
            }
          }
          params.tile_stride = score_grid_y;
        }
        enc.set_compute_pipeline_state(use_nax ? score_nax_pipe : score_simd_pipe);
        enc.set_input_array(bound[0], 0);
        bind_paged_qsa_pool_plane(enc, bound[1], inputs[1], 1); // zero-charge paged plane
        enc.set_input_array(bound[2], 2);
        enc.set_input_array(bound[3], 3);
        enc.set_input_array(bound[4], 4);
        enc.set_output_array(scores, 5);
        enc.set_bytes(params, 6);
        if (resident_only_) {
          bind_resident_bits(7);
          enc.set_bytes(res_params, 8);
        }
        // Q-in-X / K-in-Y grid shares the same K block slice across adjacent X TGs.
        enc.dispatch_threadgroups(MTL::Size(grid_q, score_grid_y, 1u),
                                  MTL::Size(256u, 1u, 1u));
      }

      const bool use_2stage_res = plan.use_2stage_res;
      const bool use_2stage = plan.use_2stage;
      const uint32_t num_parts = plan.num_parts;
      const uint32_t tg_part = plan.tg_part;
      const uint32_t tg_merge = plan.tg_merge;
      const uint32_t tg_res_part = plan.tg_res_part;
      const uint32_t tg_res_merge = plan.tg_res_merge;

      // Dual / Resident-only Step A: select strictly resident top-k into outputs[0].
      if (has_resident) {
        if (use_2stage_res) {
          PagedIndexerParams res_part_params = params;
          res_part_params.tg_threads = tg_res_part;
          res_part_params.num_parts = num_parts;
          enc.set_compute_pipeline_state(select_res_part_entry.pipe);
          enc.set_input_array(scores, 0);
          enc.set_input_array(bound[4], 1);
          bind_resident_bits(2);
          enc.set_output_array(*cand_ids_opt, 3);
          enc.set_output_array(*cand_scores_opt, 4);
          enc.set_bytes(res_part_params, 5);
          enc.set_bytes(res_params, 6);
          enc.set_input_array(bound[3], 7);
          enc.dispatch_threadgroups(MTL::Size(tile_rows, num_parts, 1u),
                                    MTL::Size(tg_res_part, 1u, 1u));

          PagedIndexerParams res_merge_params = params;
          res_merge_params.tg_threads = tg_res_merge;
          res_merge_params.num_parts = num_parts;
          enc.set_compute_pipeline_state(select_res_merge_entry.pipe);
          enc.set_input_array(*cand_ids_opt, 0);
          enc.set_input_array(*cand_scores_opt, 1);
          enc.set_input_array(bound[4], 2);
          enc.set_output_array(outputs[0], 3);
          enc.set_bytes(res_merge_params, 4);
          enc.dispatch_threadgroups(MTL::Size(tile_rows, 1u, 1u),
                                    MTL::Size(tg_res_merge, 1u, 1u));
        } else {
          PagedIndexerParams res_sel_params = params;
          res_sel_params.tg_threads = res_tg_threads;
          enc.set_compute_pipeline_state(select_res_entry_ptr->pipe);
          enc.set_input_array(scores, 0);
          enc.set_input_array(bound[4], 1);
          bind_resident_bits(2);
          enc.set_output_array(outputs[0], 3);
          enc.set_bytes(res_sel_params, 4);
          enc.set_bytes(res_params, 5);
          enc.set_input_array(bound[3], 6);
          enc.dispatch_threadgroups(MTL::Size(tile_rows, 1u, 1u),
                                    MTL::Size(res_tg_threads, 1u, 1u));
        }
      }
      if (resident_only_) {
        continue;
      }

      // Dual mode Step A.5: when residency_bonus_ > 0, bias resident block
      // scores in-place before Step B (`sel_all`) so both 1-stage and 2-stage
      // (`_part` + `_merge`) see identical biased scores while Step A
      // (`sel_res`) stays 100% unbiased. Zero overhead when bonus == 0.0f.
      if (dual_resident_ && residency_bonus_ > 0.0f && res_words > 0u && !skip_score) {
        PagedIndexerParams bias_params = params;
        bias_params.tg_threads = bias_tg_threads;
        const PagedIndexerResidencyParams bias_res_params{
            res_words, residency_bonus_, lane_res_words, num_lanes};
        enc.set_compute_pipeline_state(bias_entry_ptr->pipe);
        enc.set_output_array(scores, 0);
        enc.set_input_array(bound[4], 1);
        bind_resident_bits(2);
        enc.set_bytes(bias_params, 3);
        enc.set_bytes(bias_res_params, 4);
        enc.set_input_array(bound[3], 5);
        enc.dispatch_threadgroups(MTL::Size(tile_rows, 1u, 1u),
                                  MTL::Size(bias_tg_threads, 1u, 1u));
      }

      array &all_select_out = dual_resident_ ? outputs[1] : outputs[0];
      if (use_2stage) {
        PagedIndexerParams part_params = params;
        part_params.tg_threads = tg_part;
        part_params.num_parts = num_parts;
        enc.set_compute_pipeline_state(part_entry.pipe);
        enc.set_input_array(scores, 0);
        enc.set_input_array(bound[4], 1);
        enc.set_output_array(*cand_ids_opt, 2);
        enc.set_output_array(*cand_scores_opt, 3);
        enc.set_bytes(part_params, 4);
        enc.dispatch_threadgroups(MTL::Size(tile_rows, num_parts, 1u),
                                  MTL::Size(tg_part, 1u, 1u));

        PagedIndexerParams merge_params = params;
        merge_params.tg_threads = tg_merge;
        merge_params.num_parts = num_parts;
        const float dummy_f32 = 0.0f;
        enc.set_compute_pipeline_state(merge_entry.pipe);
        enc.set_input_array(*cand_ids_opt, 0);
        enc.set_input_array(*cand_scores_opt, 1);
        enc.set_input_array(scores, 2);
        enc.set_input_array(bound[4], 3);
        enc.set_output_array(all_select_out, 4);
        if (emit_scores_) {
          enc.set_output_array(outputs[1], 5);
        } else {
          enc.set_bytes(dummy_f32, 5);
        }
        enc.set_bytes(merge_params, 6);
        enc.dispatch_threadgroups(MTL::Size(tile_rows, 1u, 1u),
                                  MTL::Size(tg_merge, 1u, 1u));
      } else {
        enc.set_compute_pipeline_state(select_entry_ptr->pipe);
        enc.set_input_array(scores, 0);
        enc.set_input_array(bound[4], 1);
        enc.set_output_array(all_select_out, 2);
        enc.set_bytes(params, 3);
        if (emit_scores_) {
          enc.set_output_array(outputs[1], 4);
        }
        enc.dispatch_threadgroups(MTL::Size(tile_rows, 1u, 1u),
                                  MTL::Size(tg_threads, 1u, 1u));
      }
    }
  }

private:
  int topk_;
  int max_blocks_;
  std::vector<uint32_t> inline_tiles_;
  uint32_t max_span_len_;
  bool emit_scores_;
  bool allow_nax_;
  std::vector<uint32_t> row_nb_;
  bool dual_resident_;
  float residency_bonus_;
  bool resident_only_;
};

// ============================================================================
// Fused 1-TG Sparse Tree Top-K Merge (`qwen4_merge_sparse_tree_topk`)
// ============================================================================

struct MergeSparseTreeTopkParams {
  uint32_t total_rows;
  uint32_t topk;
  uint32_t max_extra;
  uint32_t prefer_latest_on_tie;
  uint32_t score_from_qk;
  uint32_t k_new;
  float idx_scale;
  uint32_t valid_is_u8;
};
static_assert(sizeof(MergeSparseTreeTopkParams) == 32,
              "MergeSparseTreeTopkParams ABI");

class Qwen4MergeSparseTreeTopk final : public mlx::core::fast::Custom {
public:
  Qwen4MergeSparseTreeTopk(mlx::core::Stream s, bool prefer_latest_on_tie,
                           bool score_from_qk, float idx_scale,
                           bool valid_is_u8)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4MergeSparseTreeTopk has no fallback");
               }),
        prefer_latest_on_tie_(prefer_latest_on_tie),
        score_from_qk_(score_from_qk),
        idx_scale_(score_from_qk ? idx_scale : 0.0f),
        valid_is_u8_(valid_is_u8) {}

  DEFINE_NAME(Qwen4MergeSparseTreeTopk)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4MergeSparseTreeTopk &>(other);
    return prefer_latest_on_tie_ == o.prefer_latest_on_tie_ &&
           score_from_qk_ == o.score_from_qk_ &&
           idx_scale_ == o.idx_scale_ &&
           valid_is_u8_ == o.valid_is_u8_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    return {inputs[0].shape(), Shape{inputs[0].shape(0)}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4MergeSparseTreeTopk requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4MergeSparseTreeTopk is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // inputs:
    //   score_from_qk == false:
    //     [sel_old, scores_old, valid_new, init_ancestors, bmasks_new, scores_new]
    //   score_from_qk == true:
    //     [sel_old, scores_old, valid_new, init_ancestors, bmasks_new, iq_rot, new_block_keys, row_new_uid]
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t total_rows = static_cast<uint32_t>(bound[0].shape(0));
    const uint32_t topk = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t max_extra = static_cast<uint32_t>(bound[2].shape(1));
    const uint32_t k_new =
        score_from_qk_ ? static_cast<uint32_t>(bound[6].shape(0)) : 0u;
    const uint32_t dummy_u32 = 0u;

    const MergeSparseTreeTopkParams params{
        total_rows,
        topk,
        max_extra,
        prefer_latest_on_tie_ ? 1u : 0u,
        score_from_qk_ ? 1u : 0u,
        k_new,
        idx_scale_,
        valid_is_u8_ ? 1u : 0u};

    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::MergeSparseTreeTopk).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(bound[1], 1);
    if (!score_from_qk_) {
      enc.set_input_array(bound[5], 2);
    } else {
      enc.set_bytes(dummy_u32, 2);
    }
    enc.set_input_array(bound[2], 3);
    enc.set_input_array(bound[3], 4);
    enc.set_input_array(bound[4], 5);
    if (score_from_qk_) {
      enc.set_input_array(bound[5], 6);
      enc.set_input_array(bound[6], 7);
      enc.set_input_array(bound[7], 8);
    } else {
      enc.set_bytes(dummy_u32, 6);
      enc.set_bytes(dummy_u32, 7);
      enc.set_bytes(dummy_u32, 8);
    }
    enc.set_output_array(outputs[0], 9);
    enc.set_output_array(outputs[1], 10);
    enc.set_bytes(params, 11);

    const size_t tg_bytes =
        ((2u * static_cast<size_t>(topk) * sizeof(uint32_t) + 15u) / 16u) * 16u;
    enc.set_threadgroup_memory_length(tg_bytes, 0);
    enc.dispatch_threadgroups(MTL::Size(total_rows, 1u, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  bool prefer_latest_on_tie_;
  bool score_from_qk_;
  float idx_scale_;
  bool valid_is_u8_;
};

// ============================================================================
// Single-Dispatch Bit-Exact AOT Affine Q8_0 `hc_down` + `/4` SiLU Epilogue
// ============================================================================

struct Qwen4HcDownParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t splits;
  float post_scale;
  uint32_t _pad0;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Qwen4HcDownParams) == 32, "Qwen4HcDownParams ABI");

class Qwen4HcDownAct final : public mlx::core::UnaryPrimitive {
public:
  Qwen4HcDownAct(mlx::core::Stream s, float post_scale)
      : UnaryPrimitive(s), post_scale_(post_scale) {}

  DEFINE_NAME(Qwen4HcDownAct)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    return post_scale_ == static_cast<const Qwen4HcDownAct &>(other).post_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    return {Shape{1, inputs[0].shape(1), inputs[1].shape(0)}};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4HcDownAct requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    // inputs: [x, w, scales, biases, silu_table]
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const uint32_t M = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t K = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));
    const Qwen4HcDownParams params{M, N, K, 1u, post_scale_, 0u, 0u, 0u};

    // Single AOT pipeline for all M = 1..=32: bit-exact ascending 256-block
    // accumulation matching `mixer_act_decode.metal.inc` and zero new pipelines
    // across R = 2..32.
    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::HcDownActQ8SplitkSimd).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    enc.set_input_array(zero_budget_alias(bound[3]), 3);
    enc.set_input_array(zero_budget_alias(bound[4]), 4);
    enc.set_output_array(out, 5);
    enc.set_bytes(params, 6);
    const uint32_t tile_rows = std::min<uint32_t>(M, 4u);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(tile_rows) * 40u * 32u * sizeof(float), 0);
    enc.dispatch_threadgroups(MTL::Size(N, (M + 3u) / 4u, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  float post_scale_;
};

// ============================================================================
// Single-Dispatch Fused `hc_down` (Row-Major or Tiled64 Q8_0) + `hc_inject`
// (`2 * sigmoid(w / 4)`) & Standalone Prefill `hc_inject_scale` Helper
// ============================================================================

struct Qwen4HcDownInjectParams {
  uint32_t M;
  uint32_t N_down;
  uint32_t N_inj;
  uint32_t K;
  float post_scale;
  uint32_t has_biases;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(Qwen4HcDownInjectParams) == 32,
              "Qwen4HcDownInjectParams ABI");

struct Qwen4InjectNormHcDownInjectParams {
  uint32_t hidden;
  uint32_t hc;
  uint32_t N_down;
  uint32_t N_inj;
  uint32_t K;
  uint32_t has_branch;
  uint32_t has_biases;
  uint32_t M;
  float eps;
  float post_scale;
  uint32_t _pad1;
  uint32_t _pad2;
};
static_assert(sizeof(Qwen4InjectNormHcDownInjectParams) == 48,
              "Qwen4InjectNormHcDownInjectParams ABI");

struct Qwen4HcInjectScaleParams {
  uint32_t count;
  float inv_hc;
  float mul_scale;
  uint32_t _pad0;
};
static_assert(sizeof(Qwen4HcInjectScaleParams) == 16,
              "Qwen4HcInjectScaleParams ABI");

class Qwen4HcDownInject final : public mlx::core::fast::Custom {
public:
  Qwen4HcDownInject(mlx::core::Stream s, bool is_tiled64, bool has_biases,
                    bool has_inject, float post_scale, uint32_t n_down,
                    uint32_t n_inj)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Qwen4HcDownInject has no fallback");
               }),
        is_tiled64_(is_tiled64),
        has_biases_(has_biases),
        has_inject_(has_inject),
        post_scale_(post_scale),
        n_down_(n_down),
        n_inj_(n_inj),
        allow_nax_(!mlx::core::qwen4_precision::nax_disabled()) {}

  DEFINE_NAME(Qwen4HcDownInject)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4HcDownInject &>(other);
    return is_tiled64_ == o.is_tiled64_ && has_biases_ == o.has_biases_ &&
           has_inject_ == o.has_inject_ && post_scale_ == o.post_scale_ &&
           n_down_ == o.n_down_ && n_inj_ == o.n_inj_ &&
           allow_nax_ == o.allow_nax_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    Shape down_shape = inputs[0].shape();
    down_shape.back() = static_cast<int>(n_down_);
    if (has_inject_) {
      Shape inj_shape = inputs[0].shape();
      inj_shape.back() = static_cast<int>(n_inj_);
      return {std::move(down_shape), std::move(inj_shape)};
    }
    return {std::move(down_shape)};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4HcDownInject requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4HcDownInject is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);

    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t K = static_cast<uint32_t>(bound[0].shape(-1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const uint32_t dummy_u32 = 0u;
    const Qwen4HcDownInjectParams params{
        M, n_down_, has_inject_ ? n_inj_ : 0u, K, post_scale_,
        has_biases_ ? 1u : 0u, 0u, 0u};

    if (is_tiled64_) {
      // inputs: [x, plane0, meta (, w_inject)]
      const uint32_t inj_tgs = has_inject_ ? n_inj_ : 0u;
      const uint32_t G = K / 32u;
      if (allow_nax_ && qwen4_nax_hw_enabled(d) && M >= 5u && M <= 32u &&
          (n_down_ % 16u) == 0u && (K % 32u) == 0u && G >= 32u &&
          get_qwen4_aot_caps(d).apple10) {
        const auto &nax_entry =
            try_get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::HcDownInjectTiled64Nax);
        if (auto *pipe = nax_entry.pipe; pipe && nax_entry.max_tg_threads >= 256u) {
          const int raw_cores = mlx_gpu_core_count();
          const uint32_t cores =
              raw_cores > 0 ? static_cast<uint32_t>(raw_cores) : 8u;
          const uint32_t n_tiles = n_down_ / 16u;
          const uint32_t target_tgs = 2u * cores;
          uint32_t splits =
              std::max<uint32_t>(2u, (target_tgs + n_tiles - 1u) / n_tiles);
          splits = std::min<uint32_t>(splits, std::min<uint32_t>(8u, G / 16u));

          auto partials = make_temp_array(
              {static_cast<int>(splits), static_cast<int>(M),
               static_cast<int>(n_down_)},
              mlx::core::float32, enc);

          // Stage 1: Apple10 NAX BN=16 split-K hc_down + fused hc_inject.
          const Qwen4HcDownInjectParams s1_params{
              M, n_down_, inj_tgs, K, post_scale_, 0u, splits, 0u};
          enc.set_compute_pipeline_state(pipe);
          enc.set_input_array(bound[0], 0);
          enc.set_input_array(zero_budget_alias(bound[1]), 1);
          enc.set_input_array(zero_budget_alias(bound[2]), 2);
          if (has_inject_) {
            enc.set_input_array(zero_budget_alias(bound[3]), 3);
          } else {
            enc.set_bytes(dummy_u32, 3);
          }
          enc.set_output_array(partials, 4);
          if (has_inject_) {
            enc.set_output_array(outputs[1], 5);
          } else {
            enc.set_bytes(dummy_u32, 5);
          }
          enc.set_bytes(s1_params, 6);
          enc.dispatch_threadgroups(MTL::Size(n_tiles * splits + inj_tgs, 1u, 1u),
                                    MTL::Size(256u, 1u, 1u));

          // Stage 2: reduce split-K partials + post_scale SiLU epilogue.
          const Qwen4HcDownInjectParams s2_params{
              M, n_down_, 0u, K, post_scale_, 0u, splits, 1u};
          const uint32_t total = M * n_down_;
          enc.set_compute_pipeline_state(pipe);
          enc.set_input_array(partials, 0);
          enc.set_bytes(dummy_u32, 1);
          enc.set_bytes(dummy_u32, 2);
          enc.set_bytes(dummy_u32, 3);
          enc.set_output_array(outputs[0], 4);
          enc.set_bytes(dummy_u32, 5);
          enc.set_bytes(s2_params, 6);
          enc.dispatch_threadgroups(MTL::Size((total + 255u) / 256u, 1u, 1u),
                                    MTL::Size(256u, 1u, 1u));
          return;
        }
      }

      const bool use_c4 = ((n_down_ / 8u) + inj_tgs) < 40u;
      auto *pipe = get_qwen4_aot_pipe_entry(
                       d, use_c4 ? Qwen4AotKernel::HcDownInjectTiled64C4
                                 : Qwen4AotKernel::HcDownInjectTiled64)
                       .pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      enc.set_input_array(zero_budget_alias(bound[1]), 1);
      enc.set_input_array(zero_budget_alias(bound[2]), 2);
      if (has_inject_) {
        enc.set_input_array(zero_budget_alias(bound[3]), 3);
      } else {
        enc.set_bytes(dummy_u32, 3);
      }
      enc.set_output_array(outputs[0], 4);
      if (has_inject_) {
        enc.set_output_array(outputs[1], 5);
      } else {
        enc.set_bytes(dummy_u32, 5);
      }
      enc.set_bytes(params, 6);
      const uint32_t grid_x =
          (use_c4 ? (n_down_ / 4u) : (n_down_ / 8u)) + inj_tgs;
      enc.dispatch_threadgroups(MTL::Size(grid_x, (M + 3u) / 4u, 1u),
                                MTL::Size(256u, 1u, 1u));
      return;
    }

    // Row-major inputs: [x, w_down, scales_down (, biases_down) (, w_inject)]
    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::HcDownInjectRowmajor).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    size_t next_idx = 3;
    if (has_biases_) {
      enc.set_input_array(zero_budget_alias(bound[next_idx++]), 3);
    } else {
      enc.set_bytes(dummy_u32, 3);
    }
    if (has_inject_) {
      enc.set_input_array(zero_budget_alias(bound[next_idx++]), 4);
    } else {
      enc.set_bytes(dummy_u32, 4);
    }
    enc.set_output_array(outputs[0], 5);
    if (has_inject_) {
      enc.set_output_array(outputs[1], 6);
    } else {
      enc.set_bytes(dummy_u32, 6);
    }
    enc.set_bytes(params, 7);
    const uint32_t tile_rows = std::min<uint32_t>(M, 4u);
    enc.set_threadgroup_memory_length(
        static_cast<size_t>(tile_rows) * 40u * 32u * sizeof(float), 0);
    const uint32_t grid_x = n_down_ + (has_inject_ ? n_inj_ : 0u);
    enc.dispatch_threadgroups(MTL::Size(grid_x, (M + 3u) / 4u, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  bool is_tiled64_;
  bool has_biases_;
  bool has_inject_;
  float post_scale_;
  uint32_t n_down_;
  uint32_t n_inj_;
  bool allow_nax_;
};

class Qwen4InjectNormHcDownInject final : public mlx::core::Primitive {
public:
  Qwen4InjectNormHcDownInject(mlx::core::Stream s, bool is_tiled64,
                              bool has_branch, bool has_biases, bool has_inject,
                              float eps, float post_scale, uint32_t n_down,
                              uint32_t n_inj)
      : Primitive(s),
        is_tiled64_(is_tiled64),
        has_branch_(has_branch),
        has_biases_(has_biases),
        has_inject_(has_inject),
        eps_(eps),
        post_scale_(post_scale),
        n_down_(n_down),
        n_inj_(n_inj) {}

  DEFINE_NAME(Qwen4InjectNormHcDownInject)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4InjectNormHcDownInject &>(other);
    return is_tiled64_ == o.is_tiled64_ && has_branch_ == o.has_branch_ &&
           has_biases_ == o.has_biases_ && has_inject_ == o.has_inject_ &&
           eps_ == o.eps_ && post_scale_ == o.post_scale_ &&
           n_down_ == o.n_down_ && n_inj_ == o.n_inj_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    Shape x_shape = inputs[0].shape();
    Shape down_shape = x_shape;
    down_shape.back() = static_cast<int>(n_down_);
    std::vector<Shape> shapes;
    shapes.reserve(4);
    shapes.push_back(x_shape);     // outputs[0]: normed
    shapes.push_back(down_shape);  // outputs[1]: out_down
    if (has_branch_) {
      shapes.push_back(x_shape);   // stream
    }
    if (has_inject_) {
      Shape inj_shape = x_shape;
      inj_shape.back() = static_cast<int>(n_inj_);
      shapes.push_back(inj_shape); // out_inject
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4InjectNormHcDownInject requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4InjectNormHcDownInject is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    // inputs layout:
    //   [x, norm_w, (branch, prev_inj)?, w_down/plane0, scales/meta, (biases)?, (w_inject)?]
    // outputs layout:
    //   [normed, out_down, (stream)?, (out_inject)?]
    const uint32_t M = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t K = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t hc = 4u;
    const uint32_t hidden = K / hc;
    const uint32_t inj_tgs = has_inject_ ? n_inj_ : 0u;
    const uint32_t dummy_u32 = 0u;
    const Qwen4InjectNormHcDownInjectParams params{
        hidden,
        hc,
        n_down_,
        inj_tgs,
        K,
        has_branch_ ? 1u : 0u,
        has_biases_ ? 1u : 0u,
        M,
        eps_,
        post_scale_,
        0u,
        0u};

    size_t in_idx = 2;
    const array *branch_arr = nullptr;
    const array *prev_inj_arr = nullptr;
    if (has_branch_) {
      branch_arr = &bound[in_idx++];
      prev_inj_arr = &bound[in_idx++];
    }
    const array &w_down_arr = bound[in_idx++];
    const array &s_down_arr = bound[in_idx++];
    const array *b_down_arr = has_biases_ ? &bound[in_idx++] : nullptr;
    const array *w_inj_arr = has_inject_ ? &bound[in_idx++] : nullptr;

    size_t out_idx = 2;
    array &normed_out = outputs[0];
    array &down_out = outputs[1];
    array *stream_out = has_branch_ ? &outputs[out_idx++] : nullptr;
    array *inj_out = has_inject_ ? &outputs[out_idx++] : nullptr;

    if (is_tiled64_) {
      // For M > 1, `((n_down / 8) + inj_tgs) * M` already saturates the GPU,
      // so 8-cols/TG halves redundant per-row inject_norm work.
      const bool use_c4 = (M == 1u) && (((n_down_ / 8u) + inj_tgs) < 40u);
      auto *pipe =
          get_qwen4_aot_pipe_entry(
              d, use_c4 ? Qwen4AotKernel::InjectNormHcDownInjectTiled64C4
                        : Qwen4AotKernel::InjectNormHcDownInjectTiled64)
              .pipe;
      enc.set_compute_pipeline_state(pipe);
      enc.set_input_array(bound[0], 0);
      if (has_branch_) {
        enc.set_input_array(*branch_arr, 1);
        enc.set_input_array(*prev_inj_arr, 2);
      } else {
        enc.set_bytes(dummy_u32, 1);
        enc.set_bytes(dummy_u32, 2);
      }
      enc.set_input_array(zero_budget_alias(bound[1]), 3);
      enc.set_input_array(zero_budget_alias(w_down_arr), 4);
      enc.set_input_array(zero_budget_alias(s_down_arr), 5);
      if (has_inject_) {
        enc.set_input_array(zero_budget_alias(*w_inj_arr), 6);
      } else {
        enc.set_bytes(dummy_u32, 6);
      }
      if (has_branch_) {
        enc.set_output_array(*stream_out, 7);
      } else {
        enc.set_bytes(dummy_u32, 7);
      }
      enc.set_output_array(normed_out, 8);
      enc.set_output_array(down_out, 9);
      if (has_inject_) {
        enc.set_output_array(*inj_out, 10);
      } else {
        enc.set_bytes(dummy_u32, 10);
      }
      enc.set_bytes(params, 11);
      enc.set_threadgroup_memory_length(static_cast<size_t>(K) * sizeof(uint16_t), 0);
      const uint32_t grid_x =
          (use_c4 ? (n_down_ / 4u) : (n_down_ / 8u)) + inj_tgs;
      enc.dispatch_threadgroups(MTL::Size(grid_x, M, 1u),
                                MTL::Size(256u, 1u, 1u));
      return;
    }

    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::InjectNormHcDownInjectRowmajor).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    if (has_branch_) {
      enc.set_input_array(*branch_arr, 1);
      enc.set_input_array(*prev_inj_arr, 2);
    } else {
      enc.set_bytes(dummy_u32, 1);
      enc.set_bytes(dummy_u32, 2);
    }
    enc.set_input_array(zero_budget_alias(bound[1]), 3);
    enc.set_input_array(zero_budget_alias(w_down_arr), 4);
    enc.set_input_array(zero_budget_alias(s_down_arr), 5);
    if (has_biases_) {
      enc.set_input_array(zero_budget_alias(*b_down_arr), 6);
    } else {
      enc.set_bytes(dummy_u32, 6);
    }
    if (has_inject_) {
      enc.set_input_array(zero_budget_alias(*w_inj_arr), 7);
    } else {
      enc.set_bytes(dummy_u32, 7);
    }
    if (has_branch_) {
      enc.set_output_array(*stream_out, 8);
    } else {
      enc.set_bytes(dummy_u32, 8);
    }
    enc.set_output_array(normed_out, 9);
    enc.set_output_array(down_out, 10);
    if (has_inject_) {
      enc.set_output_array(*inj_out, 11);
    } else {
      enc.set_bytes(dummy_u32, 11);
    }
    enc.set_bytes(params, 12);
    enc.set_threadgroup_memory_length(static_cast<size_t>(K) * sizeof(uint16_t), 0);
    enc.set_threadgroup_memory_length(40u * 32u * sizeof(float), 1);
    const uint32_t grid_x = n_down_ + inj_tgs;
    enc.dispatch_threadgroups(MTL::Size(grid_x, M, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  bool is_tiled64_;
  bool has_branch_;
  bool has_biases_;
  bool has_inject_;
  float eps_;
  float post_scale_;
  uint32_t n_down_;
  uint32_t n_inj_;
};

class Qwen4HcInjectScaleBf16 final : public mlx::core::UnaryPrimitive {
public:
  Qwen4HcInjectScaleBf16(mlx::core::Stream s, float inv_hc, float mul_scale)
      : UnaryPrimitive(s), inv_hc_(inv_hc), mul_scale_(mul_scale) {}

  DEFINE_NAME(Qwen4HcInjectScaleBf16)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4HcInjectScaleBf16 &>(other);
    return inv_hc_ == o.inv_hc_ && mul_scale_ == o.mul_scale_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    return {inputs[0].shape()};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4HcInjectScaleBf16 requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    auto x = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));
    const uint32_t count = static_cast<uint32_t>(x.size());
    const Qwen4HcInjectScaleParams params{count, inv_hc_, mul_scale_, 0u};
    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::HcInjectScaleBf16).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);
    enc.dispatch_threadgroups(MTL::Size((count + 255u) / 256u, 1u, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  float inv_hc_;
  float mul_scale_;
};

// ============================================================================
// Bit-Exact Fused HC Prefill Prologue (`qwen4_hc_prefill_prologue_bf16`)
// ============================================================================

struct Qwen4HcPrefillPrologueParams {
  uint32_t rows;
  uint32_t M_pad;
  uint32_t hidden;
  uint32_t hc;
  float eps;
  float inv_hc;
  uint32_t has_branch;
  uint32_t has_inject;
  uint32_t has_quant;
  uint32_t num_sgs;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(Qwen4HcPrefillPrologueParams) == 48,
              "Qwen4HcPrefillPrologueParams ABI");

class Qwen4HcPrefillPrologue final : public mlx::core::fast::Custom {
public:
  Qwen4HcPrefillPrologue(mlx::core::Stream s, float eps, float inv_hc,
                         bool has_branch, bool has_inject, bool has_quant)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error(
                     "Qwen4HcPrefillPrologue has no fallback");
               }),
        eps_(eps),
        inv_hc_(inv_hc),
        has_branch_(has_branch),
        has_inject_(has_inject),
        has_quant_(has_quant) {}

  DEFINE_NAME(Qwen4HcPrefillPrologue)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4HcPrefillPrologue &>(other);
    return eps_ == o.eps_ && inv_hc_ == o.inv_hc_ &&
           has_branch_ == o.has_branch_ && has_inject_ == o.has_inject_ &&
           has_quant_ == o.has_quant_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    const int rows = inputs[0].shape(1);
    const int width = inputs[0].shape(2);
    std::vector<Shape> shapes;
    shapes.reserve(5);
    shapes.push_back(inputs[0].shape());  // normed
    if (has_branch_) {
      shapes.push_back(inputs[0].shape());  // stream
    }
    if (has_quant_) {
      const int m_pad = ((rows + 31) / 32) * 32;
      shapes.push_back(Shape{m_pad, width});       // xq
      shapes.push_back(Shape{width / 64, m_pad});  // x_sa
    }
    if (has_inject_) {
      shapes.push_back(Shape{1, rows, 4});  // inject_out
    }
    return shapes;
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4HcPrefillPrologue requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4HcPrefillPrologue is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t rows = static_cast<uint32_t>(bound[0].shape(1));
    const uint32_t width = static_cast<uint32_t>(bound[0].shape(2));
    const uint32_t hc = 4u;
    const uint32_t hidden = width / hc;
    const uint32_t m_pad = has_quant_ ? (((rows + 31u) / 32u) * 32u) : rows;

    const auto &pipe_entry =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::HcPrefillPrologueBf16);
    const uint32_t max_sgs = pipe_entry.max_tg_threads / 32u;
    if (max_sgs < 4u) {
      throw std::runtime_error(
          "qwen4_hc_prefill_prologue_bf16 requires >= 128 threads/TG");
    }
    const uint32_t num_sgs =
        (max_sgs >= 16u) ? 16u : ((max_sgs >= 8u) ? 8u : 4u);

    const Qwen4HcPrefillPrologueParams params{
        rows,
        m_pad,
        hidden,
        hc,
        eps_,
        inv_hc_,
        has_branch_ ? 1u : 0u,
        has_inject_ ? 1u : 0u,
        has_quant_ ? 1u : 0u,
        num_sgs,
        0u,
        0u,
    };

    const uint32_t dummy_u32 = 0u;
    enc.set_compute_pipeline_state(pipe_entry.pipe);
    enc.set_input_array(bound[0], 0);
    size_t in_idx = 2;
    if (has_branch_) {
      enc.set_input_array(bound[in_idx++], 1);
      enc.set_input_array(bound[in_idx++], 2);
    } else {
      enc.set_bytes(dummy_u32, 1);
      enc.set_bytes(dummy_u32, 2);
    }
    enc.set_input_array(zero_budget_alias(bound[1]), 3);
    if (has_inject_) {
      enc.set_input_array(zero_budget_alias(bound[in_idx++]), 4);
    } else {
      enc.set_bytes(dummy_u32, 4);
    }

    size_t out_idx = 1;
    if (has_branch_) {
      enc.set_output_array(outputs[out_idx++], 5);
    } else {
      enc.set_bytes(dummy_u32, 5);
    }
    enc.set_output_array(outputs[0], 6);
    if (has_quant_) {
      enc.set_output_array(outputs[out_idx++], 7);
      enc.set_output_array(outputs[out_idx++], 8);
    } else {
      enc.set_bytes(dummy_u32, 7);
      enc.set_bytes(dummy_u32, 8);
    }
    if (has_inject_) {
      enc.set_output_array(outputs[out_idx++], 9);
    } else {
      enc.set_bytes(dummy_u32, 9);
    }
    enc.set_bytes(params, 10);
    enc.dispatch_threadgroups(MTL::Size(1u, 1u, m_pad),
                              MTL::Size(size_t(num_sgs) * 32u, 1u, 1u));
  }

private:
  float eps_;
  float inv_hc_;
  bool has_branch_;
  bool has_inject_;
  bool has_quant_;
};

// ============================================================================
// Small Dense BF16 GEMM (`X @ W^T`) & Paired GDN Alpha+Beta FP32 Proj
// ============================================================================

struct Qwen4SmallDenseParams {
  uint32_t M;
  uint32_t N;
  uint32_t K;
  uint32_t N_b;
};
static_assert(sizeof(Qwen4SmallDenseParams) == 16, "Qwen4SmallDenseParams ABI");

class Qwen4SmallDenseBf16 final : public mlx::core::UnaryPrimitive {
public:
  Qwen4SmallDenseBf16(mlx::core::Stream s, bool out_f32)
      : UnaryPrimitive(s), out_f32_(out_f32) {}

  DEFINE_NAME(Qwen4SmallDenseBf16)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4SmallDenseBf16 &>(other);
    return out_f32_ == o.out_f32_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    if (inputs.size() < 2 || inputs[0].ndim() < 1 || inputs[1].ndim() != 2) {
      throw std::invalid_argument("Qwen4SmallDenseBf16: invalid operand ranks");
    }
    Shape out_shape = inputs[0].shape();
    out_shape.back() = inputs[1].shape(0);
    return {std::move(out_shape)};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4SmallDenseBf16 requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t N = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const Qwen4SmallDenseParams params{M, N, K, 0u};

    auto *pipe = get_qwen4_aot_pipe_entry(
                     d, out_f32_ ? Qwen4AotKernel::SmallDenseBf16OutF32
                                 : Qwen4AotKernel::SmallDenseBf16OutBf16)
                     .pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    const uint32_t tgs_x = (N <= 128u) ? N : ((N + 3u) / 4u);
    enc.dispatch_threadgroups(MTL::Size(tgs_x, (M + 7u) / 8u, 1u),
                              MTL::Size(128u, 1u, 1u));
  }

private:
  bool out_f32_;
};

class Qwen4GdnAbProjF32 final : public mlx::core::fast::Custom {
public:
  Qwen4GdnAbProjF32(mlx::core::Stream s, Shape out_a_shape, Shape out_b_shape)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Qwen4GdnAbProjF32 has no fallback");
               }),
        out_a_shape_(std::move(out_a_shape)),
        out_b_shape_(std::move(out_b_shape)) {}

  DEFINE_NAME(Qwen4GdnAbProjF32)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4GdnAbProjF32 &>(other);
    return out_a_shape_ == o.out_a_shape_ && out_b_shape_ == o.out_b_shape_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &) override {
    return {out_a_shape_, out_b_shape_};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnAbProjF32 requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4GdnAbProjF32 is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t N_a = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t N_b = static_cast<uint32_t>(bound[2].shape(0));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const Qwen4SmallDenseParams params{M, N_a, K, N_b};

    auto *pipe = get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::GdnAbProjF32).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    enc.set_output_array(outputs[0], 3);
    enc.set_output_array(outputs[1], 4);
    enc.set_bytes(params, 5);
    const uint32_t tgs_x = (N_a + N_b <= 128u)
                               ? (N_a + N_b)
                               : ((N_a + 3u) / 4u + (N_b + 3u) / 4u);
    enc.dispatch_threadgroups(MTL::Size(tgs_x, (M + 7u) / 8u, 1u),
                              MTL::Size(128u, 1u, 1u));
  }

private:
  Shape out_a_shape_;
  Shape out_b_shape_;
};

// ============================================================================
// Fused MoE Router Projection + Shared Gate + Top-K E=512 Selection
// ============================================================================

struct Qwen4FusedRouterParams {
  uint32_t M;
  uint32_t K;
  uint32_t E;
  uint32_t top_k;
};
static_assert(sizeof(Qwen4FusedRouterParams) == 16, "Qwen4FusedRouterParams ABI");

class Qwen4FusedRouter final : public mlx::core::fast::Custom {
public:
  Qwen4FusedRouter(mlx::core::Stream s, int top_k, bool has_batch_dim)
      : Custom(s,
               [](std::vector<array>) -> std::vector<array> {
                 throw std::runtime_error("Qwen4FusedRouter has no fallback");
               }),
        top_k_(top_k), has_batch_dim_(has_batch_dim) {}

  DEFINE_NAME(Qwen4FusedRouter)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4FusedRouter &>(other);
    return top_k_ == o.top_k_ && has_batch_dim_ == o.has_batch_dim_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    const int M = has_batch_dim_ ? inputs[0].shape(1) : inputs[0].shape(0);
    if (has_batch_dim_) {
      return {Shape{1, M, top_k_}, Shape{1, M, top_k_}, Shape{1, M, 1}};
    }
    return {Shape{M, top_k_}, Shape{M, top_k_}, Shape{M, 1}};
  }

  void eval_cpu(const std::vector<array> &, std::vector<array> &) override {
    throw std::runtime_error("Qwen4FusedRouter requires Metal");
  }

  std::vector<array> vjp(const std::vector<array> &, const std::vector<array> &,
                         const std::vector<int> &,
                         const std::vector<array> &) override {
    throw std::runtime_error("Qwen4FusedRouter is inference-only");
  }

  void eval_gpu(const std::vector<array> &inputs,
                std::vector<array> &outputs) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    // inputs: [x, gate_w, shared_w]
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    for (auto &o : outputs) {
      o.set_data(mlx::core::allocator::malloc(o.nbytes()));
    }

    const uint32_t E = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1));
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    const Qwen4FusedRouterParams params{M, K, E, static_cast<uint32_t>(top_k_)};

    auto logits = make_temp_array(
        {static_cast<int>(M), static_cast<int>(E)}, mlx::core::float32, enc);

    MTL::ComputePipelineState *proj_pipe = nullptr;
    uint32_t proj_grid_y = (M + 7u) / 8u;
    if (M > 16u && M <= 24u) {
      const auto &m24_entry =
          try_get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::MoeRouterProjF32M24);
      if (m24_entry.pipe && m24_entry.max_tg_threads >= 64u) {
        proj_pipe = m24_entry.pipe;
        proj_grid_y = 1u;
      }
    }
    if (!proj_pipe && M > 8u) {
      const auto &m16_entry =
          try_get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::MoeRouterProjF32M16);
      if (m16_entry.pipe && m16_entry.max_tg_threads >= 64u) {
        proj_pipe = m16_entry.pipe;
        proj_grid_y = (M + 15u) / 16u;
      }
    }
    if (!proj_pipe) {
      proj_pipe =
          get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::MoeRouterProjF32).pipe;
    }
    enc.set_compute_pipeline_state(proj_pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    enc.set_output_array(logits, 3);
    enc.set_output_array(outputs[2], 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(MTL::Size((E + 1u + 1u) / 2u, proj_grid_y, 1u),
                              MTL::Size(64u, 1u, 1u));

    auto *sel_pipe = get_qwen4_aot_pipe_entry(
                         d, (E == 256u) ? Qwen4AotKernel::MoeRouteSelectE256
                                        : Qwen4AotKernel::MoeRouteSelectE512)
                         .pipe;
    enc.set_compute_pipeline_state(sel_pipe);
    enc.set_input_array(logits, 0);
    enc.set_output_array(outputs[0], 1);
    enc.set_output_array(outputs[1], 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1u, 1u), MTL::Size(32u, 1u, 1u));
  }

private:
  int top_k_;
  bool has_batch_dim_;
};

// ============================================================================
// 4-Stream Mean (`qwen4_stream_mean_bf16`)
// ============================================================================

struct Qwen4StreamMeanParams {
  uint32_t M;
  uint32_t hidden;
  uint32_t hc;
  uint32_t _pad0;
};
static_assert(sizeof(Qwen4StreamMeanParams) == 16, "Qwen4StreamMeanParams ABI");

class Qwen4StreamMeanBf16 final : public mlx::core::UnaryPrimitive {
public:
  Qwen4StreamMeanBf16(mlx::core::Stream s, uint32_t hidden, bool has_batch_dim)
      : UnaryPrimitive(s), hidden_(hidden), has_batch_dim_(has_batch_dim) {}

  DEFINE_NAME(Qwen4StreamMeanBf16)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4StreamMeanBf16 &>(other);
    return hidden_ == o.hidden_ && has_batch_dim_ == o.has_batch_dim_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    const int M = has_batch_dim_ ? inputs[0].shape(1) : inputs[0].shape(0);
    if (has_batch_dim_) {
      return {Shape{1, M, static_cast<int>(hidden_)}};
    }
    return {Shape{M, static_cast<int>(hidden_)}};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4StreamMeanBf16 requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    auto x = mlx::core::metal_helpers::ensure_aligned_contiguous(inputs[0], s, enc);
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const uint32_t rows = static_cast<uint32_t>(x.size() / (4u * hidden_));
    const Qwen4StreamMeanParams params{rows, hidden_, 4u, 0u};
    auto *pipe =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::StreamMeanBf16).pipe;
    enc.set_compute_pipeline_state(pipe);
    enc.set_input_array(x, 0);
    enc.set_output_array(out, 1);
    enc.set_bytes(params, 2);
    const uint32_t chunks = hidden_ >> 3u;
    enc.dispatch_threadgroups(MTL::Size((chunks + 255u) / 256u, rows, 1u),
                              MTL::Size(256u, 1u, 1u));
  }

private:
  uint32_t hidden_;
  bool has_batch_dim_;
};

// ============================================================================
// Fused Symmetric Q8_0 `lm_head` + 2-Stage GPU Argmax
// ============================================================================

struct Qwen4LmHeadParams {
  uint32_t rows;
  uint32_t out_dim;
  uint32_t in_dim;
  uint32_t num_splits;
  uint32_t flags;
  uint32_t stage2_threads;
  uint32_t _pad0;
  uint32_t _pad1;
};
static_assert(sizeof(Qwen4LmHeadParams) == 32, "Qwen4LmHeadParams ABI");

class Qwen4LmHeadQ8Argmax final : public mlx::core::UnaryPrimitive {
public:
  Qwen4LmHeadQ8Argmax(mlx::core::Stream s, bool round_bf16)
      : UnaryPrimitive(s),
        round_bf16_(round_bf16),
        allow_nax_(!mlx::core::qwen4_precision::nax_disabled()) {}

  DEFINE_NAME(Qwen4LmHeadQ8Argmax)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4LmHeadQ8Argmax &>(other);
    return round_bf16_ == o.round_bf16_ && allow_nax_ == o.allow_nax_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    const int M = inputs[0].ndim() == 3 ? inputs[0].shape(1) : inputs[0].shape(0);
    return {Shape{M}};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4LmHeadQ8Argmax requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    // inputs: [x, w_u32, scales_f16]
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t K = static_cast<uint32_t>(bound[1].shape(1)) * 4u;
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    if (M < 1u || M > 32u) {
      throw std::invalid_argument("Qwen4LmHeadQ8Argmax replay rows out of range");
    }
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const bool use_nax = allow_nax_ && qwen4_nax_hw_enabled(d) && M >= 3u;
    const uint32_t tile_n = use_nax ? 64u : 32u;
    const uint32_t num_splits = (V + tile_n - 1u) / tile_n;

    const Qwen4AotKernel stage1_k = !use_nax
        ? Qwen4AotKernel::LmHeadQ8Stage1Simd
        : (M <= 8u)  ? Qwen4AotKernel::LmHeadQ8Stage1NaxM8
        : (M <= 16u) ? Qwen4AotKernel::LmHeadQ8Stage1Nax
        : (M <= 24u) ? Qwen4AotKernel::LmHeadQ8Stage1NaxM24
                     : Qwen4AotKernel::LmHeadQ8Stage1NaxM32;
    auto *stage1_pipe = get_qwen4_aot_pipe_entry(d, stage1_k).pipe;
    const auto &stage2_entry =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::LmHeadArgmaxStage2);
    const uint32_t stage2_threads = std::min<uint32_t>(
        1024u, floor_pow2_u32(stage2_entry.max_tg_threads));

    const Qwen4LmHeadParams params{
        M, V, K, num_splits, round_bf16_ ? 1u : 0u, stage2_threads, 0u, 0u};

    auto partial_vals = make_temp_array(
        {static_cast<int>(M), static_cast<int>(num_splits)},
        mlx::core::float32, enc);
    auto partial_idxs = make_temp_array(
        {static_cast<int>(M), static_cast<int>(num_splits)},
        mlx::core::int32, enc);

    enc.set_compute_pipeline_state(stage1_pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    enc.set_output_array(partial_vals, 3);
    enc.set_output_array(partial_idxs, 4);
    enc.set_bytes(params, 5);
    enc.dispatch_threadgroups(MTL::Size(num_splits, 1u, 1u),
                              MTL::Size(128u, 1u, 1u));

    enc.set_compute_pipeline_state(stage2_entry.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1u, 1u),
                              MTL::Size(stage2_threads, 1u, 1u));
  }

private:
  bool round_bf16_;
  bool allow_nax_;
};

class Qwen4LmHeadQ6kArgmax final : public mlx::core::UnaryPrimitive {
public:
  Qwen4LmHeadQ6kArgmax(mlx::core::Stream s, bool round_bf16)
      : UnaryPrimitive(s),
        round_bf16_(round_bf16),
        allow_nax_(!mlx::core::qwen4_precision::nax_disabled()) {}

  DEFINE_NAME(Qwen4LmHeadQ6kArgmax)

  bool is_equivalent(const mlx::core::Primitive &other) const override {
    if (typeid(*this) != typeid(other)) return false;
    const auto &o = static_cast<const Qwen4LmHeadQ6kArgmax &>(other);
    return round_bf16_ == o.round_bf16_ && allow_nax_ == o.allow_nax_;
  }

  std::vector<Shape> output_shapes(const std::vector<array> &inputs) override {
    const int M = inputs[0].ndim() == 3 ? inputs[0].shape(1) : inputs[0].shape(0);
    return {Shape{M}};
  }

  void eval_cpu(const std::vector<array> &, array &) override {
    throw std::runtime_error("Qwen4LmHeadQ6kArgmax requires Metal");
  }

  void eval_gpu(const std::vector<array> &inputs, array &out) override {
    auto &s = stream();
    auto &d = mlx::core::metal::device(s.device);
    auto &enc = mlx::core::metal::get_command_encoder(s);
    // inputs: [x, w_u32, scales_i8, biases_f16]
    std::vector<array> scratch;
    const auto &bound =
        mlx::core::metal_helpers::ensure_aligned_contiguous_ref(inputs, scratch, s, enc);
    const uint32_t V = static_cast<uint32_t>(bound[1].shape(0));
    const uint32_t K = (static_cast<uint32_t>(bound[1].shape(1)) / 6u) * 32u;
    const uint32_t M = static_cast<uint32_t>(bound[0].size() / K);
    if (M < 1u || M > 32u) {
      throw std::invalid_argument("Qwen4LmHeadQ6kArgmax replay rows out of range");
    }
    out.set_data(mlx::core::allocator::malloc(out.nbytes()));

    const bool use_nax = allow_nax_ && qwen4_nax_hw_enabled(d) && M >= 3u;
    const uint32_t num_splits = V / 64u;

    auto *stage1_pipe =
        get_qwen4_aot_pipe_entry(d, use_nax ? Qwen4AotKernel::LmHeadQ6kStage1Nax
                                            : Qwen4AotKernel::LmHeadQ6kStage1Simd)
            .pipe;
    const auto &stage2_entry =
        get_qwen4_aot_pipe_entry(d, Qwen4AotKernel::LmHeadArgmaxStage2);
    const uint32_t stage2_threads = std::min<uint32_t>(
        1024u, floor_pow2_u32(stage2_entry.max_tg_threads));

    const Qwen4LmHeadParams params{
        M, V, K, num_splits, round_bf16_ ? 1u : 0u, stage2_threads, 0u, 0u};

    auto partial_vals = make_temp_array(
        {static_cast<int>(M), static_cast<int>(num_splits)},
        mlx::core::float32, enc);
    auto partial_idxs = make_temp_array(
        {static_cast<int>(M), static_cast<int>(num_splits)},
        mlx::core::int32, enc);

    enc.set_compute_pipeline_state(stage1_pipe);
    enc.set_input_array(bound[0], 0);
    enc.set_input_array(zero_budget_alias(bound[1]), 1);
    enc.set_input_array(zero_budget_alias(bound[2]), 2);
    enc.set_input_array(zero_budget_alias(bound[3]), 3);
    enc.set_output_array(partial_vals, 4);
    enc.set_output_array(partial_idxs, 5);
    enc.set_bytes(params, 6);
    enc.dispatch_threadgroups(MTL::Size(num_splits, 1u, 1u),
                              MTL::Size(use_nax ? 64u : 128u, 1u, 1u));

    enc.set_compute_pipeline_state(stage2_entry.pipe);
    enc.set_input_array(partial_vals, 0);
    enc.set_input_array(partial_idxs, 1);
    enc.set_output_array(out, 2);
    enc.set_bytes(params, 3);
    enc.dispatch_threadgroups(MTL::Size(M, 1u, 1u),
                              MTL::Size(stage2_threads, 1u, 1u));
  }

private:
  bool round_bf16_;
  bool allow_nax_;
};
#endif

} // namespace

namespace mlx_node_internal {

std::optional<mlx::core::array> qwen4_hc_down_act_aot(
    const mlx::core::array &x, const mlx::core::array &w,
    const mlx::core::array &scales, const mlx::core::array &biases) {
#ifdef MLX_NODE_METAL_ENABLED
  if (!mlx::core::metal::is_available() ||
      !(mlx::core::default_device() == mlx::core::Device::gpu)) {
    return std::nullopt;
  }
  if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 || x.shape(1) > 32 ||
      x.shape(2) <= 0 || (x.shape(2) % 256) != 0 ||
      x.dtype() != mlx::core::bfloat16) {
    return std::nullopt;
  }
  const int K = x.shape(2);
  const int N = w.shape(0);
  if (w.ndim() != 2 || N <= 0 || w.shape(1) != K / 4 ||
      w.dtype() != mlx::core::uint32 || scales.shape() != Shape{N, K / 32} ||
      scales.dtype() != mlx::core::float16 ||
      biases.shape() != Shape{N, K / 32} ||
      biases.dtype() != mlx::core::float16) {
    return std::nullopt;
  }
  auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
  auto prim = std::make_shared<Qwen4HcDownAct>(stream, 0.25f);
  return array(Shape{1, x.shape(1), N}, mlx::core::bfloat16, prim,
               {x, w, scales, biases, mlx::core::metal::native_bf16_silu_table()});
#else
  (void)x;
  (void)w;
  (void)scales;
  (void)biases;
  return std::nullopt;
#endif
}

} // namespace mlx_node_internal

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_batch(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, float scale, int page_size, int block_size) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, nullptr, nullptr, scale,
        page_size, block_size, 0);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA attention: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)scale;
  (void)page_size;
  (void)block_size;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_batch_strided(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, float scale, int page_size, int block_size,
    int logical_max_pages) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, nullptr, nullptr, scale,
        page_size, block_size, 0, nullptr, 0, logical_max_pages);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA attention: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)scale;
  (void)page_size;
  (void)block_size;
  (void)logical_max_pages;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_tree_batch(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, mlx_array *tree_ancestors, mlx_array *tree_anchors,
    float scale, int page_size, int block_size, int max_active_tokens) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, tree_ancestors, tree_anchors,
        scale, page_size, block_size, max_active_tokens);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA tree attention: " << e.what()
              << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)tree_ancestors;
  (void)tree_anchors;
  (void)scale;
  (void)page_size;
  (void)block_size;
  (void)max_active_tokens;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_gated_batch(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, float scale, int page_size, int block_size,
    mlx_array *gate_buf, int32_t gate_mode) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!gate_buf) {
      return nullptr;
    }
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, nullptr, nullptr, scale,
        page_size, block_size, 0, gate_buf, gate_mode);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA gated attention: " << e.what()
              << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)scale;
  (void)page_size;
  (void)block_size;
  (void)gate_buf;
  (void)gate_mode;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_gated_batch_strided(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, float scale, int page_size, int block_size,
    mlx_array *gate_buf, int32_t gate_mode, int logical_max_pages) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!gate_buf) {
      return nullptr;
    }
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, nullptr, nullptr, scale,
        page_size, block_size, 0, gate_buf, gate_mode, logical_max_pages);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA gated attention: " << e.what()
              << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)scale;
  (void)page_size;
  (void)block_size;
  (void)gate_buf;
  (void)gate_mode;
  (void)logical_max_pages;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_paged_qsa_attention_tree_gated_batch(
    mlx_array *queries, mlx_array *k_pool, mlx_array *v_pool,
    mlx_array *k_scales, mlx_array *v_scales, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *query_ends, mlx_array *selected_blocks,
    mlx_array *dense_mode, mlx_array *tree_ancestors, mlx_array *tree_anchors,
    float scale, int page_size, int block_size, int max_active_tokens,
    mlx_array *gate_buf, int32_t gate_mode) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!gate_buf) {
      return nullptr;
    }
    return paged_qsa_attention_batch_impl(
        queries, k_pool, v_pool, k_scales, v_scales, block_tables, row_to_lane,
        query_ends, selected_blocks, dense_mode, tree_ancestors, tree_anchors,
        scale, page_size, block_size, max_active_tokens, gate_buf, gate_mode);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 batched paged QSA tree gated attention: " << e.what()
              << std::endl;
    return nullptr;
  }
#else
  (void)queries;
  (void)k_pool;
  (void)v_pool;
  (void)k_scales;
  (void)v_scales;
  (void)block_tables;
  (void)row_to_lane;
  (void)query_ends;
  (void)selected_blocks;
  (void)dense_mode;
  (void)tree_ancestors;
  (void)tree_anchors;
  (void)scale;
  (void)page_size;
  (void)block_size;
  (void)max_active_tokens;
  (void)gate_buf;
  (void)gate_mode;
  return nullptr;
#endif
}

#ifdef MLX_NODE_METAL_ENABLED
static bool build_paged_indexer_select(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, int topk, int max_blocks,
    bool emit_scores, mlx_array **out_selected, mlx_array **out_second,
    mlx_array *resident_bits = nullptr, bool dual_resident = false,
    float residency_bonus = 0.0f, bool resident_only = false) {
  if (!mlx::core::metal::is_available() ||
      !(mlx::core::default_device() == mlx::core::Device::gpu)) {
    return false;
  }
  const bool has_resident = dual_resident || resident_only;
  const bool needs_second_out = emit_scores || dual_resident;
  if (!iq_rot || !plane || !block_tables || !row_to_lane || !nb_per_row ||
      !out_selected || (needs_second_out && !out_second) ||
      (has_resident && !resident_bits) ||
      (emit_scores && has_resident) ||
      (dual_resident && resident_only) ||
      !std::isfinite(residency_bonus) || residency_bonus < 0.0f ||
      (!dual_resident && residency_bonus != 0.0f) ||
      topk <= 0 || max_blocks < 0) {
    return false;
  }
  const float norm_bonus = (residency_bonus == 0.0f) ? 0.0f : residency_bonus;
  const auto &iq_in = *reinterpret_cast<array *>(iq_rot);
  const auto &pl = *reinterpret_cast<array *>(plane);
  const auto &bt = *reinterpret_cast<array *>(block_tables);
  const auto &r2l = *reinterpret_cast<array *>(row_to_lane);
  const auto &nb = *reinterpret_cast<array *>(nb_per_row);

  array iq = iq_in;
  if (iq.ndim() == 4 && iq.shape(0) == 1) {
    iq = reshape(iq, {iq.shape(1), iq.shape(2), iq.shape(3)});
  }
  if (iq.ndim() != 3 || iq.shape(0) < 1 || iq.shape(1) != 4 ||
      iq.shape(2) != 128 || iq.dtype() != mlx::core::bfloat16) {
    return false;
  }
  const int total_rows = iq.shape(0);
  const bool plane_is_fp8 = (pl.dtype() == mlx::core::uint8);
  if (pl.ndim() != 3 || pl.shape(0) < 1 || pl.shape(1) < 1 ||
      pl.shape(2) != 128 ||
      (!plane_is_fp8 && pl.dtype() != mlx::core::bfloat16)) {
    return false;
  }
  if (bt.ndim() != 2 || bt.shape(0) < 1 || bt.shape(1) < 1 ||
      bt.dtype() != mlx::core::int32 || r2l.shape() != Shape{total_rows} ||
      r2l.dtype() != mlx::core::int32 || nb.shape() != Shape{total_rows} ||
      nb.dtype() != mlx::core::int32) {
    return false;
  }
  if (has_resident) {
    const auto &rb = *reinterpret_cast<array *>(resident_bits);
    const bool valid_1d = (rb.ndim() == 1 && rb.shape(0) >= 0);
    const bool valid_2d =
        (rb.ndim() == 2 && rb.shape(0) == bt.shape(0) && rb.shape(1) >= 0);
    if ((!valid_1d && !valid_2d) || rb.dtype() != mlx::core::uint32) {
      return false;
    }
  }
  auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
  auto &dev = mlx::core::metal::device(stream.device);

  if (!resident_only) {
    const auto &select_entry = try_get_qwen4_aot_pipe_entry(
        dev, emit_scores ? Qwen4AotKernel::PagedIndexerSelectRadix11Scores
                         : Qwen4AotKernel::PagedIndexerSelectRadix11);
    if (!select_entry.pipe || select_entry.max_tg_threads < 32u) {
      return false;
    }
  }
  const Qwen4AotKernel simd_k = resident_only
      ? (plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreSimdResidentFp8
                      : Qwen4AotKernel::PagedIndexerScoreSimdResident)
      : (plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreSimdFp8
                      : Qwen4AotKernel::PagedIndexerScoreSimd);
  const auto &score_simd_entry = try_get_qwen4_aot_pipe_entry(dev, simd_k);
  if (!score_simd_entry.pipe || score_simd_entry.max_tg_threads < 256u) {
    return false;
  }
  if (has_resident) {
    const auto &select_res_entry = try_get_qwen4_aot_pipe_entry(
        dev, Qwen4AotKernel::PagedIndexerSelectRadix11Resident);
    if (!select_res_entry.pipe || select_res_entry.max_tg_threads < 32u) {
      return false;
    }
    if (dual_resident && norm_bonus > 0.0f) {
      const auto &bias_entry = try_get_qwen4_aot_pipe_entry(
          dev, Qwen4AotKernel::PagedIndexerBiasResidentScores);
      if (!bias_entry.pipe || bias_entry.max_tg_threads < 32u) {
        return false;
      }
    }
  }

  const bool allow_nax = !mlx::core::qwen4_precision::nax_disabled();
  const bool nax_hw = allow_nax && qwen4_nax_hw_enabled(dev);
  bool has_nax_m16 = false;
  if (nax_hw) {
    if (resident_only) {
      const auto &nax_res_e = try_get_qwen4_aot_pipe_entry(
          dev, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxResidentFp8
                            : Qwen4AotKernel::PagedIndexerScoreNaxResident);
      has_nax_m16 = (nax_res_e.pipe && nax_res_e.max_tg_threads >= 256u);
    } else {
      const auto &qres_v2_e = try_get_qwen4_aot_pipe_entry(
          dev, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8V2
                            : Qwen4AotKernel::PagedIndexerScoreNaxM16QresV2);
      if (qres_v2_e.pipe && qres_v2_e.max_tg_threads >= 256u) {
        has_nax_m16 = true;
      } else {
        const auto &qres_e = try_get_qwen4_aot_pipe_entry(
            dev, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16QresFp8
                              : Qwen4AotKernel::PagedIndexerScoreNaxM16Qres);
        if (qres_e.pipe && qres_e.max_tg_threads >= 256u) {
          has_nax_m16 = true;
        } else {
          const auto &legacy_e = try_get_qwen4_aot_pipe_entry(
              dev, plane_is_fp8 ? Qwen4AotKernel::PagedIndexerScoreNaxM16Fp8
                                : Qwen4AotKernel::PagedIndexerScoreNaxM16);
          has_nax_m16 = (legacy_e.pipe && legacy_e.max_tg_threads >= 256u);
        }
      }
    }
  }
  const int chunk_rows = has_nax_m16 ? 16 : 8;

  std::vector<uint32_t> inline_tiles;
  uint32_t max_span_len = 0u;
  if (total_rows <= 64 &&
      r2l.status() == array::Status::available &&
      !r2l.has_primitive() &&
      !r2l.is_tracer() &&
      r2l.flags().row_contiguous) {
    const int32_t *lanes_ptr = r2l.data<int32_t>();
    std::vector<uint32_t> spans;
    spans.reserve(16);
    bool overflow = false;
    int r = 0;
    while (r < total_rows) {
      const int32_t lane_id = lanes_ptr[r];
      int run_end = r + 1;
      while (run_end < total_rows && lanes_ptr[run_end] == lane_id) {
        ++run_end;
      }
      const int run = run_end - r;
      const int chunks = (run + chunk_rows - 1) / chunk_rows;
      const int base = run / chunks;
      const int rem = run % chunks;
      int pos = r;
      for (int c = 0; c < chunks; ++c) {
        const int len = base + (c < rem ? 1 : 0);
        if (spans.size() >= 16u) {
          overflow = true;
          break;
        }
        spans.push_back((static_cast<uint32_t>(pos) & 0xFFFFu) |
                        (static_cast<uint32_t>(len) << 16));
        max_span_len =
            std::max<uint32_t>(max_span_len, static_cast<uint32_t>(len));
        pos += len;
      }
      if (overflow) {
        break;
      }
      r = run_end;
    }
    if (!overflow && !spans.empty()) {
      inline_tiles = std::move(spans);
    } else {
      max_span_len = 0u;
    }
  }

  std::vector<uint32_t> row_nb;
  if (nb.status() == array::Status::available &&
      !nb.has_primitive() &&
      !nb.is_tracer() &&
      nb.flags().row_contiguous) {
    const int32_t *nb_ptr = nb.data<int32_t>();
    const uint32_t max_blocks_u = static_cast<uint32_t>(max_blocks);
    row_nb.resize(static_cast<size_t>(total_rows));
    for (int i = 0; i < total_rows; ++i) {
      const uint32_t clamped =
          (nb_ptr[i] > 0) ? static_cast<uint32_t>(nb_ptr[i]) : 0u;
      row_nb[static_cast<size_t>(i)] = std::min(clamped, max_blocks_u);
    }
  }

  auto prim = std::make_shared<Qwen4PagedIndexerSelect>(
      stream, topk, max_blocks, std::move(inline_tiles), max_span_len,
      emit_scores, allow_nax, std::move(row_nb), dual_resident, norm_bonus,
      resident_only);
  std::vector<array> prim_inputs;
  prim_inputs.reserve(has_resident ? 6u : 5u);
  prim_inputs.push_back(std::move(iq));
  prim_inputs.push_back(pl);
  prim_inputs.push_back(bt);
  prim_inputs.push_back(r2l);
  prim_inputs.push_back(nb);
  if (has_resident) {
    prim_inputs.push_back(*reinterpret_cast<array *>(resident_bits));
  }

  if (emit_scores) {
    auto res = array::make_arrays(
        {Shape{total_rows, topk}, Shape{total_rows, topk}},
        {mlx::core::int32, mlx::core::float32}, prim, std::move(prim_inputs));
    auto sel_arr = std::make_unique<array>(std::move(res[0]));
    auto sc_arr = std::make_unique<array>(std::move(res[1]));
    *out_selected = reinterpret_cast<mlx_array *>(sel_arr.release());
    *out_second = reinterpret_cast<mlx_array *>(sc_arr.release());
  } else if (dual_resident) {
    auto res = array::make_arrays(
        {Shape{total_rows, topk}, Shape{total_rows, topk}},
        {mlx::core::int32, mlx::core::int32}, prim, std::move(prim_inputs));
    auto res_arr = std::make_unique<array>(std::move(res[0]));
    auto all_arr = std::make_unique<array>(std::move(res[1]));
    *out_selected = reinterpret_cast<mlx_array *>(res_arr.release());
    *out_second = reinterpret_cast<mlx_array *>(all_arr.release());
  } else {
    auto res = array::make_arrays(
        {Shape{total_rows, topk}}, {mlx::core::int32}, prim,
        std::move(prim_inputs));
    auto sel_arr = std::make_unique<array>(std::move(res[0]));
    *out_selected = reinterpret_cast<mlx_array *>(sel_arr.release());
  }
  return true;
}
#endif

extern "C" mlx_array *mlx_qwen4_paged_indexer_select(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, int topk, int max_blocks) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    mlx_array *out = nullptr;
    if (!build_paged_indexer_select(iq_rot, plane, block_tables, row_to_lane,
                                    nb_per_row, topk, max_blocks, false, &out,
                                    nullptr)) {
      return nullptr;
    }
    return out;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged indexer select: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)iq_rot;
  (void)plane;
  (void)block_tables;
  (void)row_to_lane;
  (void)nb_per_row;
  (void)topk;
  (void)max_blocks;
  return nullptr;
#endif
}

extern "C" bool mlx_qwen4_paged_indexer_select_with_scores(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, int topk, int max_blocks,
    mlx_array **out_selected, mlx_array **out_scores) {
  if (out_selected) *out_selected = nullptr;
  if (out_scores) *out_scores = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return build_paged_indexer_select(iq_rot, plane, block_tables, row_to_lane,
                                      nb_per_row, topk, max_blocks, true,
                                      out_selected, out_scores);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged indexer select with scores: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)iq_rot;
  (void)plane;
  (void)block_tables;
  (void)row_to_lane;
  (void)nb_per_row;
  (void)topk;
  (void)max_blocks;
  return false;
#endif
}

extern "C" bool mlx_qwen4_paged_indexer_select_dual(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, mlx_array *resident_bits,
    int topk, int max_blocks,
    mlx_array **out_resident, mlx_array **out_all) {
  if (out_resident) *out_resident = nullptr;
  if (out_all) *out_all = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return build_paged_indexer_select(
        iq_rot, plane, block_tables, row_to_lane, nb_per_row, topk, max_blocks,
        false, out_resident, out_all, resident_bits, /*dual_resident=*/true,
        0.0f);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged indexer select dual: " << e.what() << std::endl;
    return false;
  }
#else
  (void)iq_rot;
  (void)plane;
  (void)block_tables;
  (void)row_to_lane;
  (void)nb_per_row;
  (void)resident_bits;
  (void)topk;
  (void)max_blocks;
  return false;
#endif
}

extern "C" bool mlx_qwen4_paged_indexer_select_dual_biased(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, mlx_array *resident_bits,
    int topk, int max_blocks, float residency_bonus,
    mlx_array **out_resident, mlx_array **out_all) {
  if (out_resident) *out_resident = nullptr;
  if (out_all) *out_all = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return build_paged_indexer_select(
        iq_rot, plane, block_tables, row_to_lane, nb_per_row, topk, max_blocks,
        false, out_resident, out_all, resident_bits, /*dual_resident=*/true,
        residency_bonus);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged indexer select dual biased: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)iq_rot;
  (void)plane;
  (void)block_tables;
  (void)row_to_lane;
  (void)nb_per_row;
  (void)resident_bits;
  (void)topk;
  (void)max_blocks;
  (void)residency_bonus;
  return false;
#endif
}

extern "C" bool mlx_qwen4_paged_indexer_select_resident_only(
    mlx_array *iq_rot, mlx_array *plane, mlx_array *block_tables,
    mlx_array *row_to_lane, mlx_array *nb_per_row, mlx_array *resident_bits,
    int topk, int max_blocks, mlx_array **out_resident) {
  if (out_resident) *out_resident = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    return build_paged_indexer_select(
        iq_rot, plane, block_tables, row_to_lane, nb_per_row, topk, max_blocks,
        false, out_resident, nullptr, resident_bits, /*dual_resident=*/false,
        0.0f, /*resident_only=*/true);
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 paged indexer select resident only: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)iq_rot;
  (void)plane;
  (void)block_tables;
  (void)row_to_lane;
  (void)nb_per_row;
  (void)resident_bits;
  (void)topk;
  (void)max_blocks;
  return false;
#endif
}

extern "C" bool mlx_qwen4_merge_sparse_tree_topk(
    mlx_array *sel_old_h, mlx_array *scores_old_h, mlx_array *scores_new_h,
    mlx_array *valid_new_h, mlx_array *init_ancestors_h,
    mlx_array *bmasks_new_h, mlx_array *iq_rot_h, mlx_array *new_block_keys_h,
    mlx_array *row_new_uid_h, float idx_scale, bool prefer_latest_on_tie,
    mlx_array **out_selected, mlx_array **out_ancestors) {
  if (out_selected) *out_selected = nullptr;
  if (out_ancestors) *out_ancestors = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!sel_old_h || !scores_old_h || !valid_new_h || !init_ancestors_h ||
        !bmasks_new_h || !out_selected || !out_ancestors) {
      return false;
    }
    const bool score_from_qk = (scores_new_h == nullptr);
    if (score_from_qk &&
        (!iq_rot_h || !new_block_keys_h || !row_new_uid_h ||
         !std::isfinite(idx_scale))) {
      return false;
    }

    const auto &sel_old = *reinterpret_cast<array *>(sel_old_h);
    const auto &scores_old = *reinterpret_cast<array *>(scores_old_h);
    const auto &valid_new = *reinterpret_cast<array *>(valid_new_h);
    const auto &init_anc = *reinterpret_cast<array *>(init_ancestors_h);
    const auto &bmasks_new = *reinterpret_cast<array *>(bmasks_new_h);

    if (sel_old.ndim() != 2 || sel_old.dtype() != mlx::core::int32 ||
        scores_old.ndim() != 2 || scores_old.dtype() != mlx::core::float32 ||
        scores_old.shape() != sel_old.shape()) {
      return false;
    }
    const int total_rows = sel_old.shape(0);
    const int topk = sel_old.shape(1);
    if (total_rows < 1 || topk < 1 || topk > 3840) {
      return false;
    }

    const bool valid_is_u8 = (valid_new.dtype() == mlx::core::bool_ ||
                              valid_new.dtype() == mlx::core::uint8);
    if (valid_new.ndim() != 2 || valid_new.shape(0) != total_rows ||
        (!valid_is_u8 && valid_new.dtype() != mlx::core::int32)) {
      return false;
    }
    const int max_extra = valid_new.shape(1);
    if (max_extra < 1 || max_extra > 32) {
      return false;
    }
    if (init_anc.shape() != Shape{total_rows} ||
        init_anc.dtype() != mlx::core::uint32 ||
        bmasks_new.shape() != Shape{total_rows, max_extra} ||
        bmasks_new.dtype() != mlx::core::uint32) {
      return false;
    }

    std::vector<array> inputs{sel_old, scores_old, valid_new, init_anc,
                              bmasks_new};
    if (!score_from_qk) {
      const auto &scores_new = *reinterpret_cast<array *>(scores_new_h);
      if (scores_new.shape() != Shape{total_rows, max_extra} ||
          scores_new.dtype() != mlx::core::float32) {
        return false;
      }
      inputs.push_back(scores_new);
    } else {
      array iq = *reinterpret_cast<array *>(iq_rot_h);
      if (iq.ndim() == 4 && iq.shape(0) == 1) {
        iq = reshape(iq, {iq.shape(1), iq.shape(2), iq.shape(3)});
      }
      const auto &new_keys = *reinterpret_cast<array *>(new_block_keys_h);
      const auto &row_uid = *reinterpret_cast<array *>(row_new_uid_h);
      if (iq.shape() != Shape{total_rows, 4, 128} ||
          iq.dtype() != mlx::core::bfloat16 || new_keys.ndim() != 2 ||
          new_keys.shape(0) < 1 || new_keys.shape(1) != 128 ||
          new_keys.dtype() != mlx::core::bfloat16 ||
          row_uid.shape() != Shape{total_rows, max_extra} ||
          row_uid.dtype() != mlx::core::int32) {
        return false;
      }
      inputs.push_back(std::move(iq));
      inputs.push_back(new_keys);
      inputs.push_back(row_uid);
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(stream.device);
    const auto &pipe_entry =
        try_get_qwen4_aot_pipe_entry(dev, Qwen4AotKernel::MergeSparseTreeTopk);
    if (!pipe_entry.pipe || pipe_entry.max_tg_threads < 256u) {
      return false;
    }

    auto prim = std::make_shared<Qwen4MergeSparseTreeTopk>(
        stream, prefer_latest_on_tie, score_from_qk, idx_scale, valid_is_u8);
    auto res = array::make_arrays(
        {Shape{total_rows, topk}, Shape{total_rows}},
        {mlx::core::int32, mlx::core::uint32}, prim, std::move(inputs));
    auto sel_arr = std::make_unique<array>(std::move(res[0]));
    auto anc_arr = std::make_unique<array>(std::move(res[1]));
    *out_selected = reinterpret_cast<mlx_array *>(sel_arr.release());
    *out_ancestors = reinterpret_cast<mlx_array *>(anc_arr.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 merge sparse tree topk: " << e.what() << std::endl;
    return false;
  }
#else
  (void)sel_old_h;
  (void)scores_old_h;
  (void)scores_new_h;
  (void)valid_new_h;
  (void)init_ancestors_h;
  (void)bmasks_new_h;
  (void)iq_rot_h;
  (void)new_block_keys_h;
  (void)row_new_uid_h;
  (void)idx_scale;
  (void)prefer_latest_on_tie;
  return false;
#endif
}

extern "C" mlx_array *mlx_qwen4_small_dense_bf16(mlx_array *x, mlx_array *w,
                                                 bool out_f32) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!x || !w) {
      return nullptr;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    const auto &wa = *reinterpret_cast<array *>(w);
    if (xa.ndim() < 1 || xa.dtype() != mlx::core::bfloat16 || wa.ndim() != 2 ||
        wa.dtype() != mlx::core::bfloat16) {
      return nullptr;
    }
    const int K = wa.shape(1);
    const int N = wa.shape(0);
    if (K <= 0 || (K % 8) != 0 || N <= 0 || xa.shape(-1) != K) {
      return nullptr;
    }
    const size_t rows = xa.size() / static_cast<size_t>(K);
    if (rows < 1u || rows > 32u) {
      return nullptr;
    }
    Shape out_shape = xa.shape();
    out_shape.back() = N;
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4SmallDenseBf16>(stream, out_f32);
    array out(out_shape, out_f32 ? mlx::core::float32 : mlx::core::bfloat16,
              prim, {xa, wa});
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 small dense bf16: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)w;
  (void)out_f32;
  return nullptr;
#endif
}

extern "C" bool mlx_qwen4_gdn_ab_proj_f32(mlx_array *x, mlx_array *w_alpha,
                                          mlx_array *w_beta, mlx_array **out_a,
                                          mlx_array **out_b) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!out_a || !out_b) {
      return false;
    }
    *out_a = nullptr;
    *out_b = nullptr;
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!x || !w_alpha || !w_beta) {
      return false;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    const auto &wa = *reinterpret_cast<array *>(w_alpha);
    const auto &wb = *reinterpret_cast<array *>(w_beta);
    if (xa.ndim() < 1 || xa.dtype() != mlx::core::bfloat16 || wa.ndim() != 2 ||
        wb.ndim() != 2 || wa.dtype() != mlx::core::bfloat16 ||
        wb.dtype() != mlx::core::bfloat16) {
      return false;
    }
    const int K = wa.shape(1);
    const int N_a = wa.shape(0);
    const int N_b = wb.shape(0);
    if (K <= 0 || (K % 8) != 0 || N_a <= 0 || N_b <= 0 || wb.shape(1) != K ||
        xa.shape(-1) != K) {
      return false;
    }
    const size_t rows = xa.size() / static_cast<size_t>(K);
    if (rows < 1u || rows > 32u) {
      return false;
    }
    Shape shape_a = xa.shape();
    shape_a.back() = N_a;
    Shape shape_b = xa.shape();
    shape_b.back() = N_b;
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4GdnAbProjF32>(stream, shape_a, shape_b);
    auto res = array::make_arrays(
        {shape_a, shape_b}, {mlx::core::float32, mlx::core::float32}, prim,
        {xa, wa, wb});
    auto a = std::make_unique<array>(std::move(res[0]));
    auto b = std::make_unique<array>(std::move(res[1]));
    *out_a = reinterpret_cast<mlx_array *>(a.release());
    *out_b = reinterpret_cast<mlx_array *>(b.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 GDN ab proj f32: " << e.what() << std::endl;
    return false;
  }
#else
  (void)x;
  (void)w_alpha;
  (void)w_beta;
  (void)out_a;
  (void)out_b;
  return false;
#endif
}

extern "C" bool mlx_qwen4_fused_router(mlx_array *x, mlx_array *gate_w_bf16,
                                       mlx_array *shared_w_bf16, int top_k,
                                       mlx_array **out_ids,
                                       mlx_array **out_scores,
                                       mlx_array **out_shared_g) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!out_ids || !out_scores || !out_shared_g) {
      return false;
    }
    *out_ids = nullptr;
    *out_scores = nullptr;
    *out_shared_g = nullptr;
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!x || !gate_w_bf16 || !shared_w_bf16 || top_k < 1 || top_k > 16) {
      return false;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    const auto &gw = *reinterpret_cast<array *>(gate_w_bf16);
    const auto &sw_in = *reinterpret_cast<array *>(shared_w_bf16);
    if (xa.dtype() != mlx::core::bfloat16 || gw.dtype() != mlx::core::bfloat16 ||
        sw_in.dtype() != mlx::core::bfloat16) {
      return false;
    }
    const bool has_batch_dim = (xa.ndim() == 3 && xa.shape(0) == 1);
    if (!has_batch_dim && xa.ndim() != 2) {
      return false;
    }
    const int M = has_batch_dim ? xa.shape(1) : xa.shape(0);
    const int K = has_batch_dim ? xa.shape(2) : xa.shape(1);
    if (M < 1 || M > 32 || K <= 0 || (K % 8) != 0) {
      return false;
    }
    if (gw.ndim() != 2 || (gw.shape(0) != 512 && gw.shape(0) != 256) ||
        gw.shape(1) != K) {
      return false;
    }
    array sw = sw_in;
    if (sw.ndim() == 2 && sw.shape(0) == 1 && sw.shape(1) == K) {
      sw = reshape(sw, {K});
    } else if (sw.ndim() != 1 || sw.shape(0) != K) {
      return false;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4FusedRouter>(stream, top_k, has_batch_dim);
    std::vector<Shape> shapes =
        has_batch_dim
            ? std::vector<Shape>{{1, M, top_k}, {1, M, top_k}, {1, M, 1}}
            : std::vector<Shape>{{M, top_k}, {M, top_k}, {M, 1}};
    auto res = array::make_arrays(
        shapes, {mlx::core::uint32, mlx::core::bfloat16, mlx::core::bfloat16},
        prim, {xa, gw, std::move(sw)});
    auto ids = std::make_unique<array>(std::move(res[0]));
    auto sc = std::make_unique<array>(std::move(res[1]));
    auto sg = std::make_unique<array>(std::move(res[2]));
    *out_ids = reinterpret_cast<mlx_array *>(ids.release());
    *out_scores = reinterpret_cast<mlx_array *>(sc.release());
    *out_shared_g = reinterpret_cast<mlx_array *>(sg.release());
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 fused router: " << e.what() << std::endl;
    return false;
  }
#else
  (void)x;
  (void)gate_w_bf16;
  (void)shared_w_bf16;
  (void)top_k;
  (void)out_ids;
  (void)out_scores;
  (void)out_shared_g;
  return false;
#endif
}

extern "C" mlx_array *mlx_qwen4_stream_mean_bf16(mlx_array *x) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!x) {
      return nullptr;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    if (xa.dtype() != mlx::core::bfloat16 || xa.ndim() < 2) {
      return nullptr;
    }
    Shape out_shape;
    uint32_t hidden = 0u;
    bool has_batch_dim = false;
    if (xa.ndim() == 4 && xa.shape(0) == 1 && xa.shape(2) == 4 &&
        xa.shape(3) > 0 && (xa.shape(3) % 8) == 0 && xa.shape(1) >= 1) {
      hidden = static_cast<uint32_t>(xa.shape(3));
      has_batch_dim = true;
      out_shape = Shape{1, xa.shape(1), xa.shape(3)};
    } else if (xa.ndim() == 3 && xa.shape(0) == 1 && xa.shape(1) >= 1 &&
               xa.shape(2) > 0 && (xa.shape(2) % 32) == 0) {
      hidden = static_cast<uint32_t>(xa.shape(2) / 4);
      has_batch_dim = true;
      out_shape = Shape{1, xa.shape(1), static_cast<int>(hidden)};
    } else if (xa.ndim() == 3 && xa.shape(1) == 4 && xa.shape(0) >= 1 &&
               xa.shape(2) > 0 && (xa.shape(2) % 8) == 0) {
      hidden = static_cast<uint32_t>(xa.shape(2));
      out_shape = Shape{xa.shape(0), xa.shape(2)};
    } else if (xa.ndim() == 2 && xa.shape(0) >= 1 && xa.shape(1) > 0 &&
               (xa.shape(1) % 32) == 0) {
      hidden = static_cast<uint32_t>(xa.shape(1) / 4);
      out_shape = Shape{xa.shape(0), static_cast<int>(hidden)};
    } else {
      return nullptr;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim =
        std::make_shared<Qwen4StreamMeanBf16>(stream, hidden, has_batch_dim);
    array out(out_shape, mlx::core::bfloat16, prim, {xa});
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 stream mean bf16: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_lm_head_q8_argmax(mlx_array *x,
                                                  mlx_array *w_u32,
                                                  mlx_array *scales_f16,
                                                  bool round_bf16) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!x || !w_u32 || !scales_f16) {
      return nullptr;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    const auto &wa = *reinterpret_cast<array *>(w_u32);
    const auto &sa = *reinterpret_cast<array *>(scales_f16);
    if (xa.dtype() != mlx::core::bfloat16 || wa.ndim() != 2 ||
        wa.dtype() != mlx::core::uint32 || sa.ndim() != 2 ||
        sa.dtype() != mlx::core::float16) {
      return nullptr;
    }
    const int V = wa.shape(0);
    const int K_words = wa.shape(1);
    const int K = K_words * 4;
    if (V < 1 || K <= 0 || (K % 32) != 0 || sa.shape(0) != V ||
        sa.shape(1) != K / 32) {
      return nullptr;
    }
    int M = 0;
    if (xa.ndim() == 2 && xa.shape(1) == K) {
      M = xa.shape(0);
    } else if (xa.ndim() == 3 && xa.shape(0) == 1 && xa.shape(2) == K) {
      M = xa.shape(1);
    } else {
      return nullptr;
    }
    if (M < 1 || M > 32) {
      return nullptr;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4LmHeadQ8Argmax>(stream, round_bf16);
    array out(Shape{M}, mlx::core::int32, prim, {xa, wa, sa});
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 lm_head q8 argmax: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)w_u32;
  (void)scales_f16;
  (void)round_bf16;
  return nullptr;
#endif
}

extern "C" mlx_array *mlx_qwen4_lm_head_q6k_argmax(mlx_array *x,
                                                   mlx_array *w_u32,
                                                   mlx_array *scales_i8,
                                                   mlx_array *biases_f16,
                                                   bool round_bf16) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!x || !w_u32 || !scales_i8 || !biases_f16) {
      return nullptr;
    }
    const auto &xa = *reinterpret_cast<array *>(x);
    const auto &wa = *reinterpret_cast<array *>(w_u32);
    const auto &sa = *reinterpret_cast<array *>(scales_i8);
    const auto &ba = *reinterpret_cast<array *>(biases_f16);
    if (xa.dtype() != mlx::core::bfloat16 || wa.ndim() != 2 ||
        wa.dtype() != mlx::core::uint32 || sa.ndim() != 2 ||
        sa.dtype() != mlx::core::int8 || ba.ndim() != 2 ||
        ba.dtype() != mlx::core::float16) {
      return nullptr;
    }
    const int V = wa.shape(0);
    const int W_cols = wa.shape(1);
    if (V < 64 || (V % 64) != 0 || W_cols < 48 || (W_cols % 48) != 0) {
      return nullptr;
    }
    const int K = (W_cols / 6) * 32;
    if (sa.shape(0) != V || sa.shape(1) != K / 16 || ba.shape(0) != V ||
        ba.shape(1) != K / 256) {
      return nullptr;
    }
    int M = 0;
    if (xa.ndim() == 2 && xa.shape(1) == K) {
      M = xa.shape(0);
    } else if (xa.ndim() == 3 && xa.shape(0) == 1 && xa.shape(2) == K) {
      M = xa.shape(1);
    } else {
      return nullptr;
    }
    if (M < 1 || M > 32) {
      return nullptr;
    }

    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4LmHeadQ6kArgmax>(stream, round_bf16);
    array out(Shape{M}, mlx::core::int32, prim, {xa, wa, sa, ba});
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 lm_head q6k argmax: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)x;
  (void)w_u32;
  (void)scales_i8;
  (void)biases_f16;
  (void)round_bf16;
  return nullptr;
#endif
}

extern "C" bool mlx_qwen4_hc_down_inject_fused(
    mlx_array *x_h, mlx_array *w_down_h, mlx_array *scales_down_h,
    mlx_array *biases_down_h, bool is_tiled64, mlx_array *w_inject_h,
    float post_scale, mlx_array **out_down, mlx_array **out_inject) {
  if (out_down)
    *out_down = nullptr;
  if (out_inject)
    *out_inject = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!x_h || !w_down_h || !scales_down_h || !out_down ||
        !std::isfinite(post_scale)) {
      return false;
    }
    const bool has_inject = (w_inject_h != nullptr);
    if (has_inject && !out_inject) {
      return false;
    }
    const auto &x = *reinterpret_cast<array *>(x_h);
    const auto &w_down = *reinterpret_cast<array *>(w_down_h);
    const auto &s_down = *reinterpret_cast<array *>(scales_down_h);
    if (x.ndim() < 2 || x.dtype() != mlx::core::bfloat16) {
      return false;
    }
    const int K = x.shape(-1);
    if (K <= 0) {
      return false;
    }
    const int64_t M = static_cast<int64_t>(x.size()) / K;
    if (M < 1 || M > 65535) {
      return false;
    }

    int N_down = 0;
    bool has_biases = false;
    std::vector<array> inputs{x, w_down, s_down};
    if (is_tiled64) {
      if (biases_down_h != nullptr) {
        return false;
      }
      if ((K % 64) != 0 || w_down.ndim() != 4 ||
          w_down.dtype() != mlx::core::uint8 || s_down.ndim() != 3 ||
          s_down.dtype() != mlx::core::float16) {
        return false;
      }
      const int n_tiles = w_down.shape(0);
      const int groups = K / 32;
      if (n_tiles < 1 || w_down.shape(1) != groups || w_down.shape(2) != 64 ||
          w_down.shape(3) != 32 || s_down.shape(0) != n_tiles ||
          s_down.shape(1) != groups || s_down.shape(2) != 64) {
        return false;
      }
      N_down = n_tiles * 64;
    } else {
      if ((K % 256) != 0 || w_down.ndim() != 2 ||
          w_down.dtype() != mlx::core::uint32 || s_down.ndim() != 2 ||
          s_down.dtype() != mlx::core::float16) {
        return false;
      }
      N_down = w_down.shape(0);
      if (N_down < 1 || w_down.shape(1) != K / 4 || s_down.shape(0) != N_down ||
          s_down.shape(1) != K / 32) {
        return false;
      }
      if (biases_down_h != nullptr) {
        const auto &b_down = *reinterpret_cast<array *>(biases_down_h);
        if (b_down.dtype() != mlx::core::float16 ||
            b_down.shape() != s_down.shape()) {
          return false;
        }
        has_biases = true;
        inputs.push_back(b_down);
      }
    }

    int N_inj = 0;
    if (has_inject) {
      const auto &w_inj = *reinterpret_cast<array *>(w_inject_h);
      if (w_inj.ndim() != 2 || w_inj.dtype() != mlx::core::bfloat16 ||
          w_inj.shape(0) < 1 || w_inj.shape(1) != K) {
        return false;
      }
      N_inj = w_inj.shape(0);
      inputs.push_back(w_inj);
    }

    Shape down_shape = x.shape();
    down_shape.back() = N_down;
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4HcDownInject>(
        stream, is_tiled64, has_biases, has_inject, post_scale,
        static_cast<uint32_t>(N_down), static_cast<uint32_t>(N_inj));
    if (has_inject) {
      Shape inj_shape = x.shape();
      inj_shape.back() = N_inj;
      auto res = array::make_arrays(
          {std::move(down_shape), std::move(inj_shape)},
          {mlx::core::bfloat16, mlx::core::bfloat16}, prim, std::move(inputs));
      auto a = std::make_unique<array>(std::move(res[0]));
      auto b = std::make_unique<array>(std::move(res[1]));
      *out_down = reinterpret_cast<mlx_array *>(a.release());
      *out_inject = reinterpret_cast<mlx_array *>(b.release());
    } else {
      auto res = array::make_arrays(
          {std::move(down_shape)}, {mlx::core::bfloat16}, prim,
          std::move(inputs));
      auto a = std::make_unique<array>(std::move(res[0]));
      *out_down = reinterpret_cast<mlx_array *>(a.release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 hc_down_inject fused: " << e.what() << std::endl;
    return false;
  }
#else
  (void)x_h;
  (void)w_down_h;
  (void)scales_down_h;
  (void)biases_down_h;
  (void)is_tiled64;
  (void)w_inject_h;
  (void)post_scale;
  return false;
#endif
}

extern "C" bool mlx_qwen4_inject_norm_hc_down_inject(
    mlx_array *x_h, mlx_array *branch_h, mlx_array *prev_inj_h,
    mlx_array *norm_w_h, double eps, mlx_array *w_down_h,
    mlx_array *scales_down_h, mlx_array *biases_down_h, bool is_tiled64,
    mlx_array *w_inject_h, float post_scale, mlx_array **out_stream,
    mlx_array **out_normed, mlx_array **out_down, mlx_array **out_inject) {
  if (out_stream) *out_stream = nullptr;
  if (out_normed) *out_normed = nullptr;
  if (out_down) *out_down = nullptr;
  if (out_inject) *out_inject = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    if (!x_h || !norm_w_h || !w_down_h || !scales_down_h || !out_normed ||
        !out_down || !std::isfinite(eps) || eps <= 0.0 ||
        !std::isfinite(post_scale)) {
      return false;
    }
    const bool has_branch = (branch_h != nullptr || prev_inj_h != nullptr);
    if (has_branch && (!branch_h || !prev_inj_h || !out_stream)) {
      return false;
    }
    const bool has_inject = (w_inject_h != nullptr);
    if (has_inject && !out_inject) {
      return false;
    }

    const auto &x = *reinterpret_cast<array *>(x_h);
    const auto &norm_w = *reinterpret_cast<array *>(norm_w_h);
    const auto &w_down = *reinterpret_cast<array *>(w_down_h);
    const auto &s_down = *reinterpret_cast<array *>(scales_down_h);
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 || x.shape(1) > 32 ||
        x.dtype() != mlx::core::bfloat16 ||
        norm_w.dtype() != mlx::core::float32) {
      return false;
    }
    const int M = x.shape(1);
    const int K = x.shape(2);
    // TG SRAM holds `xn[K]` (`K * 2 B`) + scratch (`<= 512 + 256 B` tiled64,
    // `<= 5120 + 512 B` rowmajor) within Metal's 32 KiB per-TG limit.
    const int max_k = is_tiled64 ? 14336 : 12288;
    if (K <= 0 || K > max_k || (K % 512) != 0 ||
        norm_w.size() != static_cast<size_t>(K)) {
      return false;
    }
    const int hidden = K / 4;

    std::vector<array> inputs;
    inputs.reserve(8);
    inputs.push_back(x);
    inputs.push_back(reshape(norm_w, {K}));
    if (has_branch) {
      const auto &branch = *reinterpret_cast<array *>(branch_h);
      const auto &prev_inj = *reinterpret_cast<array *>(prev_inj_h);
      if (branch.dtype() != mlx::core::bfloat16 ||
          prev_inj.dtype() != mlx::core::bfloat16 ||
          branch.shape() != Shape{1, M, hidden} ||
          prev_inj.shape() != Shape{1, M, 4}) {
        return false;
      }
      inputs.push_back(branch);
      inputs.push_back(prev_inj);
    }

    int N_down = 0;
    bool has_biases = false;
    inputs.push_back(w_down);
    inputs.push_back(s_down);
    if (is_tiled64) {
      if (biases_down_h != nullptr) {
        return false;
      }
      if ((K % 64) != 0 || w_down.ndim() != 4 ||
          w_down.dtype() != mlx::core::uint8 || s_down.ndim() != 3 ||
          s_down.dtype() != mlx::core::float16) {
        return false;
      }
      const int n_tiles = w_down.shape(0);
      const int groups = K / 32;
      if (n_tiles < 1 || w_down.shape(1) != groups || w_down.shape(2) != 64 ||
          w_down.shape(3) != 32 || s_down.shape(0) != n_tiles ||
          s_down.shape(1) != groups || s_down.shape(2) != 64) {
        return false;
      }
      N_down = n_tiles * 64;
    } else {
      if ((K % 256) != 0 || w_down.ndim() != 2 ||
          w_down.dtype() != mlx::core::uint32 || s_down.ndim() != 2 ||
          s_down.dtype() != mlx::core::float16) {
        return false;
      }
      N_down = w_down.shape(0);
      if (N_down < 1 || w_down.shape(1) != K / 4 || s_down.shape(0) != N_down ||
          s_down.shape(1) != K / 32) {
        return false;
      }
      if (biases_down_h != nullptr) {
        const auto &b_down = *reinterpret_cast<array *>(biases_down_h);
        if (b_down.dtype() != mlx::core::float16 ||
            b_down.shape() != s_down.shape()) {
          return false;
        }
        has_biases = true;
        inputs.push_back(b_down);
      }
    }

    int N_inj = 0;
    if (has_inject) {
      const auto &w_inj = *reinterpret_cast<array *>(w_inject_h);
      if (w_inj.ndim() != 2 || w_inj.dtype() != mlx::core::bfloat16 ||
          w_inj.shape(0) < 1 || w_inj.shape(1) != K) {
        return false;
      }
      N_inj = w_inj.shape(0);
      inputs.push_back(w_inj);
    }

    std::vector<Shape> shapes;
    std::vector<mlx::core::Dtype> dtypes;
    shapes.reserve(4);
    dtypes.reserve(4);
    shapes.push_back(x.shape());
    dtypes.push_back(mlx::core::bfloat16);
    Shape down_shape = x.shape();
    down_shape.back() = N_down;
    shapes.push_back(std::move(down_shape));
    dtypes.push_back(mlx::core::bfloat16);
    if (has_branch) {
      shapes.push_back(x.shape());
      dtypes.push_back(mlx::core::bfloat16);
    }
    if (has_inject) {
      Shape inj_shape = x.shape();
      inj_shape.back() = N_inj;
      shapes.push_back(std::move(inj_shape));
      dtypes.push_back(mlx::core::bfloat16);
    }

    auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim = std::make_shared<Qwen4InjectNormHcDownInject>(
        gpu_stream, is_tiled64, has_branch, has_biases, has_inject,
        static_cast<float>(eps), post_scale, static_cast<uint32_t>(N_down),
        static_cast<uint32_t>(N_inj));
    auto res = array::make_arrays(std::move(shapes), std::move(dtypes), prim,
                                  std::move(inputs));

    auto normed_arr = std::make_unique<array>(std::move(res[0]));
    auto down_arr = std::make_unique<array>(std::move(res[1]));
    size_t oi = 2;
    std::unique_ptr<array> stream_arr;
    if (has_branch) {
      stream_arr = std::make_unique<array>(std::move(res[oi++]));
    } else if (out_stream) {
      stream_arr = std::make_unique<array>(x);
    }
    std::unique_ptr<array> inj_arr;
    if (has_inject) {
      inj_arr = std::make_unique<array>(std::move(res[oi++]));
    }

    *out_normed = reinterpret_cast<mlx_array *>(normed_arr.release());
    *out_down = reinterpret_cast<mlx_array *>(down_arr.release());
    if (out_stream && stream_arr) {
      *out_stream = reinterpret_cast<mlx_array *>(stream_arr.release());
    }
    if (out_inject && inj_arr) {
      *out_inject = reinterpret_cast<mlx_array *>(inj_arr.release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 inject_norm_hc_down_inject fused: " << e.what()
              << std::endl;
    return false;
  }
#else
  (void)x_h;
  (void)branch_h;
  (void)prev_inj_h;
  (void)norm_w_h;
  (void)eps;
  (void)w_down_h;
  (void)scales_down_h;
  (void)biases_down_h;
  (void)is_tiled64;
  (void)w_inject_h;
  (void)post_scale;
  return false;
#endif
}

extern "C" mlx_array *mlx_qwen4_hc_inject_scale_bf16(mlx_array *w_h,
                                                     float inv_hc) {
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return nullptr;
    }
    if (!w_h || !std::isfinite(inv_hc) || inv_hc <= 0.0f) {
      return nullptr;
    }
    const auto &w = *reinterpret_cast<array *>(w_h);
    if (w.dtype() != mlx::core::bfloat16 || w.size() == 0 ||
        w.size() > static_cast<size_t>(std::numeric_limits<uint32_t>::max())) {
      return nullptr;
    }
    auto stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto prim =
        std::make_shared<Qwen4HcInjectScaleBf16>(stream, inv_hc, 2.0f);
    array out(w.shape(), mlx::core::bfloat16, prim, {w});
    return reinterpret_cast<mlx_array *>(new array(std::move(out)));
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 hc_inject_scale bf16: " << e.what() << std::endl;
    return nullptr;
  }
#else
  (void)w_h;
  (void)inv_hc;
  return nullptr;
#endif
}

extern "C" bool mlx_qwen4_hc_prefill_prologue(
    mlx_array *x_h, mlx_array *branch_h, mlx_array *prev_inj_h,
    mlx_array *norm_w_h, mlx_array *w_inject_h, double eps, float inv_hc,
    bool emit_quant, mlx_array **out_stream, mlx_array **out_normed,
    mlx_array **out_xq, mlx_array **out_x_sa, mlx_array **out_inject) {
  if (out_stream) *out_stream = nullptr;
  if (out_normed) *out_normed = nullptr;
  if (out_xq) *out_xq = nullptr;
  if (out_x_sa) *out_x_sa = nullptr;
  if (out_inject) *out_inject = nullptr;
#ifdef MLX_NODE_METAL_ENABLED
  try {
    if (!x_h || !norm_w_h || !out_normed || !std::isfinite(eps) || eps <= 0.0 ||
        !std::isfinite(inv_hc) || inv_hc <= 0.0f) {
      return false;
    }
    const bool has_branch = (branch_h != nullptr || prev_inj_h != nullptr);
    if (has_branch && (!branch_h || !prev_inj_h || !out_stream)) {
      return false;
    }
    const bool has_inject = (w_inject_h != nullptr);
    if (has_inject && !out_inject) {
      return false;
    }
    if (emit_quant && (!out_xq || !out_x_sa)) {
      return false;
    }
    if (!mlx::core::metal::is_available() ||
        !(mlx::core::default_device() == mlx::core::Device::gpu)) {
      return false;
    }
    const auto &x = *reinterpret_cast<array *>(x_h);
    const auto &norm_w = *reinterpret_cast<array *>(norm_w_h);
    if (x.ndim() != 3 || x.shape(0) != 1 || x.shape(1) < 1 ||
        x.shape(1) > 65535 || x.dtype() != mlx::core::bfloat16 ||
        norm_w.dtype() != mlx::core::float32) {
      return false;
    }
    const int rows = x.shape(1);
    const int width = x.shape(2);
    if (width <= 0 || width > 16384 || (width % 512) != 0 ||
        norm_w.size() != static_cast<size_t>(width)) {
      return false;
    }
    const int hidden = width / 4;

    std::vector<array> inputs;
    inputs.reserve(5);
    inputs.push_back(x);
    inputs.push_back(reshape(norm_w, {width}));
    if (has_branch) {
      const auto &branch = *reinterpret_cast<array *>(branch_h);
      const auto &prev_inj = *reinterpret_cast<array *>(prev_inj_h);
      if (branch.dtype() != mlx::core::bfloat16 ||
          prev_inj.dtype() != mlx::core::bfloat16 ||
          branch.shape() != Shape{1, rows, hidden} ||
          prev_inj.shape() != Shape{1, rows, 4}) {
        return false;
      }
      inputs.push_back(branch);
      inputs.push_back(prev_inj);
    }
    if (has_inject) {
      const auto &w_inj = *reinterpret_cast<array *>(w_inject_h);
      if (w_inj.ndim() != 2 || w_inj.dtype() != mlx::core::bfloat16 ||
          w_inj.shape(0) != 4 || w_inj.shape(1) != width) {
        return false;
      }
      inputs.push_back(w_inj);
    }

    auto gpu_stream = mlx::core::default_stream(mlx::core::Device::gpu);
    auto &dev = mlx::core::metal::device(gpu_stream.device);
    const auto &pipe_entry =
        get_qwen4_aot_pipe_entry(dev, Qwen4AotKernel::HcPrefillPrologueBf16);
    if (!pipe_entry.pipe || pipe_entry.max_tg_threads < 128u) {
      return false;
    }

    std::vector<Shape> shapes;
    std::vector<mlx::core::Dtype> dtypes;
    shapes.reserve(5);
    dtypes.reserve(5);
    shapes.push_back(x.shape());
    dtypes.push_back(mlx::core::bfloat16);
    if (has_branch) {
      shapes.push_back(x.shape());
      dtypes.push_back(mlx::core::bfloat16);
    }
    if (emit_quant) {
      const int m_pad = ((rows + 31) / 32) * 32;
      shapes.push_back(Shape{m_pad, width});
      dtypes.push_back(mlx::core::int8);
      shapes.push_back(Shape{width / 64, m_pad});
      dtypes.push_back(mlx::core::float32);
    }
    if (has_inject) {
      shapes.push_back(Shape{1, rows, 4});
      dtypes.push_back(mlx::core::bfloat16);
    }

    auto prim = std::make_shared<Qwen4HcPrefillPrologue>(
        gpu_stream, static_cast<float>(eps), inv_hc, has_branch, has_inject,
        emit_quant);
    auto res = array::make_arrays(std::move(shapes), std::move(dtypes), prim,
                                  std::move(inputs));

    auto normed_arr = std::make_unique<array>(std::move(res[0]));
    size_t oi = 1;
    std::unique_ptr<array> stream_arr;
    if (has_branch) {
      stream_arr = std::make_unique<array>(std::move(res[oi++]));
    } else if (out_stream) {
      stream_arr = std::make_unique<array>(x);
    }
    std::unique_ptr<array> xq_arr;
    std::unique_ptr<array> x_sa_arr;
    if (emit_quant) {
      xq_arr = std::make_unique<array>(std::move(res[oi++]));
      x_sa_arr = std::make_unique<array>(std::move(res[oi++]));
    }
    std::unique_ptr<array> inject_arr;
    if (has_inject) {
      inject_arr = std::make_unique<array>(std::move(res[oi++]));
    }

    *out_normed = reinterpret_cast<mlx_array *>(normed_arr.release());
    if (out_stream && stream_arr) {
      *out_stream = reinterpret_cast<mlx_array *>(stream_arr.release());
    }
    if (out_xq && xq_arr) {
      *out_xq = reinterpret_cast<mlx_array *>(xq_arr.release());
    }
    if (out_x_sa && x_sa_arr) {
      *out_x_sa = reinterpret_cast<mlx_array *>(x_sa_arr.release());
    }
    if (out_inject && inject_arr) {
      *out_inject = reinterpret_cast<mlx_array *>(inject_arr.release());
    }
    return true;
  } catch (const std::exception &e) {
    std::cerr << "Qwen4 HC prefill prologue: " << e.what() << std::endl;
    return false;
  }
#else
  (void)x_h;
  (void)branch_h;
  (void)prev_inj_h;
  (void)norm_w_h;
  (void)w_inject_h;
  (void)eps;
  (void)inv_hc;
  (void)emit_quant;
  return false;
#endif
}
